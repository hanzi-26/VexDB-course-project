-- Local engineering release: dump-safe corpus tables and bounded search API.
DO $$
DECLARE relation_name text; relation_oid regclass;
BEGIN
    FOREACH relation_name IN ARRAY ARRAY['vexdb_hybrid.docs','vexdb_hybrid.postings',
        'vexdb_hybrid.bm25_corpus_stats','vexdb_hybrid.bm25_term_stats'] LOOP
        relation_oid := to_regclass(relation_name);
        IF relation_oid IS NOT NULL AND EXISTS (
            SELECT 1 FROM pg_depend d JOIN pg_extension e ON e.oid=d.refobjid
            WHERE d.classid='pg_class'::regclass AND d.objid=relation_oid
              AND d.refclassid='pg_extension'::regclass AND d.deptype='e'
              AND e.extname='vexdb_lite'
        ) THEN
            EXECUTE format('ALTER EXTENSION vexdb_lite DROP TABLE %s',relation_oid);
        END IF;
    END LOOP;
    IF to_regclass('vexdb_hybrid.docs') IS NOT NULL THEN
        CREATE INDEX IF NOT EXISTS docs_category_idx ON vexdb_hybrid.docs(category);
    END IF;
END;
$$;

ALTER FUNCTION vexdb_hybrid.init_corpus(integer) RENAME TO _init_corpus_base_111;
CREATE FUNCTION vexdb_hybrid.init_corpus(dimensions integer) RETURNS void
LANGUAGE plpgsql STRICT AS $$
BEGIN
    IF dimensions<1 OR dimensions>16000 THEN
        RAISE EXCEPTION 'dimensions must be between 1 and 16000' USING ERRCODE='22023';
    END IF;
    PERFORM vexdb_hybrid._init_corpus_base_111(dimensions);
    CREATE INDEX docs_category_idx ON vexdb_hybrid.docs(category);
END;
$$;

CREATE FUNCTION vexdb_hybrid.search(
    query_vector @extschema@.floatvector,
    query_terms text[],
    top_k integer DEFAULT 10,
    vector_candidates integer DEFAULT 100,
    bm25_candidates integer DEFAULT 50,
    text_weight double precision DEFAULT 0.3,
    category_filter text DEFAULT NULL,
    exclude_doc_id bigint DEFAULT NULL,
    scoring_path text DEFAULT 'auto'
) RETURNS TABLE (
    doc_id bigint, bm25_score double precision, vector_distance double precision,
    hybrid_score double precision, bm25_evaluated boolean, candidate_count integer,
    retrieval_path text
)
LANGUAGE plpgsql STABLE
SET search_path = pg_catalog, public
SET plan_cache_mode = force_custom_plan
AS $$
DECLARE
    selected_path text;
    clean_terms text[];
    query_norm double precision;
BEGIN
    IF top_k IS NULL OR vector_candidates IS NULL OR bm25_candidates IS NULL
       OR top_k<1 OR vector_candidates<top_k OR vector_candidates>2000
       OR bm25_candidates<0 OR bm25_candidates>vector_candidates THEN
        RAISE EXCEPTION 'require 1 <= top_k <= vector_candidates <= 2000 and 0 <= bm25_candidates <= vector_candidates'
            USING ERRCODE='22023';
    END IF;
    IF text_weight IS NULL OR NOT(text_weight>=0 AND text_weight<=1)
       OR scoring_path IS NULL OR scoring_path NOT IN ('auto','point','forward') THEN
        RAISE EXCEPTION 'invalid fusion weight or scoring path' USING ERRCODE='22023';
    END IF;
    query_norm := @extschema@.vector_norm(query_vector);
    IF query_vector IS NULL OR NOT(query_norm>0 AND query_norm<'Infinity'::float8) THEN
        RAISE EXCEPTION 'query_vector must be finite and nonzero' USING ERRCODE='22023';
    END IF;
    SELECT coalesce(array_agg(t ORDER BY t),ARRAY[]::text[]) INTO clean_terms
    FROM (SELECT DISTINCT x AS t FROM unnest(query_terms) u(x) WHERE x IS NOT NULL AND x<>'') q;
    selected_path := CASE WHEN scoring_path='auto' THEN
        CASE WHEN cardinality(clean_terms)>=24 THEN 'forward' ELSE 'point' END ELSE scoring_path END;

    RETURN QUERY
    WITH ann AS MATERIALIZED (
        SELECT d.doc_id, d.embedding OPERATOR(@extschema@.<=>) query_vector AS distance
        FROM vexdb_hybrid.docs d
        WHERE category_filter IS NULL
        ORDER BY d.embedding OPERATOR(@extschema@.<=>) query_vector
        LIMIT vector_candidates+1
    ), filtered AS MATERIALIZED (
        -- +0 prevents ANN rewrite: category mode is exact within eligible rows.
        SELECT d.doc_id, d.embedding OPERATOR(@extschema@.<=>) query_vector AS distance
        FROM vexdb_hybrid.docs d
        WHERE category_filter IS NOT NULL AND d.category=category_filter
          AND (exclude_doc_id IS NULL OR d.doc_id<>exclude_doc_id)
        ORDER BY (d.embedding OPERATOR(@extschema@.<=>) query_vector)+0.0,d.doc_id
        LIMIT vector_candidates
    ), eligible AS MATERIALIZED (
        SELECT a.* FROM ann a WHERE exclude_doc_id IS NULL OR a.doc_id<>exclude_doc_id
        UNION ALL SELECT f.* FROM filtered f
    ), retained AS MATERIALIZED (
        SELECT e.* FROM eligible e ORDER BY e.distance,e.doc_id LIMIT vector_candidates
    ), pool AS MATERIALIZED (
        SELECT r.*,1.0-r.distance AS dense,
               row_number() OVER (ORDER BY r.distance,r.doc_id) AS position
        FROM retained r
    ), terms AS MATERIALIZED (
        SELECT s.term,ln(1.0+(g.n-s.df+0.5)/(s.df+0.5))::float8 AS idf,
               g.total_len::float8/g.n AS avgdl
        FROM vexdb_hybrid.bm25_term_stats s CROSS JOIN vexdb_hybrid.bm25_corpus_stats g
        WHERE s.term=ANY(clean_terms) AND s.df>0 AND g.n>0
          AND text_weight>0 AND bm25_candidates>0
    ), candidates AS MATERIALIZED (
        SELECT p.doc_id,d.doc_len,d.tokens FROM pool p
        JOIN vexdb_hybrid.docs d ON d.doc_id=p.doc_id
        WHERE p.position<=bm25_candidates AND text_weight>0 AND EXISTS(SELECT 1 FROM terms)
    ), lexical AS MATERIALIZED (
        SELECT c.doc_id,coalesce(sum(t.idf*(h.tf*2.2)/
            (h.tf+1.2*(0.25+0.75*c.doc_len/t.avgdl)) ORDER BY t.term),0)::float8 AS score
        FROM candidates c CROSS JOIN terms t
        LEFT JOIN LATERAL (
            SELECT p.tf FROM vexdb_hybrid.postings p
            WHERE p.term=t.term AND p.doc_id=c.doc_id LIMIT 1
        ) h ON true
        WHERE selected_path='point' GROUP BY c.doc_id
        UNION ALL
        SELECT c.doc_id,coalesce(sum(t.idf*(h.tf*2.2)/
            (h.tf+1.2*(0.25+0.75*c.doc_len/t.avgdl)) ORDER BY t.term),0)::float8 AS score
        FROM candidates c CROSS JOIN LATERAL (
            SELECT tok.token,count(*)::integer AS tf FROM unnest(c.tokens) tok(token)
            WHERE tok.token IN (SELECT t.term FROM terms t) GROUP BY tok.token
        ) h JOIN terms t ON t.term=h.token
        WHERE selected_path='forward' GROUP BY c.doc_id
    ), ranges AS (
        SELECT p.*,coalesce(l.score,0)::float8 AS text_score,
               min(p.dense) OVER () AS lo,max(p.dense) OVER () AS hi,
               max(coalesce(l.score,0)) OVER () AS max_text,
               count(*) OVER ()::integer AS total
        FROM pool p LEFT JOIN lexical l ON l.doc_id=p.doc_id
    ), fused AS (
        SELECT r.*,
          (1.0-CASE WHEN r.max_text>0 THEN text_weight ELSE 0. END)*
            CASE WHEN r.hi>r.lo THEN greatest(0.,(r.dense-r.lo)/(r.hi-r.lo)) ELSE 1. END
          +CASE WHEN r.max_text>0 THEN text_weight*r.text_score/r.max_text ELSE 0. END AS score
        FROM ranges r
    )
    SELECT f.doc_id,f.text_score,f.distance,f.score,
           EXISTS(SELECT 1 FROM candidates c WHERE c.doc_id=f.doc_id),f.total,
           (CASE WHEN category_filter IS NULL THEN 'ann_window_' ELSE 'filtered_exact_' END)||selected_path
    FROM fused f ORDER BY f.score DESC,f.distance,f.doc_id LIMIT top_k;
END;
$$;

COMMENT ON FUNCTION vexdb_hybrid.search IS
'Local hybrid API: ANN or category-exact candidates, bounded BM25 scoring, global corpus statistics. Unscored BM25 is zero contribution, not a true zero score. Invoker rights; category is a business filter, not authorization.';
