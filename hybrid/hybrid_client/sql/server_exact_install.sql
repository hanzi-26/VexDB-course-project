-- Generated from the original 1.12 scoring contract; invoker rights.
-- Explicit installation; no model, table, index or original-function mutation.

CREATE FUNCTION vexdb_hybrid.search_exact_point(
    query_vector public.floatvector,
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
    query_norm := public.vector_norm(query_vector);
    IF query_vector IS NULL OR NOT(query_norm>0 AND query_norm<'Infinity'::float8) THEN
        RAISE EXCEPTION 'query_vector must be finite and nonzero' USING ERRCODE='22023';
    END IF;
    SELECT coalesce(array_agg(t ORDER BY t),ARRAY[]::text[]) INTO clean_terms
    FROM (SELECT DISTINCT x AS t FROM unnest(query_terms) u(x) WHERE x IS NOT NULL AND x<>'') q;
    selected_path := CASE WHEN scoring_path='auto' THEN
        CASE WHEN cardinality(clean_terms)>=24 THEN 'forward' ELSE 'point' END ELSE scoring_path END;

    RETURN QUERY
    WITH ann AS MATERIALIZED (
        SELECT d.doc_id, d.embedding OPERATOR(public.<=>) query_vector AS distance
        FROM vexdb_hybrid.docs d
        WHERE category_filter IS NULL
        ORDER BY d.embedding OPERATOR(public.<=>) query_vector
        LIMIT vector_candidates+1
    ), filtered AS MATERIALIZED (
        -- +0 prevents ANN rewrite: category mode is exact within eligible rows.
        SELECT d.doc_id, d.embedding OPERATOR(public.<=>) query_vector AS distance
        FROM vexdb_hybrid.docs d
        WHERE category_filter IS NOT NULL AND d.category=category_filter
          AND (exclude_doc_id IS NULL OR d.doc_id<>exclude_doc_id)
        ORDER BY (d.embedding OPERATOR(public.<=>) query_vector)+0.0,d.doc_id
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
        SELECT p.doc_id,d.doc_len FROM pool p
        JOIN vexdb_hybrid.docs d ON d.doc_id=p.doc_id
        WHERE p.position<=bm25_candidates AND text_weight>0 AND EXISTS(SELECT 1 FROM terms)
    ), lexical AS MATERIALIZED (

 SELECT c.doc_id,coalesce(sum(t.idf*(p.tf*2.2)/
 (p.tf+1.2*(0.25+0.75*c.doc_len/t.avgdl)) ORDER BY t.term),0)::float8 AS score
 FROM candidates c CROSS JOIN terms t
 LEFT JOIN LATERAL (
 SELECT p.tf FROM vexdb_hybrid.postings p
 WHERE p.term=t.term AND p.doc_id=c.doc_id LIMIT 1
 ) p ON true GROUP BY c.doc_id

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
           (CASE WHEN category_filter IS NULL THEN 'ann_window_' ELSE 'filtered_exact_' END)||'server_point'
    FROM fused f ORDER BY f.score DESC,f.distance,f.doc_id LIMIT top_k;
END;
$$;


CREATE FUNCTION vexdb_hybrid.search_exact_forward(
    query_vector public.floatvector,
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
    query_norm := public.vector_norm(query_vector);
    IF query_vector IS NULL OR NOT(query_norm>0 AND query_norm<'Infinity'::float8) THEN
        RAISE EXCEPTION 'query_vector must be finite and nonzero' USING ERRCODE='22023';
    END IF;
    SELECT coalesce(array_agg(t ORDER BY t),ARRAY[]::text[]) INTO clean_terms
    FROM (SELECT DISTINCT x AS t FROM unnest(query_terms) u(x) WHERE x IS NOT NULL AND x<>'') q;
    selected_path := CASE WHEN scoring_path='auto' THEN
        CASE WHEN cardinality(clean_terms)>=24 THEN 'forward' ELSE 'point' END ELSE scoring_path END;

    RETURN QUERY
    WITH ann AS MATERIALIZED (
        SELECT d.doc_id, d.embedding OPERATOR(public.<=>) query_vector AS distance
        FROM vexdb_hybrid.docs d
        WHERE category_filter IS NULL
        ORDER BY d.embedding OPERATOR(public.<=>) query_vector
        LIMIT vector_candidates+1
    ), filtered AS MATERIALIZED (
        -- +0 prevents ANN rewrite: category mode is exact within eligible rows.
        SELECT d.doc_id, d.embedding OPERATOR(public.<=>) query_vector AS distance
        FROM vexdb_hybrid.docs d
        WHERE category_filter IS NOT NULL AND d.category=category_filter
          AND (exclude_doc_id IS NULL OR d.doc_id<>exclude_doc_id)
        ORDER BY (d.embedding OPERATOR(public.<=>) query_vector)+0.0,d.doc_id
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
 FROM candidates c CROSS JOIN LATERAL (
 SELECT token,count(*)::integer AS tf FROM unnest(c.tokens) tok(token)
 WHERE token IN (SELECT term FROM terms) GROUP BY token
 ) h JOIN terms t ON t.term=h.token GROUP BY c.doc_id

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
           (CASE WHEN category_filter IS NULL THEN 'ann_window_' ELSE 'filtered_exact_' END)||'server_forward'
    FROM fused f ORDER BY f.score DESC,f.distance,f.doc_id LIMIT top_k;
END;
$$;


CREATE FUNCTION vexdb_hybrid.search_exact_doc_batch(
    query_vector public.floatvector,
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
    query_norm := public.vector_norm(query_vector);
    IF query_vector IS NULL OR NOT(query_norm>0 AND query_norm<'Infinity'::float8) THEN
        RAISE EXCEPTION 'query_vector must be finite and nonzero' USING ERRCODE='22023';
    END IF;
    SELECT coalesce(array_agg(t ORDER BY t),ARRAY[]::text[]) INTO clean_terms
    FROM (SELECT DISTINCT x AS t FROM unnest(query_terms) u(x) WHERE x IS NOT NULL AND x<>'') q;
    selected_path := CASE WHEN scoring_path='auto' THEN
        CASE WHEN cardinality(clean_terms)>=24 THEN 'forward' ELSE 'point' END ELSE scoring_path END;

    RETURN QUERY
    WITH ann AS MATERIALIZED (
        SELECT d.doc_id, d.embedding OPERATOR(public.<=>) query_vector AS distance
        FROM vexdb_hybrid.docs d
        WHERE category_filter IS NULL
        ORDER BY d.embedding OPERATOR(public.<=>) query_vector
        LIMIT vector_candidates+1
    ), filtered AS MATERIALIZED (
        -- +0 prevents ANN rewrite: category mode is exact within eligible rows.
        SELECT d.doc_id, d.embedding OPERATOR(public.<=>) query_vector AS distance
        FROM vexdb_hybrid.docs d
        WHERE category_filter IS NOT NULL AND d.category=category_filter
          AND (exclude_doc_id IS NULL OR d.doc_id<>exclude_doc_id)
        ORDER BY (d.embedding OPERATOR(public.<=>) query_vector)+0.0,d.doc_id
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
        SELECT p.doc_id,d.doc_len FROM pool p
        JOIN vexdb_hybrid.docs d ON d.doc_id=p.doc_id
        WHERE p.position<=bm25_candidates AND text_weight>0 AND EXISTS(SELECT 1 FROM terms)
    ), lexical AS MATERIALIZED (

 SELECT c.doc_id,sum(t.idf*(p.tf*2.2)/
 (p.tf+1.2*(0.25+0.75*c.doc_len/t.avgdl)) ORDER BY t.term)::float8 AS score
 FROM candidates c CROSS JOIN LATERAL (
 SELECT p.term,p.tf FROM vexdb_hybrid.postings p WHERE p.doc_id=c.doc_id OFFSET 0
 ) p JOIN terms t ON t.term=p.term GROUP BY c.doc_id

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
           (CASE WHEN category_filter IS NULL THEN 'ann_window_' ELSE 'filtered_exact_' END)||'server_doc_batch'
    FROM fused f ORDER BY f.score DESC,f.distance,f.doc_id LIMIT top_k;
END;
$$;


CREATE FUNCTION vexdb_hybrid.search_exact_term_batch(
    query_vector public.floatvector,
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
    query_norm := public.vector_norm(query_vector);
    IF query_vector IS NULL OR NOT(query_norm>0 AND query_norm<'Infinity'::float8) THEN
        RAISE EXCEPTION 'query_vector must be finite and nonzero' USING ERRCODE='22023';
    END IF;
    SELECT coalesce(array_agg(t ORDER BY t),ARRAY[]::text[]) INTO clean_terms
    FROM (SELECT DISTINCT x AS t FROM unnest(query_terms) u(x) WHERE x IS NOT NULL AND x<>'') q;
    selected_path := CASE WHEN scoring_path='auto' THEN
        CASE WHEN cardinality(clean_terms)>=24 THEN 'forward' ELSE 'point' END ELSE scoring_path END;

    RETURN QUERY
    WITH ann AS MATERIALIZED (
        SELECT d.doc_id, d.embedding OPERATOR(public.<=>) query_vector AS distance
        FROM vexdb_hybrid.docs d
        WHERE category_filter IS NULL
        ORDER BY d.embedding OPERATOR(public.<=>) query_vector
        LIMIT vector_candidates+1
    ), filtered AS MATERIALIZED (
        -- +0 prevents ANN rewrite: category mode is exact within eligible rows.
        SELECT d.doc_id, d.embedding OPERATOR(public.<=>) query_vector AS distance
        FROM vexdb_hybrid.docs d
        WHERE category_filter IS NOT NULL AND d.category=category_filter
          AND (exclude_doc_id IS NULL OR d.doc_id<>exclude_doc_id)
        ORDER BY (d.embedding OPERATOR(public.<=>) query_vector)+0.0,d.doc_id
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
        SELECT p.doc_id,d.doc_len FROM pool p
        JOIN vexdb_hybrid.docs d ON d.doc_id=p.doc_id
        WHERE p.position<=bm25_candidates AND text_weight>0 AND EXISTS(SELECT 1 FROM terms)
    ), lexical AS MATERIALIZED (

 SELECT p.doc_id,sum(t.idf*(p.tf*2.2)/
 (p.tf+1.2*(0.25+0.75*c.doc_len/t.avgdl)) ORDER BY t.term)::float8 AS score
 FROM terms t CROSS JOIN LATERAL (
 SELECT p.doc_id,p.tf FROM vexdb_hybrid.postings p WHERE p.term=t.term
 AND p.doc_id=ANY(ARRAY(SELECT cx.doc_id FROM candidates cx)) OFFSET 0
 ) p JOIN candidates c ON c.doc_id=p.doc_id GROUP BY p.doc_id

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
           (CASE WHEN category_filter IS NULL THEN 'ann_window_' ELSE 'filtered_exact_' END)||'server_term_batch'
    FROM fused f ORDER BY f.score DESC,f.distance,f.doc_id LIMIT top_k;
END;
$$;

