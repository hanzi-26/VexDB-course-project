CREATE FUNCTION vexdb_hybrid.identifier_terms(source_text text)
RETURNS text[]
LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE
AS $$
    WITH rules(pattern) AS (
        VALUES
          ('(?<![a-z0-9])((?:ora|sql|err|msg)[-_][0-9]{3,8}|e[0-9]{4,8}|http[ -]?[45][0-9]{2}|sqlstate[ -]?[a-z0-9]{5}|0x[0-9a-f]{4,16})(?![a-z0-9])'),
          ('(?<![a-z0-9])((?:rtx|gtx|rx|iphone|ipad|galaxy|pixel|mate|thinkpad|ryzen|xeon)[[:space:]-]*[a-z]?[0-9]{1,5}(?:[[:space:]]+(?:pro max|ti super|pro|ultra|super|plus|ti))?|[a-z]{2,8}[-_][0-9]{2,7}[a-z0-9]{0,5})(?![a-z0-9])'),
          ('(?<![a-z0-9.])(v[0-9]+(?:\.[0-9]+){1,3}|[0-9]+(?:\.[0-9]+){2,3})(?![a-z0-9]|\.[0-9])'),
          ('(?:版本|version|postgresql|postgres|python|mysql|redis|linux|jdk)[[:space:]]+([0-9]+(?:\.[0-9]+){1,3})(?![a-z0-9]|\.[0-9])')
    ), matches AS (
        SELECT regexp_replace(
            regexp_replace(found[1], '[[:space:]]+', '', 'g'),
            '^v(?=[0-9]+\.)', ''
        ) AS term
        FROM rules
        CROSS JOIN LATERAL regexp_matches(
            lower(normalize(source_text, NFKC)), pattern, 'g'
        ) AS match(found)
    )
    SELECT ARRAY(SELECT DISTINCT term FROM matches ORDER BY term);
$$;

-- Existing corpora gain the same expression index used by newly initialized ones.
DO $$
BEGIN
    IF to_regclass('vexdb_hybrid.docs') IS NOT NULL THEN
        CREATE INDEX docs_identifiers_idx ON vexdb_hybrid.docs
            USING gin (vexdb_hybrid.identifier_terms(content));
    END IF;
END;
$$;
CREATE OR REPLACE FUNCTION vexdb_hybrid.init_corpus(dimensions integer) RETURNS void
LANGUAGE plpgsql STRICT AS $$
BEGIN
    EXECUTE format($ddl$
        CREATE TABLE vexdb_hybrid.docs (
            doc_id bigint PRIMARY KEY,
            content text NOT NULL,
            tokens text[] NOT NULL CHECK (
                coalesce(array_ndims(tokens), 1) = 1
                AND array_position(tokens, NULL) IS NULL
                AND array_position(tokens, '') IS NULL
            ),
            embedding @extschema@.floatvector(%s) NOT NULL
                CHECK (@extschema@.vector_norm(embedding) > 0),
            category text,
            doc_len integer GENERATED ALWAYS AS (cardinality(tokens)) STORED
        )
    $ddl$, dimensions);

    CREATE TABLE vexdb_hybrid.postings (
        term text NOT NULL,
        doc_id bigint NOT NULL REFERENCES vexdb_hybrid.docs ON DELETE CASCADE,
        tf integer NOT NULL CHECK (tf > 0),
        PRIMARY KEY (term, doc_id)
    );
    CREATE INDEX postings_doc_id_idx ON vexdb_hybrid.postings (doc_id);
    CREATE INDEX docs_embedding_idx ON vexdb_hybrid.docs
        USING vexdb_graph (embedding @extschema@.floatvector_cosine_ops);
    CREATE INDEX docs_identifiers_idx ON vexdb_hybrid.docs
        USING gin (vexdb_hybrid.identifier_terms(content));
    CREATE TRIGGER sync_postings
        AFTER INSERT OR UPDATE OF doc_id, tokens ON vexdb_hybrid.docs
        FOR EACH ROW EXECUTE FUNCTION vexdb_hybrid.sync_postings();
END;
$$;

-- Score only identifier matches. DF still uses the full corpus for BM25.
CREATE FUNCTION vexdb_hybrid.identifier_bm25(
    identifiers text[], query_terms text[], candidate_limit integer, category_filter text
) RETURNS TABLE (doc_id bigint, score double precision)
LANGUAGE sql STABLE AS $$
    WITH matched AS MATERIALIZED (
        SELECT d.doc_id, d.doc_len
        FROM vexdb_hybrid.docs d
        WHERE vexdb_hybrid.identifier_terms(d.content) && identifiers
          AND (category_filter IS NULL OR d.category = category_filter)
    ), terms AS (
        SELECT DISTINCT term FROM unnest(query_terms) t(term)
        WHERE term IS NOT NULL AND term <> ''
    ), hits AS MATERIALIZED (
        SELECT m.doc_id, m.doc_len, p.term, p.tf
        FROM matched m
        JOIN vexdb_hybrid.postings p ON p.doc_id = m.doc_id
        JOIN terms t ON t.term = p.term
    ), term_stats AS (
        SELECT t.term, (SELECT count(*) FROM vexdb_hybrid.postings p WHERE p.term=t.term) AS df
        FROM (SELECT DISTINCT h.term FROM hits h) t
    ), corpus AS (
        SELECT count(*) AS n, avg(d.doc_len)::double precision AS avgdl
        FROM vexdb_hybrid.docs d
        WHERE EXISTS (SELECT FROM hits)
    ), scores AS (
        SELECT h.doc_id, sum(
            ln(1.0 + (c.n - s.df + 0.5) / (s.df + 0.5))::double precision
            * (h.tf * 2.2) / (h.tf + 1.2 * (0.25 + 0.75 * h.doc_len / c.avgdl))
            ORDER BY h.term
        ) AS value
        FROM hits h JOIN term_stats s ON s.term = h.term CROSS JOIN corpus c
        GROUP BY h.doc_id
    )
    SELECT m.doc_id, coalesce(s.value, 0) AS score
    FROM matched m LEFT JOIN scores s ON s.doc_id = m.doc_id
    ORDER BY score DESC, m.doc_id
    LIMIT candidate_limit;
$$;

CREATE FUNCTION vexdb_hybrid.routed_search(
    query_text text,
    query_terms text[],
    query_vector @extschema@.floatvector,
    top_k integer DEFAULT 10,
    category_filter text DEFAULT NULL
) RETURNS TABLE (
    doc_id bigint, route text, bm25_score double precision, vector_distance double precision,
    text_rank bigint, vector_rank bigint, hybrid_score double precision
)
LANGUAGE plpgsql STABLE AS $$
DECLARE
    identifiers text[] := vexdb_hybrid.identifier_terms(query_text);
    lexical_ids bigint[];
    lexical_scores double precision[];
BEGIN
    IF top_k IS NULL OR top_k < 1 THEN
        RAISE EXCEPTION 'top_k must be positive' USING ERRCODE = '22023';
    END IF;
    IF query_vector IS NULL OR @extschema@.vector_norm(query_vector) <= 0 THEN
        RAISE EXCEPTION 'query_vector must be nonzero' USING ERRCODE = '22023';
    END IF;

    IF cardinality(identifiers) > 0 THEN
        SELECT array_agg(b.doc_id ORDER BY b.score DESC, b.doc_id),
               array_agg(b.score ORDER BY b.score DESC, b.doc_id)
        INTO lexical_ids, lexical_scores
        FROM vexdb_hybrid.identifier_bm25(identifiers, query_terms, greatest(20, top_k), category_filter) b;
    END IF;

    IF lexical_ids IS NULL THEN
        RETURN QUERY
        WITH candidates AS MATERIALIZED (
            SELECT d.doc_id, d.embedding OPERATOR(@extschema@.<=>) query_vector AS distance
            FROM vexdb_hybrid.docs d
            WHERE category_filter IS NULL OR d.category = category_filter
            ORDER BY distance LIMIT top_k
        )
        SELECT v.doc_id,
               CASE WHEN cardinality(identifiers) > 0 THEN 'vector_no_identifier_match' ELSE 'vector' END,
               NULL::double precision, v.distance, NULL::bigint,
               row_number() OVER (ORDER BY v.distance, v.doc_id), NULL::double precision
        FROM candidates v
        ORDER BY v.distance, v.doc_id;
        RETURN;
    END IF;

    RETURN QUERY
    WITH vector_candidates AS MATERIALIZED (
        SELECT d.doc_id, d.embedding OPERATOR(@extschema@.<=>) query_vector AS distance
        FROM vexdb_hybrid.docs d
        WHERE category_filter IS NULL OR d.category = category_filter
        ORDER BY distance LIMIT greatest(20, top_k)
    ), ranked_vector AS (
        SELECT v.*, row_number() OVER (ORDER BY v.distance, v.doc_id) AS rank
        FROM vector_candidates v
    )
    SELECT coalesce(t.id, v.doc_id) AS id, 'identifier_hybrid'::text, t.score,
           v.distance, t.rank, v.rank,
           coalesce(0.65::double precision / (10 + t.rank), 0)
           + coalesce(0.35::double precision / (10 + v.rank), 0) AS fused
    FROM unnest(lexical_ids, lexical_scores) WITH ORDINALITY t(id, score, rank)
    FULL JOIN ranked_vector v ON v.doc_id = t.id
    ORDER BY fused DESC, id
    LIMIT top_k;
END;
$$;
