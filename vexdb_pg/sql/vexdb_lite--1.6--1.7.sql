-- The planner can prefer a sequential scan for a common term under LIMIT.
-- Prefer the expression index here to avoid rerunning the extractor on raw text.
CREATE FUNCTION vexdb_hybrid.identifier_match_count(
    identifier text, category_filter text, count_limit integer
) RETURNS integer
LANGUAGE sql STABLE
SET enable_seqscan = off
AS $$
    SELECT count(*)::integer FROM (
        SELECT 1 FROM vexdb_hybrid.docs d
        WHERE vexdb_hybrid.identifier_terms(d.content) && ARRAY[identifier]
          AND (category_filter IS NULL OR d.category = category_filter)
        LIMIT count_limit
    ) AS matching;
$$;

CREATE OR REPLACE FUNCTION vexdb_hybrid.routed_search(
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
    selective_identifiers text[] := ARRAY[]::text[];
    identifier text;
    matches integer;
    corpus_size integer;
    vector_route text := 'vector';
    min_frequency constant integer := 32;
    max_matches constant integer := 256;
    frequency_factor constant integer := 20;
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
        vector_route := 'vector_no_identifier_match';
        FOREACH identifier IN ARRAY identifiers LOOP
            matches := vexdb_hybrid.identifier_match_count(identifier, category_filter, max_matches + 1);

            IF matches = 0 THEN
                CONTINUE;
            END IF;
            IF matches > max_matches THEN
                vector_route := 'vector_common_identifier';
                CONTINUE;
            END IF;
            IF matches >= min_frequency THEN
                -- Only this many rows can affect the 5% comparison.
                IF corpus_size IS NULL THEN
                    SELECT count(*) INTO corpus_size
                    FROM (
                        SELECT 1 FROM vexdb_hybrid.docs d
                        WHERE category_filter IS NULL OR d.category = category_filter
                        LIMIT (max_matches * frequency_factor)
                    ) AS visible_docs;
                END IF;
                IF matches * frequency_factor > corpus_size THEN
                    vector_route := 'vector_common_identifier';
                    CONTINUE;
                END IF;
            END IF;
            selective_identifiers := array_append(selective_identifiers, identifier);
        END LOOP;
    END IF;

    IF cardinality(selective_identifiers) > 0 THEN
        SELECT array_agg(b.doc_id ORDER BY b.score DESC, b.doc_id),
               array_agg(b.score ORDER BY b.score DESC, b.doc_id)
        INTO lexical_ids, lexical_scores
        FROM vexdb_hybrid.identifier_bm25(selective_identifiers, query_terms, greatest(20, top_k), category_filter) b;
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
               vector_route,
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
