CREATE FUNCTION vexdb_hybrid.hybrid_search_weighted(
    query_terms text[],
    query_vector @extschema@.floatvector,
    text_weight double precision,
    top_k integer DEFAULT 10,
    k_text integer DEFAULT 50,
    k_vec integer DEFAULT 50,
    rrf_k integer DEFAULT 60,
    category_filter text DEFAULT NULL
) RETURNS TABLE (
    doc_id bigint, bm25_score double precision, vector_distance double precision,
    text_rank bigint, vector_rank bigint, text_contribution double precision,
    vector_contribution double precision, hybrid_score double precision
)
LANGUAGE plpgsql STABLE AS $$
BEGIN
    IF text_weight IS NULL OR NOT (text_weight > 0 AND text_weight < 1) THEN
        RAISE EXCEPTION 'text_weight must be strictly between 0 and 1' USING ERRCODE = '22023';
    END IF;
    IF top_k IS NULL OR top_k < 1 OR rrf_k IS NULL OR rrf_k < 1 THEN
        RAISE EXCEPTION 'top_k and rrf_k must be positive' USING ERRCODE = '22023';
    END IF;

    RETURN QUERY
    WITH contributions AS (
        SELECT c.doc_id, c.bm25_score, c.vector_distance, c.text_rank, c.vector_rank,
               coalesce(text_weight / (rrf_k + c.text_rank), 0) AS tscore,
               coalesce((1.0 - text_weight) / (rrf_k + c.vector_rank), 0) AS vscore
        FROM vexdb_hybrid.hybrid_search(
            query_terms, query_vector, k_text + k_vec, k_text, k_vec, 'rrf', category_filter
        ) AS c
    )
    SELECT c.doc_id, c.bm25_score, c.vector_distance, c.text_rank, c.vector_rank,
           c.tscore, c.vscore, c.tscore + c.vscore AS score
    FROM contributions AS c
    ORDER BY score DESC, c.doc_id
    LIMIT top_k;
END;
$$;
