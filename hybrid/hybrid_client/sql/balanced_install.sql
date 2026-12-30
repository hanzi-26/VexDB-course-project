CREATE FUNCTION vexdb_hybrid.search_balanced(
    query_vector public.floatvector, query_terms text[], exclude_doc_id bigint
) RETURNS TABLE (
    doc_id bigint, bm25_score double precision, vector_distance double precision,
    hybrid_score double precision, bm25_evaluated boolean, candidate_count integer,
    retrieval_path text
)
LANGUAGE plpgsql STABLE SECURITY INVOKER
SET search_path = pg_catalog, public
SET plan_cache_mode = force_generic_plan
AS $$
DECLARE
    clean_terms text[];
    query_norm double precision;
BEGIN
    query_norm := public.vector_norm(query_vector);
    IF query_vector IS NULL OR NOT(query_norm>0 AND query_norm<'Infinity'::float8) THEN
        RAISE EXCEPTION 'query_vector must be finite and nonzero' USING ERRCODE='22023';
    END IF;
    SELECT coalesce(array_agg(t ORDER BY t),ARRAY[]::text[]) INTO clean_terms
    FROM (SELECT DISTINCT x AS t FROM unnest(query_terms) u(x) WHERE x IS NOT NULL AND x<>'') q;
    IF cardinality(clean_terms)>=24 THEN
        RETURN QUERY
        {forward}
    ELSE
        RETURN QUERY
        {point}
    END IF;
END;
$$;
