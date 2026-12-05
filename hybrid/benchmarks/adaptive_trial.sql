-- Choose forward scanning or inverted-key probing per candidate.
-- A forward scan consumes at most 16 entries per distinct query term.
-- Two-stage retrieval with a complete-posting budget for lexical expansion.
CREATE OR REPLACE FUNCTION vexdb_hybrid.bounded_search_adaptive(
    query_terms text[],
    query_vector public.floatvector,
    top_k integer DEFAULT 10,
    vector_candidates integer DEFAULT 100,
    posting_budget integer DEFAULT 128,
    text_weight double precision DEFAULT 0.2,
    fusion text DEFAULT 'rrf',
    category_filter text DEFAULT NULL
) RETURNS TABLE (
    doc_id bigint, bm25_score double precision,
    vector_distance double precision, hybrid_score double precision
)
LANGUAGE plpgsql STABLE
SET plan_cache_mode = force_custom_plan
AS $$
BEGIN
    IF top_k IS NULL OR top_k < 1 OR vector_candidates IS NULL
       OR vector_candidates < top_k OR vector_candidates > 2000
       OR posting_budget IS NULL OR posting_budget < 0 OR posting_budget > 10000 THEN
        RAISE EXCEPTION 'invalid candidate or posting budget' USING ERRCODE = '22023';
    END IF;
    IF text_weight IS NULL OR NOT (text_weight >= 0 AND text_weight <= 1)
       OR fusion IS NULL OR fusion NOT IN ('rrf', 'linear') THEN
        RAISE EXCEPTION 'invalid fusion settings' USING ERRCODE = '22023';
    END IF;
    IF query_vector IS NULL OR public.vector_norm(query_vector) <= 0 THEN
        RAISE EXCEPTION 'query_vector must be nonzero' USING ERRCODE = '22023';
    END IF;
    RETURN QUERY
    WITH terms AS MATERIALIZED (
        SELECT f.term, f.df,
               ln(1.0 + (c.n - f.df + 0.5) / (f.df + 0.5))::double precision AS idf,
               (c.total_len::numeric / nullif(c.n, 0))::double precision AS avgdl
        FROM (SELECT DISTINCT t FROM unnest(query_terms) AS q(t)) q
        JOIN vexdb_hybrid.bm25_term_stats f ON f.term = q.t
        CROSS JOIN vexdb_hybrid.bm25_corpus_stats c
        WHERE f.df > 0 AND c.n > 0
    ), shape AS MATERIALIZED (
        SELECT count(*) AS term_count FROM terms
    ), affordable AS MATERIALIZED (
        SELECT ranked.term FROM (
            SELECT t.term, sum(t.df) OVER (ORDER BY t.df, t.term) AS reads
            FROM terms t WHERE t.df <= posting_budget
        ) ranked WHERE ranked.reads <= posting_budget
    ), dense AS MATERIALIZED (
        SELECT d.doc_id, d.embedding OPERATOR(public.<=>) query_vector AS distance
        FROM vexdb_hybrid.docs d
        WHERE category_filter IS NULL OR d.category = category_filter
        ORDER BY distance LIMIT vector_candidates
    ), candidates AS MATERIALIZED (
        SELECT d.doc_id FROM dense d
        UNION
        SELECT p.doc_id FROM affordable a
        CROSS JOIN LATERAL (
            SELECT p.doc_id FROM vexdb_hybrid.postings p WHERE p.term = a.term
            LIMIT posting_budget
        ) p
    ), scored AS MATERIALIZED (
        SELECT d.doc_id, coalesce(b.score, 0) AS score,
               coalesce(v.distance, d.embedding OPERATOR(public.<=>) query_vector) AS distance
        FROM candidates ids
        JOIN vexdb_hybrid.docs d ON d.doc_id = ids.doc_id
        LEFT JOIN dense v ON v.doc_id = d.doc_id
        CROSS JOIN shape q
        CROSS JOIN LATERAL (
            SELECT sum(
                t.idf * (p.tf * 2.2) / (p.tf + 1.2 * (0.25 + 0.75 * d.doc_len
                    / t.avgdl))
                ORDER BY t.term
            ) AS score
            FROM (
                -- Short forward rows avoid a random B-tree probe for every term.
                SELECT token AS term, count(*)::integer AS tf
                FROM unnest(CASE WHEN d.doc_len <= 16 * q.term_count
                                 THEN d.tokens ELSE ARRAY[]::text[] END) AS u(token)
                GROUP BY token
                UNION ALL
                -- Long documents use covering predicates on the existing key.
                SELECT t.term, hit.tf
                FROM terms t
                CROSS JOIN LATERAL (
                    SELECT p.tf FROM vexdb_hybrid.postings p
                    WHERE p.term = t.term AND p.doc_id = d.doc_id LIMIT 1
                ) hit
                WHERE d.doc_len > 16 * q.term_count
            ) p
            JOIN terms t ON t.term = p.term
        ) b
        WHERE category_filter IS NULL OR d.category = category_filter
    ), ranked AS (
        SELECT s.*,
               row_number() OVER (ORDER BY s.score DESC, s.doc_id) AS tr,
               row_number() OVER (ORDER BY s.distance, s.doc_id) AS vr,
               min(s.score) OVER () AS min_text, max(s.score) OVER () AS max_text,
               min(s.distance) OVER () AS min_dist, max(s.distance) OVER () AS max_dist
        FROM scored s
    ), fused AS (
        SELECT r.doc_id, r.score, r.distance,
               CASE fusion
                 WHEN 'rrf' THEN
                     CASE WHEN r.score > 0 THEN text_weight / (30 + r.tr) ELSE 0 END
                     + (1.0 - text_weight) / (30 + r.vr)
                 ELSE
                     coalesce(text_weight * (r.score - r.min_text) / nullif(r.max_text - r.min_text, 0), 0)
                     + coalesce((1.0 - text_weight) * (r.max_dist - r.distance)
                                / nullif(r.max_dist - r.min_dist, 0), 0)
               END AS value
        FROM ranked r
    )
    SELECT f.doc_id, f.score, f.distance, f.value FROM fused f
    ORDER BY f.value DESC, f.distance, f.doc_id LIMIT top_k;
END;
$$;
