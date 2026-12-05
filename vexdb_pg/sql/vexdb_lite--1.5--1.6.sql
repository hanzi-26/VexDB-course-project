-- Cache DF and IDF per distinct term before joining to individual hits.
CREATE OR REPLACE FUNCTION vexdb_hybrid.identifier_bm25(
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
    ), frequencies AS MATERIALIZED (
        SELECT t.term, (SELECT count(*) FROM vexdb_hybrid.postings p WHERE p.term = t.term) AS df
        FROM (SELECT DISTINCT h.term FROM hits h) t
    ), corpus AS (
        SELECT count(*) AS n, avg(d.doc_len)::double precision AS avgdl
        FROM vexdb_hybrid.docs d
        WHERE EXISTS (SELECT FROM hits)
    ), statistics AS MATERIALIZED (
        SELECT f.term, c.avgdl,
               ln(1.0 + (c.n - f.df + 0.5) / (f.df + 0.5))::double precision AS idf
        FROM frequencies f CROSS JOIN corpus c
    ), contributions AS (
        SELECT h.doc_id, h.term,
               s.idf * (h.tf * 2.2) / (h.tf + 1.2 * (0.25 + 0.75 * h.doc_len / s.avgdl)) AS value
        FROM hits h JOIN statistics s ON s.term = h.term
        UNION ALL
        -- Preserve exact matches with no lexical tokens without a second doc join.
        SELECT m.doc_id, NULL::text, 0::double precision FROM matched m
    )
    SELECT c.doc_id, sum(c.value ORDER BY c.term NULLS LAST) AS score
    FROM contributions c
    GROUP BY c.doc_id
    ORDER BY score DESC, c.doc_id
    LIMIT candidate_limit;
$$;
