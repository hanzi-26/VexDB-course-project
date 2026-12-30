-- This template is expanded into two static PL/pgSQL statements at installation.
WITH ann AS MATERIALIZED (
    SELECT d.doc_id, d.doc_len{tokens},
           d.embedding OPERATOR(public.<=>) query_vector AS distance
    FROM vexdb_hybrid.docs d
    ORDER BY d.embedding OPERATOR(public.<=>) query_vector
    LIMIT 101
), retained AS (
    SELECT a.* FROM ann a
    WHERE exclude_doc_id IS NULL OR a.doc_id <> exclude_doc_id
    -- Force a fresh sort after ANN. The 101st hit may precede the end of
    -- the first batch. Reusing ANN pathkeys changes the normalization range.
    ORDER BY a.distance + 0.0::float8, a.doc_id LIMIT 100
), pool AS MATERIALIZED (
    SELECT r.*, 1.0-r.distance AS dense,
           row_number() OVER (ORDER BY r.distance, r.doc_id) AS position
    FROM retained r
), terms AS MATERIALIZED (
    SELECT s.term, ln(1.0+(g.n-s.df+0.5)/(s.df+0.5))::float8 AS idf,
           g.total_len::float8/g.n AS avgdl
    FROM vexdb_hybrid.bm25_term_stats s CROSS JOIN vexdb_hybrid.bm25_corpus_stats g
    WHERE s.term=ANY(clean_terms) AND s.df>0 AND g.n>0
), lexical AS (
    SELECT c.doc_id, sum(t.idf*(h.tf*2.2)/
        (h.tf+1.2*(0.25+0.75*c.doc_len/t.avgdl)) ORDER BY t.term)::float8 AS score
    FROM pool c
    {access}
    WHERE c.position<=50
    GROUP BY c.doc_id
), ranges AS (
    SELECT p.doc_id,p.distance,p.dense,p.position,coalesce(l.score,0)::float8 AS text_score,
           min(p.dense) OVER () AS lo,max(p.dense) OVER () AS hi,
           max(coalesce(l.score,0)) OVER () AS max_text,count(*) OVER ()::integer AS total
    FROM pool p LEFT JOIN lexical l ON l.doc_id=p.doc_id
), fused AS (
    SELECT r.*,
      (1.0-CASE WHEN r.max_text>0 THEN 0.3::float8 ELSE 0. END)*
        CASE WHEN r.hi>r.lo THEN greatest(0.,(r.dense-r.lo)/(r.hi-r.lo)) ELSE 1. END
      +CASE WHEN r.max_text>0 THEN 0.3::float8*r.text_score/r.max_text ELSE 0. END AS score
    FROM ranges r
)
SELECT f.doc_id,f.text_score,f.distance,f.score,
       f.position<=50 AND EXISTS(SELECT 1 FROM terms),f.total,'ann_window_{path}'::text
FROM fused f ORDER BY f.score DESC,f.distance,f.doc_id LIMIT 10;
