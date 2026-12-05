-- Dense-first safe pruning for THIS fixed-window, saturating-score objective.
-- Not UniGraph's graph index and not complete-list EAHR/RRF.
WITH ann AS MATERIALIZED (
 SELECT doc_id,embedding <=> %(vector)s::floatvector AS distance
 FROM vexdb_hybrid.docs ORDER BY embedding <=> %(vector)s::floatvector LIMIT 101
), retained AS MATERIALIZED (
 SELECT * FROM ann WHERE %(exclude)s::bigint IS NULL OR doc_id<>%(exclude)s::bigint
 ORDER BY distance,doc_id LIMIT 100
), dense AS MATERIALIZED (
 SELECT *,row_number() OVER(ORDER BY distance,doc_id) AS position,
 min(distance) OVER() AS best,max(distance) OVER() AS worst
 FROM retained
), terms AS MATERIALIZED (
 SELECT s.term,ln(1.+(g.n-s.df+.5)/(s.df+.5))::float8 AS idf,g.total_len::float8/g.n AS avgdl
 FROM vexdb_hybrid.bm25_term_stats s CROSS JOIN vexdb_hybrid.bm25_corpus_stats g
 WHERE s.term=ANY(%(terms)s::text[]) AND s.df>0 AND g.n>0
), scale AS MATERIALIZED (
 SELECT coalesce(sum(idf),0)::float8 AS idf_sum FROM terms
), normalized AS MATERIALIZED (
 SELECT d.*,CASE WHEN worst>best THEN greatest(0.,(worst-distance)/(worst-best)) ELSE 1. END AS dense_score,
        s.idf_sum,CASE WHEN s.idf_sum>0 THEN %(alpha)s::float8 ELSE 0. END AS alpha
 FROM dense d CROSS JOIN scale s
), bounds AS MATERIALIZED (
 SELECT n.*,(1-alpha)*dense_score AS base,
        min((1-alpha)*dense_score) FILTER(WHERE position<=10) OVER() AS threshold
 FROM normalized n
), pool AS MATERIALIZED (
 SELECT b.*,NOT %(prune)s::boolean OR base+alpha*(11./16.)+1e-12>=threshold AS eligible
 FROM bounds b
), candidates AS MATERIALIZED (
 SELECT p.doc_id,d.doc_len,d.tokens FROM pool p JOIN vexdb_hybrid.docs d USING(doc_id)
 WHERE p.eligible AND p.alpha>0
), lexical AS MATERIALIZED (
 /* LEXICAL_SCORE */
), scored AS (
 SELECT p.*,coalesce(l.bm25,0)::float8 AS bm25 FROM pool p LEFT JOIN lexical l USING(doc_id)
)
SELECT doc_id,
 CASE WHEN eligible THEN base+CASE WHEN idf_sum>0 THEN alpha*bm25/(bm25+idf_sum) ELSE 0. END END AS score,
 eligible AND alpha>0 AS bm25_evaluated,
 base+alpha*(11./16.) AS upper_bound,threshold,distance
FROM scored ORDER BY score DESC NULLS LAST,distance,doc_id
