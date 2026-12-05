-- One ANN traversal, small full-rescored window, one round trip, Top10 IDs.
WITH ann AS MATERIALIZED (
 SELECT doc_id,embedding <=> %(vector)s::floatvector AS distance
 FROM vexdb_hybrid.docs ORDER BY embedding <=> %(vector)s::floatvector LIMIT %(fetch)s
), pool AS MATERIALIZED (
 SELECT * FROM ann WHERE %(exclude)s::bigint IS NULL OR doc_id<>%(exclude)s::bigint
 ORDER BY distance,doc_id LIMIT %(candidates)s
), terms AS MATERIALIZED (
 SELECT s.term,ln(1.+(g.n-s.df+.5)/(s.df+.5))::float8 AS idf,
 g.total_len::float8/g.n AS avgdl
 FROM vexdb_hybrid.bm25_term_stats s CROSS JOIN vexdb_hybrid.bm25_corpus_stats g
 WHERE s.term=ANY(%(terms)s::text[]) AND s.df>0 AND g.n>0
), candidates AS MATERIALIZED (
 SELECT p.doc_id,d.doc_len,d.tokens FROM pool p JOIN vexdb_hybrid.docs d USING(doc_id)
 WHERE EXISTS(SELECT 1 FROM terms)
), lexical AS MATERIALIZED (
 /* LEXICAL_SCORE */
), ranges AS (
 SELECT p.*,coalesce(l.bm25,0)::float8 AS bm25,
 min(distance) OVER() AS best,max(distance) OVER() AS worst,
 max(coalesce(l.bm25,0)) OVER() AS max_bm25
 FROM pool p LEFT JOIN lexical l USING(doc_id)
), fused AS (
 SELECT r.*,CASE WHEN %(normalization)s='window' THEN
 (CASE WHEN max_bm25>0 THEN 1.-%(alpha)s::float8 ELSE 1. END)*
 CASE WHEN worst>best THEN (worst-distance)/(worst-best) ELSE 1. END
 + CASE WHEN max_bm25>0 THEN %(alpha)s::float8*bm25/max_bm25 ELSE 0. END
 ELSE (1.-%(alpha)s::float8)*(1.-distance)
 + %(alpha)s::float8*bm25/nullif(bm25+coalesce((SELECT sum(idf) FROM terms),0),0)
 END AS score
 FROM ranges r
)
SELECT doc_id FROM fused
ORDER BY coalesce(score,1.-distance) DESC,distance,doc_id LIMIT 10
