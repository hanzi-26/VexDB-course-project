WITH ann AS MATERIALIZED (
 SELECT doc_id,1.0-(embedding <=> %(vector)s::floatvector) AS dense
 FROM vexdb_hybrid.docs
 ORDER BY embedding <=> %(vector)s::floatvector LIMIT 101
), retained AS MATERIALIZED (
 SELECT * FROM ann WHERE %(exclude)s::bigint IS NULL OR doc_id<>%(exclude)s::bigint LIMIT 100
), pool AS MATERIALIZED (
 SELECT *,row_number() OVER () AS position FROM retained
), terms AS MATERIALIZED (
 SELECT s.term,ln(1.0+(g.n-s.df+0.5)/(s.df+0.5))::float8 AS idf,
        g.total_len::float8/g.n AS avgdl
 FROM vexdb_hybrid.bm25_term_stats s CROSS JOIN vexdb_hybrid.bm25_corpus_stats g
 WHERE s.term=ANY(%(terms)s::text[]) AND s.df>0 AND g.n>0
), candidates AS MATERIALIZED (
 SELECT p.doc_id,d.doc_len,d.tokens FROM pool p
 JOIN vexdb_hybrid.docs d USING(doc_id) WHERE p.position<=%(depth)s
), lexical AS MATERIALIZED (
 /* LEXICAL_SCORE */
), ranges AS (
 SELECT p.*,coalesce(l.bm25,0)::float8 AS bm25,
        min(p.dense) OVER () AS lo,max(p.dense) OVER () AS hi,
        max(coalesce(l.bm25,0)) OVER () AS max_bm25
 FROM pool p LEFT JOIN lexical l USING(doc_id)
)
SELECT doc_id,
 0.7*CASE WHEN hi>lo THEN greatest(0.,(dense-lo)/(hi-lo)) ELSE 1. END
 +0.3*CASE WHEN max_bm25>0 THEN bm25/max_bm25 ELSE 0. END AS score
FROM ranges ORDER BY score DESC,doc_id
