WITH ann AS MATERIALIZED (
 SELECT doc_id,1.0-(embedding <=> %(vector)s::floatvector) AS cosine
 FROM vexdb_hybrid.docs ORDER BY embedding <=> %(vector)s::floatvector LIMIT 101
), dense AS MATERIALIZED (
 SELECT a.*,row_number() OVER(ORDER BY cosine DESC,doc_id) AS rank
 FROM ann a WHERE %(exclude)s::bigint IS NULL OR a.doc_id<>%(exclude)s::bigint
 ORDER BY cosine DESC,doc_id LIMIT 100
), terms AS MATERIALIZED (
 SELECT s.term,s.df,ln(1.+(g.n-s.df+.5)/(s.df+.5))::float8 AS idf,g.total_len::float8/g.n AS avgdl
 FROM vexdb_hybrid.bm25_term_stats s CROSS JOIN vexdb_hybrid.bm25_corpus_stats g
 WHERE s.term=ANY(%(terms)s::text[]) AND s.df>0 AND g.n>0
), affordable AS MATERIALIZED (
 SELECT t.term FROM (
 SELECT term,sum(df) OVER(ORDER BY df,term) AS reads FROM terms WHERE df<=32
 ) t WHERE t.reads<=64
), ids AS MATERIALIZED (
 SELECT doc_id FROM dense UNION
 SELECT p.doc_id FROM affordable a JOIN vexdb_hybrid.postings p USING(term)
 WHERE %(exclude)s::bigint IS NULL OR p.doc_id<>%(exclude)s::bigint
), candidates AS MATERIALIZED (
 SELECT d.doc_id,d.doc_len,d.tokens,a.rank,
 coalesce(a.cosine,1.0-(d.embedding <=> %(vector)s::floatvector)) AS cosine
 FROM ids i JOIN vexdb_hybrid.docs d USING(doc_id) LEFT JOIN dense a USING(doc_id)
), lexical AS MATERIALIZED (
 /* LEXICAL_SCORE */
)
SELECT c.doc_id,c.cosine,coalesce(l.bm25,0)::float8,c.rank
FROM candidates c LEFT JOIN lexical l USING(doc_id)
