WITH terms AS MATERIALIZED (
 SELECT s.term,ln(1.0+(g.n-s.df+0.5)/(s.df+0.5))::float8 AS idf,
        g.total_len::float8/g.n AS avgdl
 FROM vexdb_hybrid.bm25_term_stats s
 CROSS JOIN vexdb_hybrid.bm25_corpus_stats g
 WHERE s.term=ANY(%s::text[]) AND s.df>0 AND g.n>0
), candidates AS MATERIALIZED (
 SELECT doc_id,doc_len FROM vexdb_hybrid.docs WHERE doc_id=ANY(%s::bigint[])
)
SELECT c.doc_id,coalesce(sum(t.idf*(p.tf*2.2)/(p.tf+1.2*(0.25+0.75*c.doc_len/t.avgdl)) ORDER BY t.term),0)::float8
FROM candidates c CROSS JOIN terms t
LEFT JOIN LATERAL (
 SELECT p.tf FROM vexdb_hybrid.postings p
 WHERE p.term=t.term AND p.doc_id=c.doc_id LIMIT 1
) p ON true
GROUP BY c.doc_id
