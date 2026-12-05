WITH ann AS MATERIALIZED (
 SELECT doc_id,embedding <=> %(vector)s::floatvector AS distance
 FROM vexdb_hybrid.docs ORDER BY embedding <=> %(vector)s::floatvector LIMIT %(fetch)s
), dense AS MATERIALIZED (
 SELECT * FROM ann WHERE %(exclude)s::bigint IS NULL OR doc_id<>%(exclude)s::bigint
 ORDER BY distance,doc_id LIMIT %(ann)s
), all_terms AS MATERIALIZED (
 SELECT s.term,s.df,ln(1.+(g.n-s.df+.5)/(s.df+.5))::float8 AS idf,
 g.total_len::float8/g.n AS avgdl
 FROM vexdb_hybrid.bm25_term_stats s CROSS JOIN vexdb_hybrid.bm25_corpus_stats g
 WHERE s.term=ANY(%(terms)s::text[]) AND s.df>0 AND g.n>0
), selected_terms AS MATERIALIZED (
 SELECT * FROM all_terms ORDER BY idf DESC,term LIMIT %(max_terms)s
), impact_hits AS MATERIALIZED (
 SELECT p.doc_id,t.term,t.idf*(p.tf*2.2)/
 (p.tf+1.2*(.25+.75*p.impact_doc_len/t.avgdl)) AS contribution
 FROM selected_terms t CROSS JOIN LATERAL (
  SELECT p.doc_id,p.tf,p.impact_doc_len FROM vexdb_hybrid.postings p
  WHERE p.term=t.term
  ORDER BY p.impact_value DESC,p.doc_id LIMIT %(per_term_fetch)s
 ) p
 WHERE %(exclude)s::bigint IS NULL OR p.doc_id<>%(exclude)s::bigint
), lexical_candidates AS MATERIALIZED (
 SELECT doc_id,sum(contribution ORDER BY term) AS partial_score FROM impact_hits
 GROUP BY doc_id ORDER BY partial_score DESC,doc_id LIMIT %(lexical)s
), lexical_scores AS MATERIALIZED (
 -- Complete query-term BM25 for selected lexical candidates, using live stats.
 /* LEXICAL_SCORE */
), cross_scored AS MATERIALIZED (
 SELECT a.doc_id,a.distance,coalesce(l.bm25,0)::float8 AS bm25,true AS ann_hit,
 l.doc_id IS NOT NULL AS lexical_hit
 FROM dense a LEFT JOIN lexical_scores l USING(doc_id)
 UNION ALL
 SELECT l.doc_id,d.embedding <=> %(vector)s::floatvector AS distance,l.bm25,
 false AS ann_hit,true AS lexical_hit
 FROM lexical_scores l JOIN vexdb_hybrid.docs d USING(doc_id)
 WHERE NOT EXISTS(SELECT 1 FROM dense a WHERE a.doc_id=l.doc_id)
), ranked AS MATERIALIZED (
 SELECT c.*,row_number() OVER(ORDER BY distance,doc_id) AS dense_rank,
 CASE WHEN lexical_hit THEN row_number() OVER(ORDER BY lexical_hit DESC,bm25 DESC,doc_id) END AS lexical_rank
 FROM cross_scored c
), fused AS (
 SELECT r.*,CASE WHEN %(fusion)s='rrf' THEN
 (1.-%(weight)s::float8)/(%(rrf_k)s::float8+dense_rank)
 +CASE WHEN lexical_hit THEN %(weight)s::float8/(%(rrf_k)s::float8+lexical_rank) ELSE 0. END
 ELSE (1.-%(weight)s::float8)*(1.-distance)
 +CASE WHEN bm25>0 THEN %(weight)s::float8*bm25/
 (bm25+(SELECT sum(idf) FROM all_terms)) ELSE 0. END END AS score
 FROM ranked r
)
/* OUTPUT */
