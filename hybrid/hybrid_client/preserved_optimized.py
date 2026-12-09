"""Equivalent cross-RRF execution: reuse complete lexical scores.

Candidate sets, branch ranks and scores are unchanged. Missing vector-only
BM25 scores are computed with point or batched covering-index access.
"""
from .impact import _POINT
from .preserved import PreservedOptions,statement,parameters


def optimized_statement(options, scoring_path='point'):
    if scoring_path not in ('point','batch'):
        raise ValueError('unknown scoring path')
    sql=statement(options)
    if scoring_path=='batch' and options.lexical_source=='impact':
        lexical_batch='''
 SELECT p.doc_id,sum(t.idf*(p.tf*2.2)/
 (p.tf+1.2*(.25+.75*p.impact_doc_len/t.avgdl)) ORDER BY t.term)::float8 AS bm25
 FROM vexdb_hybrid.postings p JOIN all_terms t ON t.term=p.term
 WHERE p.doc_id=ANY(ARRAY(SELECT doc_id FROM lexical_candidates))
 GROUP BY p.doc_id
'''
        sql=sql.replace(_POINT,lexical_batch)
    if options.fusion!='cross_rrf':return sql
    original=_POINT.replace('lexical_candidates l','pool l')
    if scoring_path=='point':
        missing=original.replace('FROM pool l CROSS JOIN all_terms t',
            'FROM missing_bm l CROSS JOIN all_terms t')
    else:
        missing='''
 SELECT p.doc_id,sum(t.idf*(p.tf*2.2)/
 (p.tf+1.2*(.25+.75*p.impact_doc_len/t.avgdl)) ORDER BY t.term)::float8 AS bm25
 FROM vexdb_hybrid.postings p JOIN all_terms t ON t.term=p.term
 WHERE p.doc_id=ANY(ARRAY(SELECT doc_id FROM missing_bm))
 GROUP BY p.doc_id
'''
    return sql.replace(', complete_bm AS MATERIALIZED (\n'+original+'), scored AS MATERIALIZED (',
        ''', missing_bm AS MATERIALIZED (
 SELECT p.doc_id FROM pool p WHERE NOT EXISTS(SELECT 1 FROM lexical l WHERE l.doc_id=p.doc_id)
), complete_bm AS MATERIALIZED (
 SELECT doc_id,bm25 FROM lexical UNION ALL
''' + missing + '''), scored AS MATERIALIZED (''')


def inspect_preserved_optimized(connection,vector,terms,*,options=None,exclude_doc_id=None,scoring_path='point'):
    options=options or PreservedOptions(fusion='cross_rrf',lexical_source='impact')
    sql=optimized_statement(options,scoring_path)+'SELECT doc_id,distance,bm25,ann_hit,lexical_hit,score,dense_rank,lexical_rank FROM fused ORDER BY score DESC,doc_id'
    return connection.execute(sql,parameters(vector,terms,options,exclude_doc_id),prepare=True).fetchall()


def search_preserved_optimized(connection,vector,terms,*,options=None,exclude_doc_id=None,scoring_path='point'):
    options=options or PreservedOptions(fusion='cross_rrf',lexical_source='impact')
    sql=optimized_statement(options,scoring_path)+'SELECT doc_id FROM fused ORDER BY score DESC,doc_id LIMIT 10'
    return [r[0] for r in connection.execute(sql,parameters(vector,terms,options,exclude_doc_id),prepare=True).fetchall()]
