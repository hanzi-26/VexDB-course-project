"""Ranking-preserving execution plans for the original 1.12 hybrid scorer.

Same ANN window, BM25 window, normalization and tie order. No model or schema
mutation. Physical access choices only; global statistics and invoker RLS apply.
"""
import json
from math import isfinite
from pathlib import Path
from .search import SearchOptions,SearchHit
from .window_sql import _POINT,_FORWARD

_TEMPLATE=(Path(__file__).parent/'sql/window_fast.sql').read_text()
_TEMPLATE=_TEMPLATE.replace('LIMIT 101','LIMIT %(fetch)s').replace('LIMIT 100','LIMIT %(ann)s')
_TEMPLATE=_TEMPLATE.replace('THEN 0.7 ELSE 1.', 'THEN (1.-%(weight)s::float8) ELSE 1.')
_TEMPLATE=_TEMPLATE.replace('0.3*bm25','%(weight)s::float8*bm25')
_TEMPLATE=_TEMPLATE.replace('AND EXISTS(SELECT 1 FROM terms)', 'AND %(weight)s::float8>0 AND EXISTS(SELECT 1 FROM terms)')
_TEMPLATE=_TEMPLATE.replace('AND g.n>0','AND g.n>0 AND %(weight)s::float8>0 AND %(depth)s>0')
# Preserve the original exact eligible-vector search for category filtering.
_START=_TEMPLATE.index('WITH ann AS MATERIALIZED')
_END=_TEMPLATE.index(', pool AS MATERIALIZED')
_TEMPLATE='''WITH ann AS MATERIALIZED (
 SELECT doc_id,embedding <=> %(vector)s::floatvector AS distance
 FROM vexdb_hybrid.docs WHERE %(category)s::text IS NULL
 ORDER BY embedding <=> %(vector)s::floatvector LIMIT %(fetch)s
), filtered AS MATERIALIZED (
 SELECT doc_id,embedding <=> %(vector)s::floatvector AS distance
 FROM vexdb_hybrid.docs WHERE %(category)s::text IS NOT NULL AND category=%(category)s
 AND (%(exclude)s::bigint IS NULL OR doc_id<>%(exclude)s)
 ORDER BY (embedding <=> %(vector)s::floatvector)+0.,doc_id LIMIT %(ann)s
), eligible AS MATERIALIZED (
 SELECT * FROM ann WHERE %(exclude)s::bigint IS NULL OR doc_id<>%(exclude)s
 UNION ALL SELECT * FROM filtered
), retained AS MATERIALIZED (
 SELECT * FROM eligible ORDER BY distance,doc_id LIMIT %(ann)s
)''' + _TEMPLATE[_END:]
_DOC='''
 SELECT c.doc_id,sum(t.idf*(p.tf*2.2)/
 (p.tf+1.2*(0.25+0.75*c.doc_len/t.avgdl)) ORDER BY t.term)::float8 AS bm25
 FROM candidates c CROSS JOIN LATERAL (
 SELECT p.term,p.tf FROM vexdb_hybrid.postings p WHERE p.doc_id=c.doc_id OFFSET 0
 ) p JOIN terms t ON t.term=p.term GROUP BY c.doc_id
'''
_TERM='''
 SELECT p.doc_id,sum(t.idf*(p.tf*2.2)/
 (p.tf+1.2*(0.25+0.75*c.doc_len/t.avgdl)) ORDER BY t.term)::float8 AS bm25
 FROM terms t CROSS JOIN LATERAL (
 SELECT p.doc_id,p.tf FROM vexdb_hybrid.postings p WHERE p.term=t.term
 AND p.doc_id=ANY(ARRAY(SELECT doc_id FROM candidates)) OFFSET 0
 ) p JOIN candidates c ON c.doc_id=p.doc_id GROUP BY p.doc_id
'''
_BODIES={'point':_POINT,'forward':_FORWARD,'doc_batch':_DOC,'term_batch':_TERM}
STATEMENTS={}
for name,body in _BODIES.items():
    sql=_TEMPLATE.replace('/* LEXICAL_SCORE */',body)
    if name!='forward':sql=sql.replace('d.doc_len,d.tokens','d.doc_len')
    STATEMENTS[name]=sql


def search_original_exact(connection,query_vector,query_terms=None,*,options=None,
                          category=None,exclude_doc_id=None,access='term_batch'):
    """Same result semantics as search(); access is an explicit physical plan.

    Caller owns ef_search and transaction settings. No calibration or labels are
    consulted here. This does not install indexes or change the existing API.
    """
    options=options or SearchOptions()
    if access not in STATEMENTS:raise ValueError('invalid access plan')
    if isinstance(query_vector,str):
        text=query_vector.strip()
        if not text.startswith('[') or not text.endswith(']'):raise ValueError('invalid vector')
        values=[float(x) for x in text[1:-1].split(',')]
        if not isinstance(values,list) or not values or not all(isinstance(x,(int,float)) and isfinite(x) for x in values) or not any(x!=0 for x in values):raise ValueError('invalid vector')
    else:
        values=query_vector.tolist() if hasattr(query_vector,'tolist') else list(query_vector)
        if not values or not all(isfinite(x) for x in values) or not any(x!=0 for x in values):raise ValueError('invalid vector')
        query_vector=json.dumps(values,allow_nan=False)
    if isinstance(query_terms,(str,bytes)):raise ValueError('terms must be a token sequence')
    terms=list(query_terms or [])
    if any(not isinstance(t,str) or not t for t in terms):raise ValueError('invalid term')
    if category is not None and not isinstance(category,str):raise ValueError('invalid category')
    params=dict(vector=query_vector,terms=sorted(set(terms)),fetch=options.vector_candidates+1,
        ann=options.vector_candidates,depth=options.bm25_candidates,weight=options.text_weight,
        exclude=exclude_doc_id,category=category,top_k=options.top_k,
        path=('ann_window_' if category is None else 'filtered_exact_')+access)
    rows=connection.execute(STATEMENTS[access],params,prepare=True).fetchall()
    return [SearchHit(*r) for r in rows]


def query_bucket(terms):
    n=len(set(terms))
    return 'short' if n<8 else 'medium' if n<24 else 'long'


def search_original_profile(connection,query_vector,query_terms=None,*,policy,**kwargs):
    """Use a frozen, label-free calibration policy; missing bins use old access.

    Policies choose physical access only. Candidate budgets and weights remain
    controlled by SearchOptions, never by the policy.
    """
    if isinstance(query_terms,(str,bytes)):raise ValueError('terms must be a token sequence')
    terms=list(query_terms or [])
    fallback='forward' if len(set(terms))>=24 else 'point'
    return search_original_exact(connection,query_vector,terms,access=policy.get(query_bucket(terms),fallback),**kwargs)
