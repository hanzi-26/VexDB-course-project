"""Server-side exact physical plans with the original API validation contract.

Installation is explicit and transactional; original search() is untouched.
"""
from pathlib import Path
import json
from math import isfinite
from .search import SearchOptions,SearchHit

PLANS=('point','forward','doc_batch','term_batch')


def install_server_exact(connection):
    """Install four invoker-rights functions in an existing 1.12 corpus."""
    with connection.transaction():
        connection.execute((Path(__file__).parent/'sql/server_exact_install.sql').read_text(),prepare=False)


def uninstall_server_exact(connection):
    with connection.transaction():
        for plan in PLANS:
            connection.execute('DROP FUNCTION IF EXISTS vexdb_hybrid.search_exact_'+plan+'(floatvector,text[],integer,integer,integer,double precision,text,bigint,text)')


def search_server_exact(connection,query_vector,query_terms=None,*,options=None,category=None,exclude_doc_id=None,access='point'):
    options=options or SearchOptions()
    if access not in PLANS:raise ValueError('invalid physical access plan')
    if not isinstance(query_vector,str):
        values=query_vector.tolist() if hasattr(query_vector,'tolist') else list(query_vector)
        if not values or not all(isfinite(x) for x in values) or not any(x!=0 for x in values):raise ValueError('invalid vector')
        query_vector=json.dumps(values,allow_nan=False)
    if isinstance(query_terms,(str,bytes)):raise ValueError('query_terms must be a token sequence')
    terms=list(query_terms or [])
    if any(not isinstance(t,str) or not t for t in terms):raise ValueError('invalid term')
    if category is not None and not isinstance(category,str):raise ValueError('invalid category')
    sql='SELECT * FROM vexdb_hybrid.search_exact_'+access+'(%s::floatvector,%s::text[],%s,%s,%s,%s,%s,%s,%s)'
    params=(query_vector,terms,options.top_k,options.vector_candidates,options.bm25_candidates,options.text_weight,category,exclude_doc_id,options.scoring_path)
    return [SearchHit(*row) for row in connection.execute(sql,params,prepare=True).fetchall()]
