"""Optional single-statement common-case path; default server API is unchanged."""
import json
from math import isfinite
from pathlib import Path
from .search import search,SearchOptions,SearchHit
from .window_sql import _POINT,_FORWARD

_SQL=(Path(__file__).parent/'sql/window_fast.sql').read_text()
_STATEMENTS={k:_SQL.replace('/* LEXICAL_SCORE */',body) for k,body in [('point',_POINT),('forward',_FORWARD)]}


def search_fast(connection,query_vector,query_terms=None,*,options=None,category=None,exclude_doc_id=None):
    """Same API semantics for window100, alpha0.3; other settings use server API.

    All relations use invoker permissions and the caller's RLS. No timeout or
    authorization fallback is performed. Kept opt-in until regression completes.
    """
    options=options or SearchOptions.profile()
    if category is not None or options.vector_candidates!=100 or options.bm25_candidates not in (20,50,100) or options.text_weight!=.3:
        return search(connection,query_vector,query_terms,options=options,category=category,exclude_doc_id=exclude_doc_id)
    values=json.loads(query_vector) if isinstance(query_vector,str) else (query_vector.tolist() if hasattr(query_vector,'tolist') else list(query_vector))
    if not values or any(not isinstance(v,(int,float)) or isinstance(v,bool) or not isfinite(v) for v in values) or not any(v!=0 for v in values):
        raise ValueError('query_vector must be finite and nonzero')
    if isinstance(query_terms,(str,bytes)):raise ValueError('query_terms must be a token sequence')
    terms=list(query_terms or [])
    if any(not isinstance(t,str) or not t for t in terms):raise ValueError('invalid token')
    terms=sorted(set(terms))
    path=options.scoring_path
    if path=='auto':path='forward' if len(terms)>=24 else 'point'
    rows=connection.execute(_STATEMENTS[path],dict(vector=json.dumps(values,allow_nan=False),terms=terms,
        depth=options.bm25_candidates,exclude=exclude_doc_id,top_k=options.top_k,path='ann_window_'+path),prepare=True).fetchall()
    return [SearchHit(*row) for row in rows]
