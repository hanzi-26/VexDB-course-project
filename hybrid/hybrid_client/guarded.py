"""Conservative deployment of frozen, ranking-preserving physical policies.

This is not a runtime latency guarantee: offline calibration can become stale.
Unknown contexts use the existing API; database errors are never hidden/retried.
"""
from dataclasses import asdict
from .search import SearchOptions,search
from .original_exact import query_bucket,search_original_exact,STATEMENTS


def search_guarded(connection,query_vector,query_terms=None,*,profile=None,options=None,
                   category=None,exclude_doc_id=None):
    options=options or SearchOptions()
    kwargs=dict(options=options,category=category,exclude_doc_id=exclude_doc_id)
    # Return before token copies/asdict on fallback. Original API validates input.
    if (not isinstance(profile,dict) or profile.get('version')!=1
        or profile.get('backend')!='routed' or category is not None):
        return search(connection,query_vector,query_terms,**kwargs)
    if isinstance(query_terms,(str,bytes)):raise ValueError('terms must be a token sequence')
    terms=list(query_terms or [])
    if any(not isinstance(t,str) or not t for t in terms):raise ValueError('invalid term')
    compatible=profile.get('options')==asdict(options)
    access=profile.get('access_policy',{}).get(query_bucket(terms)) if compatible else None
    if access not in STATEMENTS:return search(connection,query_vector,terms,**kwargs)
    return search_original_exact(connection,query_vector,terms,access=access,**kwargs)
