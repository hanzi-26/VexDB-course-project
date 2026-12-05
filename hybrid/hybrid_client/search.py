"""Lightweight client for the local PostgreSQL 1.12 search API; no model import."""
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path

_CONFIG=json.loads((Path(__file__).parent/'profiles.json').read_text())
_DEFAULT=_CONFIG['profiles'][_CONFIG['default']]


@dataclass(frozen=True)
class SearchOptions:
    top_k: int=10
    vector_candidates: int=_DEFAULT['vector_candidates']
    bm25_candidates: int=_DEFAULT['bm25_candidates']
    text_weight: float=_DEFAULT['text_weight']
    scoring_path: str='auto'

    def __post_init__(self):
        if any(type(x) is not int for x in (self.top_k,self.vector_candidates,self.bm25_candidates)):
            raise ValueError('candidate counts must be integers')
        if not 1<=self.top_k<=self.vector_candidates<=2000 or not 0<=self.bm25_candidates<=self.vector_candidates:
            raise ValueError('invalid candidate budget')
        if not isfinite(self.text_weight) or not 0<=self.text_weight<=1:
            raise ValueError('text_weight must be finite and between 0 and 1')
        if self.scoring_path not in ('auto','point','forward'):
            raise ValueError('invalid scoring path')

    @classmethod
    def profile(cls,name=None,**overrides):
        selected=name or _CONFIG['default']
        if selected not in _CONFIG['profiles']:raise ValueError('unknown retrieval profile')
        return cls(**(_CONFIG['profiles'][selected]|overrides))


@dataclass(frozen=True)
class SearchHit:
    doc_id: int
    bm25_score: float
    vector_distance: float
    hybrid_score: float
    bm25_evaluated: bool
    candidate_count: int
    retrieval_path: str


def search(connection,query_vector,query_terms=None,*,options=None,category=None,exclude_doc_id=None):
    """Search one corpus in one SQL call. Caller controls transactions/timeouts.

    Category is a business filter, not a tenant authorization mechanism.
    Filtered queries use exact eligible-vector search; statistics are global.
    bm25_evaluated=False means unscored, not a measured zero BM25 score.
    """
    options=options or SearchOptions.profile()
    if not isinstance(query_vector,str):
        values=query_vector.tolist() if hasattr(query_vector,'tolist') else list(query_vector)
        if not values or any(not isfinite(v) for v in values) or not any(v!=0 for v in values):
            raise ValueError('query_vector must be finite and nonzero')
        query_vector=json.dumps(values,allow_nan=False)
    if isinstance(query_terms,(str,bytes)):raise ValueError('query_terms must be a sequence of tokens, not a string')
    terms=list(query_terms or [])
    if any(not isinstance(t,str) or not t for t in terms):raise ValueError('query_terms must contain nonempty strings')
    if category is not None and not isinstance(category,str):raise ValueError('category must be a string or None')
    rows=connection.execute('SELECT * FROM vexdb_hybrid.search(%s::floatvector,%s::text[],%s,%s,%s,%s,%s,%s,%s)',
        (query_vector,terms,options.top_k,options.vector_candidates,options.bm25_candidates,
         options.text_weight,category,exclude_doc_id,options.scoring_path),prepare=True).fetchall()
    return [SearchHit(*row) for row in rows]
