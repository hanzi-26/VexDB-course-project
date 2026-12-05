"""Small score-aware fusion; consumes scores already produced by retrievers."""
from math import log1p


def fuse(dense, lexical, cosine_scores, bm25_scores, text_weight=0.3,
         method='cc_linear', depth=100, top_k=10):
    """dense/lexical are ordered ids; score maps cover their candidate union.

    The dense branch defines its own score range; BM25-only weak-semantic
    candidates get zero dense contribution. No model inference is performed.
    """
    if not 0<=text_weight<=1:raise ValueError('text_weight must be between0 and1')
    if not text_weight:return list(dense[:top_k])
    d=list(dense[:depth]);b=list(lexical[:depth])
    if method=='window_cc':
        b=sorted((doc for doc in d if bm25_scores.get(doc,0)>0),key=lambda doc:(-bm25_scores[doc],doc))
    candidates=set(d)|set(b)
    if method.startswith('rrf'):
        k=int(method[3:]);scores={doc:(1-text_weight)/(k+i) for i,doc in enumerate(d,1)}
        for i,doc in enumerate(b,1):scores[doc]=scores.get(doc,0)+text_weight/(k+i)
    else:
        lo=min((cosine_scores[x] for x in d),default=0.0)
        hi=max((cosine_scores[x] for x in d),default=0.0)
        transform=log1p if method=='cc_log' else lambda x:x
        max_text=max((transform(max(0.,bm25_scores[x])) for x in b),default=0.)
        scores={}
        for doc in candidates:
            semantic=max(0.,(cosine_scores[doc]-lo)/(hi-lo)) if hi>lo else float(doc in d)
            lexical=transform(max(0.,bm25_scores.get(doc,0)))/max_text if max_text else 0.
            scores[doc]=(1-text_weight)*semantic+text_weight*lexical
    return sorted(scores,key=lambda x:(-scores[x],x))[:top_k]
