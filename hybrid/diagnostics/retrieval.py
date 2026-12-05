"""Exact static-corpus BM25, cosine and document-level chunk retrieval for diagnosis."""
from collections import Counter,defaultdict
from math import log2
import numpy as np


class BM25:
    def __init__(self,tokens):
        n=len(tokens);lengths=np.asarray([len(t) for t in tokens],dtype=np.float64)
        self.norm=1.2*(.25+.75*lengths/lengths.mean())
        postings=defaultdict(list)
        for i,terms in enumerate(tokens):
            for term,tf in Counter(terms).items():postings[term].append((i,tf))
        self.postings={t:(np.asarray([x[0] for x in rows]),np.asarray([x[1] for x in rows],dtype=np.float64),
                       float(np.log(1+(n-len(rows)+.5)/(len(rows)+.5)))) for t,rows in postings.items()}
        self.n=n
    def score(self,terms):
        scores=np.zeros(self.n,dtype=np.float64)
        for term in set(terms):
            if term not in self.postings:continue
            ids,tf,idf=self.postings[term]
            scores[ids]+=idf*(tf*2.2)/(tf+self.norm[ids])
        return scores


def top(scores,ids,qid,k=100,positive_only=False):
    # docs are already ordered lexically by original document id.
    order=np.argsort(-scores,kind='stable')
    return [ids[i] for i in order if ids[i]!=qid and (not positive_only or scores[i]>0)][:k]


def rrf(text,dense,depth):
    scores=defaultdict(float)
    for rows in (text[:depth],dense[:depth]):
        for i,d in enumerate(rows,1):scores[d]+=.5/(60+i)
    return sorted(scores,key=lambda d:(-scores[d],d))


def recall(ranked,judged,k):
    positive={d for d,r in judged.items() if r>0}
    return len(set(ranked[:k])&positive)/len(positive)


def oracle(pool,judged):
    from standard_metrics import quality
    ranked=sorted(set(pool),key=lambda d:(-judged.get(d,0),d))
    return {'recall_pool':recall(ranked,judged,len(ranked)),'oracle_ndcg@10':quality(ranked,judged)[0],
            'oracle_recall@10':recall(ranked,judged,10),'pool_size':len(pool)}
