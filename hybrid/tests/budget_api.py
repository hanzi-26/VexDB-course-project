"""Independent token-count BM25 reference for the experimental budget SQL."""
from collections import Counter
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks'),str(ROOT/'diagnostics')]
import psycopg
import optimize_hybrid as opt
from hybrid_client.budget import RetrievalBudget,configure_budget,search_budget
from sift_concurrency import settings


def main():
    ids,queries,labels,meta=opt.inputs('nfcorpus');exclusions={d:i+1 for i,d in enumerate(ids)}
    tested=0
    with psycopg.connect(**settings(),dbname='vexdb_bound113_nfcorpus',autocommit=True) as c:
        opt.configure(c);c.execute('SET plan_cache_mode=force_generic_plan')
        for ef,k in ((20,20),(64,40)):
            for norm,alpha in (('window',.3),('saturated_cosine',.05)):
                budget=RetrievalBudget(ef,k,alpha,norm);configure_budget(c,budget)
                for q in queries[:4]:
                    long_terms=sorted(set(t for query in queries[:20] for t in query[1]))
                    assert len(long_terms)>=24
                    for terms in (q[1],[],['__missing_budget_term__'],q[1]+q[1],long_terms):
                        raw=c.execute('SELECT doc_id,embedding <=> %s::floatvector FROM vexdb_hybrid.docs '
                            'ORDER BY embedding <=> %s::floatvector LIMIT %s',(q[2],q[2],k+1),prepare=True).fetchall()
                        pool=sorted([(d,dist) for d,dist in raw if d!=exclusions.get(q[0])],key=lambda r:(r[1],r[0]))[:k]
                        n,total=c.execute('SELECT n,total_len FROM vexdb_hybrid.bm25_corpus_stats').fetchone()
                        stats=c.execute('SELECT term,df FROM vexdb_hybrid.bm25_term_stats WHERE term=ANY(%s)',(sorted(set(terms)),)).fetchall()
                        idfs={t:math.log(1+(n-df+.5)/(df+.5)) for t,df in stats};avg=total/n
                        docs=c.execute('SELECT doc_id,tokens,doc_len FROM vexdb_hybrid.docs WHERE doc_id=ANY(%s)',([r[0] for r in pool],)).fetchall()
                        bm={}
                        for d,tokens,dl in docs:
                            counts=Counter(tokens)
                            bm[d]=sum(idf*counts[t]*2.2/(counts[t]+1.2*(.25+.75*dl/avg))
                                      for t,idf in sorted(idfs.items()))
                        maximum=max(bm.values());best=min(dist for d,dist in pool);worst=max(dist for d,dist in pool)
                        def score(row):
                            d,dist=row
                            if norm=='window':
                                a=alpha if maximum>0 else 0
                                return (1-a)*((worst-dist)/(worst-best) if worst>best else 1)+(a*bm[d]/maximum if maximum else 0)
                            return (1-alpha)*(1-dist)+alpha*bm[d]/(bm[d]+sum(idfs.values())) if idfs else 1-dist
                        expected=[d for d,dist in sorted(pool,key=lambda r:(-score(r),r[1],r[0]))[:10]]
                        found=search_budget(c,q[2],terms,budget=budget,exclude_doc_id=exclusions.get(q[0]))
                        assert found==expected,(ef,k,norm,q[0],terms,found,expected)
                        assert len(found)==len(set(found))==10
                        tested+=1
    print(json.dumps({'passed':True,'independent_reference_cases':tested,
        'checks':['BM25 from token counts','two normalizations','empty/no-hit terms','duplicate terms','exclusion','reduced ef/candidate budgets']},ensure_ascii=False))


if __name__=='__main__':main()
