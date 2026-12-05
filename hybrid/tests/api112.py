"""Meaningful API regressions on a dedicated validation DB, never existing corpora."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import psycopg
from sift_concurrency import settings
from hybrid_client import search,SearchOptions
from hybrid_client.fusion import fuse


def validate(config,db):
    with psycopg.connect(**config,dbname=db,autocommit=True) as c:
        c.execute('TRUNCATE vexdb_hybrid.docs CASCADE')
        rows=[(i,'document '+str(i),['database']*(i%4+1)+['search','term'+str(i%7)],
               json.dumps([1.,(i%19)/20.,(i%11)/13.]),'a' if i%3 else 'b') for i in range(1,241)]
        with c.transaction():
            with c.cursor() as cur:cur.executemany('INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding,category) VALUES(%s,%s,%s,%s::floatvector,%s)',rows)
        c.execute('SET enable_seqscan=off');c.execute('SET vexdb.ef_search=400')
        options=SearchOptions(top_k=100,bm25_candidates=100)
        point=search(c,[1,0,0],['database'],options=SearchOptions.profile('conservative',top_k=100,scoring_path='point'))
        forward=search(c,[1,0,0],['database'],options=SearchOptions.profile('conservative',top_k=100,scoring_path='forward'))
        assert [(r.doc_id,r.hybrid_score) for r in point]==[(r.doc_id,r.hybrid_score) for r in forward]
        dense=c.execute("SELECT doc_id,1.-(embedding <=> '[1,0,0]'::floatvector) FROM vexdb_hybrid.docs ORDER BY embedding <=> '[1,0,0]'::floatvector LIMIT 101").fetchall()
        dense=sorted(dense,key=lambda r:(-r[1],r[0]))[:100]
        sys.path.insert(0,str(ROOT/'diagnostics'))
        from compare_hybrid_throughput import SQL
        bm=dict(c.execute(SQL['point'],(['database'],[d for d,s in dense])).fetchall())
        expected=fuse([d for d,s in dense],[],dict(dense),bm,method='window_cc',top_k=100)
        # Equal-score ties intentionally use vector distance then internal doc ID.
        assert set(expected)=={r.doc_id for r in point}
        assert [r.doc_id for r in point]==[r.doc_id for r in search(c,[1,0,0],['database'],options=options)]
        for depth in (0,20,50,100):
            hits=search(c,[1,0,0],['database'],options=SearchOptions(top_k=100,bm25_candidates=depth))
            assert len(hits)==100 and sum(r.bm25_evaluated for r in hits)==depth
        for cat in ('a','b','absent'):
            hits=search(c,[1,0,0],['database'],category=cat,options=options)
            expected_ids=[d for d, in c.execute("SELECT doc_id FROM vexdb_hybrid.docs WHERE category=%s ORDER BY (embedding <=> '[1,0,0]'::floatvector)+0.,doc_id LIMIT 100",(cat,))]
            assert {r.doc_id for r in hits}==set(expected_ids)
            assert all(r.retrieval_path=='filtered_exact_point' for r in hits)
        for terms in ([],['no_such_term']):
            hits=search(c,[1,0,0],terms,options=options)
            assert [r.doc_id for r in hits]==[d for d,s in dense]
            assert not any(r.bm25_evaluated for r in hits)
        assert 1 not in [r.doc_id for r in search(c,[1,0,0],['database'],exclude_doc_id=1,options=options)]
        for args in ((None,10,100,50,.3),('[0,0,0]',10,100,50,.3),('[1,0,0]',0,100,50,.3),
                     ('[1,0,0]',10,5,5,.3),('[1,0,0]',10,100,101,.3),('[1,0,0]',10,100,50,float('nan'))):
            vec,k,n,b,w=args
            try:c.execute('SELECT * FROM vexdb_hybrid.search(%s::floatvector,ARRAY[\'database\'],%s,%s,%s,%s)',(vec,k,n,b,w)).fetchall()
            except psycopg.errors.InvalidParameterValue:pass
            else:raise AssertionError('Invalid parameters accepted')
        # RLS must be tested as a nonowner, non-superuser.
        c.execute('DROP ROLE IF EXISTS api112_reader')
        c.execute('CREATE ROLE api112_reader NOLOGIN')
        c.execute('GRANT USAGE ON SCHEMA vexdb_hybrid,public TO api112_reader')
        c.execute('GRANT SELECT ON ALL TABLES IN SCHEMA vexdb_hybrid TO api112_reader')
        c.execute("CREATE POLICY api112_category_a ON vexdb_hybrid.docs FOR SELECT TO api112_reader USING(category='a')")
        c.execute('ALTER TABLE vexdb_hybrid.docs ENABLE ROW LEVEL SECURITY')
        c.execute('SET ROLE api112_reader')
        hits=search(c,[1,0,0],['database'],options=options)
        assert all(r.doc_id%3 for r in hits)
        assert not search(c,[1,0,0],['database'],category='b')
        c.execute('RESET ROLE');c.execute('DROP POLICY api112_category_a ON vexdb_hybrid.docs')
        c.execute('ALTER TABLE vexdb_hybrid.docs DISABLE ROW LEVEL SECURITY')
        c.execute('DROP OWNED BY api112_reader');c.execute('DROP ROLE api112_reader')
        c.execute('TRUNCATE vexdb_hybrid.docs CASCADE')
        assert search(c,[1,0,0],['database'])==[]
    return {'point_forward_equal':True,'budgets':[0,20,50,100],'category_exact':True,
        'no_lexical_fallback':True,'exclude':True,'invalid_parameters':True,'rls_nonowner':True,'empty_corpus':True}


if __name__=='__main__':
    print(json.dumps(validate(settings(),'vexdb_api112_validation')))
