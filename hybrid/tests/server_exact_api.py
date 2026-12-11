"""Rollback-only fixture checks for original-hybrid physical-plan parity."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks'),str(ROOT/'diagnostics')]
import psycopg
from sift_concurrency import settings,write_json
from hybrid_client import search,SearchOptions
from hybrid_client.server_exact import search_server_exact as search_original_exact,install_server_exact,uninstall_server_exact
from original_exact_trial import equivalent,PLANS


def main():
    checks=0
    with psycopg.connect(**settings(),dbname='vexdb_impact_validation_20261203_v2',autocommit=True) as c:
        c.execute('BEGIN')
        install_server_exact(c)
        try:
            with c.transaction():install_server_exact(c)
        except psycopg.errors.DuplicateFunction:checks+=1
        else:raise AssertionError('installation overwrote existing functions')
        try:
            c.execute('SET LOCAL jit=off');c.execute('SET LOCAL enable_seqscan=off');c.execute('SET LOCAL vexdb.ef_search=100')
            for i in range(2001,2041):
                c.execute("INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding,category) VALUES(%s,'parity',%s,%s::floatvector,%s)",
                    (i,['common']+['rare']*(i%4),json.dumps([1.,(i%9)*.1,.1]),'even' if i%2==0 else 'odd'))
            def cases():
                nonlocal checks
                for terms in ([],['missing'],['common','common','rare'],['common']+[f'absent{i}' for i in range(30)]):
                    for weight,depth in ((0.,0),(.3,8),(1.,50)):
                        for category in (None,'even','nonexistent'):
                            options=SearchOptions(vector_candidates=30,bm25_candidates=min(depth,30),text_weight=weight)
                            ref=search(c,'[1,.1,.1]',terms,options=options,category=category,exclude_doc_id=2001)
                            for plan in PLANS:
                                result=search_original_exact(c,'[1,.1,.1]',terms,options=options,category=category,exclude_doc_id=2001,access=plan)
                                equivalent(ref,result)
                            checks+=1
            cases()
            c.execute('CREATE ROLE original_exact_reader NOLOGIN')
            c.execute('GRANT USAGE ON SCHEMA public,vexdb_hybrid TO original_exact_reader')
            c.execute('GRANT SELECT ON ALL TABLES IN SCHEMA vexdb_hybrid TO original_exact_reader')
            c.execute('ALTER TABLE vexdb_hybrid.docs ENABLE ROW LEVEL SECURITY')
            c.execute('CREATE POLICY exact_even_only ON vexdb_hybrid.docs USING(doc_id%2=0)')
            c.execute('SET LOCAL ROLE original_exact_reader');cases()
            for plan in PLANS:
                assert all(h.doc_id%2==0 for h in search_original_exact(c,'[1,.1,.1]',['common'],access=plan))
            c.execute('RESET ROLE')
            for bad in ('[0,0,0]','[NaN,0,0]'):
                try:
                    with c.transaction():search_original_exact(c,bad,['common'])
                except (ValueError,psycopg.Error):checks+=1
                else:raise AssertionError('invalid vector accepted')
            uninstall_server_exact(c)
            assert c.execute("SELECT count(*) FROM pg_proc WHERE pronamespace='vexdb_hybrid'::regnamespace AND proname LIKE 'search_exact_%'").fetchone()[0]==0
            assert search(c,'[1,.1,.1]',['common'])
            checks+=1
        finally:c.execute('ROLLBACK')
    result={'status':'passed','cases':checks,'plans':list(PLANS),'checks':['full scores and ranks','zero/full text weights','zero/partial scoring budgets','empty/OOV/duplicate/long queries','category exact search including no hits','self exclusion','nonowner RLS','invalid vector','all fixture mutations rolled back','duplicate install fails atomically','uninstall preserves original search']}
    write_json(ROOT/'diagnostics/results/server-exact-validation-20261210.json',result);print(json.dumps(result))


if __name__=='__main__':main()
