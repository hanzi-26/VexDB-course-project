"""Controlled SciFact index-layout ablation, on an owned disposable database.

Same corpus, vectors, graph and queries throughout. ABBAAB layout order gives
three measurements each. This is diagnosis on already-observed public data.
"""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,fcntl,json,sys,uuid,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import numpy as np
import psycopg
from psycopg import sql
import access_cost_trial as trial
from hybrid_client import search,SearchOptions
from hybrid_client.server_exact import install_server_exact,search_server_exact
from hybrid_client.original_exact import STATEMENTS
from server_exact_trial import equivalent
from standard_metrics import quality
from sift_concurrency import settings,write_json,now
import preserved_execution_trial as perf
import optimize_hybrid as opt


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--policy-dir',required=True,type=Path);args=p.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    frozen=json.loads((args.policy_dir/'frozen-policy.json').read_text());ddl=(args.policy_dir/'router.sql').read_text()
    assert ddl==trial.router_sql(frozen['policy'])
    state={'status':'running','started':now(),'policy':frozen['policy'],'router_sha256':hashlib.sha256(ddl.encode()).hexdigest(),
        'protocol':'Same SciFact corpus/vectors/graph; owned database only. Index order plain,covering,covering,plain,plain,covering. All postings vacuumed/analyzed before each phase. 1/16 clients, 512 requests/method/phase, methods rotate. Existing observations, no blind-test claim.',
        'runs':[],'layouts':{},'quality':{},'stable_release_approved':False}
    write_json(out/'summary.json',state);(out/'experiment-source.py').write_bytes(Path(__file__).read_bytes());(out/'router.sql').write_text(ddl)
    cfg=settings();db='layout_scifact_'+uuid.uuid4().hex[:10];created=False
    try:
        with psycopg.connect(**cfg,dbname='postgres',autocommit=True) as c:
            c.execute(sql.SQL('CREATE DATABASE {} TEMPLATE template0').format(sql.Identifier(db)));created=True
        _,_,ids,qs,labels,meta=trial.build_scifact(cfg,db);excluded={d:i+1 for i,d in enumerate(ids)};ref={};score=[]
        with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
            install_server_exact(c);c.execute(ddl,prepare=False);opt.configure(c)
            for q in qs:
                base=search(c,q[2],q[1],exclude_doc_id=excluded.get(q[0]));ref[q[0]]=[h.doc_id for h in base]
                score.append(quality([ids[h.doc_id-1] for h in base],labels[q[0]]))
        state['quality']={'scifact':{'verified_queries':len(qs),'ndcg@10':float(np.mean([v[0] for v in score])),
            'recall@10':float(np.mean([v[1] for v in score])),'routes':{}}};state['metadata']=meta
        write_json(out/'rankings.json',ref);perf.retrieve=trial.call
        for phase,layout in enumerate(('plain','covering','covering','plain','plain','covering')):
            with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
                # Only this owned fixture's secondary index is replaced.
                c.execute('DROP INDEX vexdb_hybrid.postings_doc_id_idx')
                tail='(doc_id)' if layout=='plain' else '(doc_id,term) INCLUDE(tf)'
                c.execute('CREATE INDEX postings_doc_id_idx ON vexdb_hybrid.postings '+tail)
                c.execute('VACUUM (ANALYZE) vexdb_hybrid.postings')
                state['layouts'].setdefault(layout,{})
                state['layouts'][layout].update({'index_definitions':c.execute("SELECT indexname,indexdef FROM pg_indexes WHERE schemaname='vexdb_hybrid' AND tablename='postings' ORDER BY indexname").fetchall(),
                    'heap_bytes':c.execute("SELECT pg_relation_size('vexdb_hybrid.postings')").fetchone()[0],
                    'secondary_index_bytes':c.execute("SELECT pg_relation_size('vexdb_hybrid.postings_doc_id_idx')").fetchone()[0],
                    'visibility':c.execute("SELECT relpages,relallvisible FROM pg_class WHERE oid='vexdb_hybrid.postings'::regclass").fetchone()})
                opt.configure(c)
                if phase in (0,1):
                    for q in qs:
                        ex=excluded.get(q[0]);base=search(c,q[2],q[1],exclude_doc_id=ex)
                        assert [h.doc_id for h in base]==ref[q[0]]
                        equivalent(base,search_server_exact(c,q[2],q[1],exclude_doc_id=ex,access='doc_batch'))
                        equivalent(base,trial.route(c,q,ex,SearchOptions()))
                    q=qs[10]
                    params=dict(vector=q[2],terms=q[1],fetch=101,ann=100,depth=50,weight=.3,
                        exclude=excluded.get(q[0]),category=None,top_k=10,path='diagnostic')
                    for plan in ('point','doc_batch'):
                        actual=c.execute('EXPLAIN (ANALYZE,BUFFERS,FORMAT JSON) '+STATEMENTS[plan],params,prepare=False).fetchone()[0]
                        write_json(out/f'explain-{layout}-{plan}.json',actual)
                    state['layouts'][layout]['verified_queries']=len(qs)
            for clients in (1,16):
                paths=['original','doc_batch','adaptive'];offset=(phase+int(clients==16))%3;paths=paths[offset:]+paths[:offset]
                for path in paths:
                    run=perf.benchmark(cfg,db,qs,excluded,SearchOptions(),path,clients,512);raw=run.pop('raw')
                    assert all(v['ids']==ref[v['qid']] for v in raw)
                    file=f'{layout}-{path}-c{clients}-phase{phase}.json';write_json(out/file,raw)
                    state['runs'].append(dict(layout=layout,phase=phase,dataset='scifact',clients=clients,path=path,raw_file=file,**run))
                    write_json(out/'summary.json',state);print(layout,phase,clients,path,round(run['qps'],1),flush=True)
        state.update(status='complete',finished=now())
    except BaseException as exc:
        state.update(status='failed',error=repr(exc));raise
    finally:
        if created:
            with psycopg.connect(**cfg,dbname='postgres',autocommit=True) as c:c.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(db)))
            state['cleanup']='owned fixture including all indexes/functions dropped'
        write_json(out/'summary.json',state)


if __name__=='__main__':main()
