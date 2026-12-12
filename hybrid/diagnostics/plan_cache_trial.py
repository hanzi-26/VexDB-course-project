"""Original server scorer with generic-plan reuse; temporary diagnostic only."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,argparse,json,fcntl,hashlib,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks'),str(ROOT/'diagnostics')]
import numpy as np
import psycopg
from psycopg import sql
from hybrid_client import search,SearchOptions,SearchHit
from server_exact_trial import equivalent
from budget_trial import split_queries
from standard_metrics import quality
from sift_concurrency import settings,write_json,now
import optimize_hybrid as opt
import preserved_execution_trial as perf
PUBLIC_API=False
PUBLIC_POLICY=None
NAME='search_cached_trial'
SIG='(public.floatvector,text[],integer,integer,integer,double precision,text,bigint,text)'


def cached(c,q,ex,options):
 if PUBLIC_API:
  from hybrid_client.plan_cache import search_with_plan_cache
  return search_with_plan_cache(c,q[2],q[1],options=options,exclude_doc_id=ex,policy=PUBLIC_POLICY,context_id='paired-benchmark')
 return [SearchHit(*r) for r in c.execute('SELECT * FROM vexdb_hybrid.'+NAME+'(%s::floatvector,%s::text[],%s,%s,%s,%s,%s,%s,%s)',
  (q[2],q[1],options.top_k,options.vector_candidates,options.bm25_candidates,options.text_weight,None,ex,options.scoring_path),prepare=True).fetchall()]


def call(c,q,ex,options,path):
 hits=search(c,q[2],q[1],exclude_doc_id=ex,options=options) if path=='original' else cached(c,q,ex,options)
 return [h.doc_id for h in hits]


def main():
 global PUBLIC_API,NAME,PUBLIC_POLICY
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--datasets',nargs='+',default=['nfcorpus','arguana']);p.add_argument('--public-api',action='store_true');args=p.parse_args()
 if args.public_api:
  from hybrid_client.plan_cache import PlanCachePolicy
  PUBLIC_API=True;NAME='search_plan_cached';PUBLIC_POLICY=PlanCachePolicy({'paired-benchmark'})
 assert set(args.datasets)<=set(opt.BENCHMARKS)|{'scifact'}
 out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
 lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 cfg=settings();state={'status':'running','started':now(),'quality':{},'runs':[],'public_api':args.public_api,'client_module':__import__('hybrid_client').__file__,
  'protocol':'Clone actual original server function; only internal force_custom_plan -> force_generic_plan. Same candidates/scoring/validation. Previously-used held-out queries; three rotated512-request rounds,1/16 clients; warm8 per connection. Includes SQL+transport, excludes embedding/tokenization. No dataset-specific routing.','stable_release_approved':False}
 def save():write_json(out/'summary.json',state)
 save();(out/'experiment-source.py').write_bytes(Path(__file__).read_bytes());perf.retrieve=call
 try:
  for dataset in args.datasets:
   db='cache_scifact_'+uuid.uuid4().hex[:10] if dataset=='scifact' else 'vexdb_impact_'+dataset.replace('-','_')+'_20261203'
   installed=False;owned=False
   dest=out/dataset;dest.mkdir()
   try:
    if dataset=='scifact':
     from access_cost_trial import build_scifact
     with psycopg.connect(**cfg,dbname='postgres',autocommit=True) as c:c.execute(sql.SQL('CREATE DATABASE {} TEMPLATE template0').format(sql.Identifier(db)));owned=True
     _,_,ids,qs,labels,_=build_scifact(cfg,db)
    else:
     ids,qs,labels,_=opt.inputs(dataset);_,qs=split_queries(qs)
    excluded={d:i+1 for i,d in enumerate(ids)}
    with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
     ddl=c.execute("SELECT pg_get_functiondef('vexdb_hybrid.search"+SIG+"'::regprocedure)").fetchone()[0]
     assert ddl.count('force_custom_plan')==1
     clone=ddl.replace('CREATE OR REPLACE FUNCTION vexdb_hybrid.search(','CREATE FUNCTION vexdb_hybrid.'+NAME+'(',1).replace('force_custom_plan','force_generic_plan',1)
     assert clone!=ddl and NAME in clone

     if args.public_api:
      from hybrid_client.plan_cache import install_plan_cache
      install_plan_cache(c)
     else:c.execute(clone,prepare=False)
     installed=True;(dest/'cloned-function.sql').write_text(clone)
     state.setdefault('original_function_sha256',{})[dataset]=hashlib.sha256(ddl.encode()).hexdigest()
     perf.configure(c);ref={};scores=[]
     for q in qs:
      a=search(c,q[2],q[1],exclude_doc_id=excluded.get(q[0]));equivalent(a,cached(c,q,excluded.get(q[0]),SearchOptions()))
      ref[q[0]]=[h.doc_id for h in a];scores.append(quality([ids[h.doc_id-1] for h in a],labels[q[0]]))
     state['quality'][dataset]={'verified_queries':len(qs),'ndcg@10':float(np.mean([x[0] for x in scores])),'recall@10':float(np.mean([x[1] for x in scores]))};save()
    for clients in (1,16):
     for repeat in range(3):
      for path in (('original','cached') if repeat%2==0 else ('cached','original')):
       r=perf.benchmark(cfg,db,qs,excluded,SearchOptions(),path,clients,512);raw=r.pop('raw');assert all(x['ids']==ref[x['qid']] for x in raw)
       file=f'{dataset}/{path}-c{clients}-r{repeat}.json';write_json(out/file,raw)
       state['runs'].append(dict(dataset=dataset,clients=clients,repeat=repeat,path=path,raw_file=file,**r));save();print(dataset,clients,repeat,path,round(r['qps'],1),flush=True)
   finally:
    if installed:
     with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:c.execute('DROP FUNCTION vexdb_hybrid.'+NAME+SIG)
    if owned:
     with psycopg.connect(**cfg,dbname='postgres',autocommit=True) as c:c.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(db)))
  state.update(status='complete',finished=now())
 except BaseException as e:state.update(status='failed',error=repr(e));raise
 finally:save()


if __name__=='__main__':main()
