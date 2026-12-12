"""Bounded concurrent-write ablation; owned SciFact DB, original ranking intact."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,uuid,fcntl,argparse
from pathlib import Path
from time import perf_counter
from threading import Thread
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import numpy as np
import psycopg
from psycopg import sql
import access_cost_trial as trial
import readiness_load_v2 as load
from hybrid_client import search
from hybrid_client.server_exact import install_server_exact,search_server_exact
from server_exact_trial import equivalent
from sift_concurrency import settings,write_json,now
from standard_metrics import quality


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--seconds',type=int,default=60);p.add_argument('--backend',choices=('doc_batch','plan_cache'),default='doc_batch');args=p.parse_args()
 assert args.seconds>=30
 out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
 lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 cfg=settings();db='write_scifact_'+uuid.uuid4().hex[:10];created=False
 state={'status':'running','started':now(),'runs':[],'protocol':'SciFact already observed; same graph/corpus, ABBA index layouts, original/doc_batch method order alternates. 100 Poisson arrivals/s,16 readers,64 in-flight, one throttled token writer across256 documents, one RR paired verifier at up to5/s. Per-phase postings VACUUM only before writes. No docs VACUUM. Not a production SLO or maximum-QPS test.','seconds_per_method':args.seconds,'backend':args.backend,'stable_release_approved':False}
 def save():write_json(out/'summary.json',state)
 save();(out/'experiment-source.py').write_bytes(Path(__file__).read_bytes())
 try:
  with psycopg.connect(**cfg,dbname='postgres',autocommit=True) as c:c.execute(sql.SQL('CREATE DATABASE {} TEMPLATE template0').format(sql.Identifier(db)));created=True
  _,_,ids,qs,labels,_=trial.build_scifact(cfg,db);excluded={d:i+1 for i,d in enumerate(ids)}
  with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
   if args.backend=='doc_batch':install_server_exact(c)
   else:
    import plan_cache_trial as cache
    ddl=c.execute("SELECT pg_get_functiondef('vexdb_hybrid.search"+cache.SIG+"'::regprocedure)").fetchone()[0];assert ddl.count('force_custom_plan')==1
    ddl=ddl.replace('CREATE OR REPLACE FUNCTION vexdb_hybrid.search(','CREATE FUNCTION vexdb_hybrid.'+cache.NAME+'(',1).replace('force_custom_plan','force_generic_plan',1);c.execute(ddl,prepare=False)
  def new_hits(c,q):
   if args.backend=='plan_cache':return cache.cached(c,q,excluded.get(q[0]),trial.SearchOptions())
   return search_server_exact(c,q[2],q[1],exclude_doc_id=excluded.get(q[0]),access='doc_batch')
  def check_all():
   scores=[]
   with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
    trial.opt.configure(c)
    for q in qs:
     a=search(c,q[2],q[1],exclude_doc_id=excluded.get(q[0]));equivalent(a,new_hits(c,q))
     scores.append(quality([ids[h.doc_id-1] for h in a],labels[q[0]]))
   return {'queries':len(qs),'ndcg@10':float(np.mean([x[0] for x in scores])),'recall@10':float(np.mean([x[1] for x in scores]))}
  state['pre_quality']=check_all();save()
  def execute(c,mode,q,unused):
   hits=search(c,q[2],q[1],exclude_doc_id=excluded.get(q[0])) if mode=='original' else new_hits(c,q)
   return [h.doc_id for h in hits]
  def writer(config,database,unused,stop,errors,stats):
   def verify():
    try:
     with psycopg.connect(**config,dbname=database,autocommit=True) as c:
      trial.opt.configure(c);i=0
      while not stop.is_set():
       q=qs[i%len(qs)]
       with c.transaction():
        c.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
        equivalent(search(c,q[2],q[1],exclude_doc_id=excluded.get(q[0])),new_hits(c,q))
       stats['paired_verifications']+=1;i+=1;stop.wait(.2)
    except Exception as exc:errors.append({'verifier':type(exc).__name__,'error':str(exc)})
   samples=[];stats['paired_verifications']=0;v=Thread(target=verify);v.start()
   try:
    with psycopg.connect(**config,dbname=database,autocommit=True) as c:
     c.execute('SET statement_timeout=10000');seed=c.execute('SELECT doc_id,tokens FROM vexdb_hybrid.docs ORDER BY doc_id LIMIT 256').fetchall();i=0
     try:
      while not stop.is_set():
       doc,tokens=seed[i%len(seed)];t=perf_counter()
       c.execute('UPDATE vexdb_hybrid.docs SET tokens=%s WHERE doc_id=%s',(list(tokens)+['write_trial_marker']*(1+i%2),doc))
       samples.append((perf_counter()-t)*1000);stats['committed_cycles']+=1;i+=1;stop.wait(.02)
     finally:
      for doc,tokens in seed:c.execute('UPDATE vexdb_hybrid.docs SET tokens=%s WHERE doc_id=%s',(tokens,doc))
     stats['update_latency_ms']={str(p):float(np.percentile(samples,p)) for p in (50,95,99)} if samples else {}
   except Exception as exc:errors.append({'writer':type(exc).__name__,'error':str(exc)})
   finally:v.join(timeout=15)
  layouts=('plain','plain') if args.backend=='plan_cache' else ('plain','covering','covering','plain')
  if args.backend=='plan_cache':state['protocol']=f'SciFact ordinary index;2 phases original/cached then cached/original;100 Poisson arrivals/s,16 readers/64 in-flight,256-document bounded token writer and RR paired verifier. Same data/graph;4x{args.seconds} seconds. Not maximum QPS or production SLO.'
  for phase,layout in enumerate(layouts):
   with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
    c.execute('DROP INDEX vexdb_hybrid.postings_doc_id_idx');c.execute('CREATE INDEX postings_doc_id_idx ON vexdb_hybrid.postings '+('(doc_id)' if layout=='plain' else '(doc_id,term) INCLUDE(tf)'))
    c.execute('VACUUM (ANALYZE) vexdb_hybrid.postings')
   new_method='cached' if args.backend=='plan_cache' else 'doc_batch'
   for method in (('original',new_method) if phase%2==0 else (new_method,'original')):
    dest=out/f'{phase}-{layout}-{method}';r=load.run(cfg,db,ids,qs,method,100,args.seconds,'poisson',dest,with_writer=True,execute_fn=execute,writer_fn=writer)
    assert r['measurement_valid'] and all(r['counts'][k]==0 for k in ('sql_errors','rejected','unsent'))
    with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
     assert c.execute('SELECT count(*),sum(doc_len) FROM vexdb_hybrid.docs').fetchone()==c.execute('SELECT n,total_len FROM vexdb_hybrid.bm25_corpus_stats').fetchone()
     assert c.execute('SELECT count(*) FROM vexdb_hybrid.bm25_term_stats s FULL JOIN (SELECT term,count(*) AS df FROM vexdb_hybrid.postings GROUP BY term) p USING(term) WHERE s.df IS DISTINCT FROM p.df').fetchone()[0]==0
     size=c.execute("SELECT pg_total_relation_size('vexdb_hybrid.postings')").fetchone()[0]
    state['runs'].append(dict(phase=phase,layout=layout,method=method,postings_bytes_after=size,**r));save();print(phase,layout,method,r['counts'],r['writer_stats'],flush=True)
  state['post_quality']=check_all();assert state['pre_quality']==state['post_quality'];state.update(status='complete',finished=now())
 except BaseException as exc:state.update(status='failed',error=repr(exc));raise
 finally:
  if created:
   with psycopg.connect(**cfg,dbname='postgres',autocommit=True) as c:c.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(db)))
   state['cleanup']='owned fixture dropped'
  save()


if __name__=='__main__':main()
