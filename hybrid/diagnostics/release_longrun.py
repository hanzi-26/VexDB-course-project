"""30-minute open-arrival PG18 release exercise on an isolated real corpus clone."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,uuid,fcntl,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import psycopg
import numpy as np
from beir_benchmark import load_dataset,tokenize
from evaluate import text_for_doc,vector_literal
from psycopg import sql
import optimize_hybrid as opt
from budget_trial import split_queries
from sift_concurrency import settings,write_json,now
from hybrid_client import search
from hybrid_client.server_exact import install_server_exact,search_server_exact
from original_exact_trial import equivalent
import readiness_load_v2 as load

def main():
 out=ROOT/'release-artifacts/0.2.0rc1/longrun';out.mkdir(parents=True,exist_ok=False)
 lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 cfg=settings();db='release_long_'+uuid.uuid4().hex[:12];created=False
 state={'status':'running','stage':'cloning','database':db,'started':now(),'scope':'ArguAna existing public corpus; 16 workers/64 in-flight; 1 bounded token writer; 3x300 seconds for each backend; 200 arrivals/s average; not a business-SLO certification','runs':[]}
 write_json(out/'summary.json',state)
 try:
  with psycopg.connect(**cfg,dbname='postgres',autocommit=True) as c:c.execute(sql.SQL('CREATE DATABASE {} TEMPLATE template0').format(sql.Identifier(db)));created=True
  ids,qs,labels,meta=opt.inputs('arguana');_,qs=split_queries(qs);excluded={d:i+1 for i,d in enumerate(ids)}
  state['dataset']=meta
  with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
   c.execute("CREATE EXTENSION vexdb_lite VERSION '1.11'");c.execute("ALTER EXTENSION vexdb_lite UPDATE TO '1.12'")
   docs,_,_,_=load_dataset('arguana',20000,300)
   vectors=np.load(ROOT/'diagnostics/results/diagnostic-v1/arguana/vectors/bge128.npy',mmap_mode='r')
   assert len(docs)==len(vectors) and [d['docid'] for d in docs]==ids
   c.execute('SELECT vexdb_hybrid.init_corpus(768)');c.execute('DROP INDEX vexdb_hybrid.docs_embedding_idx')
   with c.cursor() as cur,cur.copy('COPY vexdb_hybrid.docs(doc_id,content,tokens,embedding) FROM STDIN') as copy:
    for i,(doc,vector) in enumerate(zip(docs,vectors),1):
     text=text_for_doc(doc);copy.write_row((i,text,tokenize(text),vector_literal(vector)))
   c.execute('CREATE INDEX docs_embedding_idx ON vexdb_hybrid.docs USING vexdb_graph(embedding floatvector_cosine_ops) WITH(m=16,ef_construction=128)')
   c.execute('ANALYZE vexdb_hybrid.docs');c.execute('ANALYZE vexdb_hybrid.postings')
   install_server_exact(c);opt.configure(c)
   for q in qs:equivalent(search(c,q[2],q[1],exclude_doc_id=excluded.get(q[0])),search_server_exact(c,q[2],q[1],exclude_doc_id=excluded.get(q[0]),access='doc_batch'))
  def execute(c,mode,q,docids):
   kwargs=dict(exclude_doc_id=excluded.get(q[0]))
   hits=search(c,q[2],q[1],**kwargs) if mode=='original' else search_server_exact(c,q[2],q[1],access='doc_batch',**kwargs)
   assert len({h.doc_id for h in hits})==len(hits)==10
   return [h.doc_id for h in hits]
  def writer(config,database,unused,stop,errors,stats):
   seed=[]
   try:
    with psycopg.connect(**config,dbname=database,autocommit=True) as c:
     c.execute('SET statement_timeout=10000');seed=c.execute('SELECT doc_id,tokens FROM vexdb_hybrid.docs ORDER BY doc_id LIMIT 32').fetchall();i=0
     try:
      while not stop.is_set():
       doc,tokens=seed[i%len(seed)];changed=list(tokens)+(['release_marker'] if i%2==0 else ['release_marker','release_marker'])
       c.execute('UPDATE vexdb_hybrid.docs SET tokens=%s WHERE doc_id=%s',(changed,doc));i+=1;stats['committed_cycles']+=1;stop.wait(.02)
     finally:
      for doc,tokens in seed:c.execute('UPDATE vexdb_hybrid.docs SET tokens=%s WHERE doc_id=%s',(tokens,doc))
   except Exception as e:errors.append({'type':type(e).__name__,'error':str(e)})
  for repeat in range(3):
   for mode in (('original','server') if repeat%2==0 else ('server','original')):
    state['stage']=f'load:{repeat}:{mode}';write_json(out/'summary.json',state);print(state['stage'],flush=True)
    target=out/f'{repeat}-{mode}';pattern='poisson' if repeat<2 else 'burst'
    result=load.run(cfg,db,ids,qs,mode,200,300,pattern,target,with_writer=True,execute_fn=execute,writer_fn=writer)
    state['runs'].append({'repeat':repeat,'mode':mode,**result});write_json(out/'summary.json',state)
    assert result['measurement_valid'] and not result['counts']['sql_errors'] and not result['counts']['rejected'] and not result['counts']['unsent'],result['counts']
  state['stage']='post-load-invariants';write_json(out/'summary.json',state)
  with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
   opt.configure(c)
   for q in qs:equivalent(search(c,q[2],q[1],exclude_doc_id=excluded.get(q[0])),search_server_exact(c,q[2],q[1],exclude_doc_id=excluded.get(q[0]),access='doc_batch'))
   assert c.execute('SELECT count(*),sum(doc_len) FROM vexdb_hybrid.docs').fetchone()==c.execute('SELECT n,total_len FROM vexdb_hybrid.bm25_corpus_stats').fetchone()
   assert c.execute('SELECT count(*) FROM vexdb_hybrid.bm25_term_stats s FULL JOIN (SELECT term,count(*) AS df FROM vexdb_hybrid.postings GROUP BY term) p USING(term) WHERE s.df IS DISTINCT FROM p.df').fetchone()[0]==0
  state.update(status='passed',stage='complete',finished=now())
 except BaseException as e:state.update(status='failed',error=repr(e));raise
 finally:
  if created:
   with psycopg.connect(**cfg,dbname='postgres',autocommit=True) as c:c.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(db)))
   state['cleanup']='own clone dropped'
  write_json(out/'summary.json',state)
 print(json.dumps({'status':state['status'],'runs':len(state['runs'])}),flush=True)

if __name__=='__main__':main()
