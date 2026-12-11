"""Additional public-data validation; fixed doc_batch, no test-label tuning."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,uuid,fcntl,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import numpy as np
import psycopg
from psycopg import sql
from beir_benchmark import load_dataset,tokenize
from evaluate import text_for_doc,vector_literal
from hybrid_client.embedding import BGEEncoder
from hybrid_client import search,SearchOptions
from hybrid_client.server_exact import install_server_exact,search_server_exact
from original_exact_trial import equivalent
from standard_metrics import quality
from sift_concurrency import settings,write_json,now
import preserved_execution_trial as perf
from preserved_trial import configure

def call(c,q,exclude,options,path):
 kwargs=dict(options=options,exclude_doc_id=exclude)
 hits=search(c,q[2],q[1],**kwargs) if path=='original' else search_server_exact(c,q[2],q[1],access='doc_batch',**kwargs)
 return [h.doc_id for h in hits]

def main():
 out=ROOT/'release-artifacts/0.2.0rc1/scifact';out.mkdir(parents=True,exist_ok=False)
 lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 state={'status':'running','stage':'encoding','started':now(),'protocol':'All SciFact docs and test queries; frozen BGE128 and original balanced scoring. Fixed doc_batch before reading new quality/performance; no tuning on this dataset. Additional public validation, not business blind testing.','runs':[]};write_json(out/'summary.json',state)
 created=False;cfg=settings();db='release_scifact_'+uuid.uuid4().hex[:10]
 try:
  docs,queries,labels,meta=load_dataset('scifact',0,0);state['dataset']=meta
  encoder=BGEEncoder();state['encoder_device']=encoder.device;state['encoder_profile']=encoder.profile
  vectors=np.asarray(encoder.encode_documents([text_for_doc(d) for d in docs]),dtype=np.float32);qvec=np.asarray(encoder.encode_queries([q[1] for q in queries]),dtype=np.float32)
  np.save(out/'document-vectors.npy',vectors);np.save(out/'query-vectors.npy',qvec)
  prepared=[(q[0],sorted(set(tokenize(q[1]))),json.dumps(v.tolist())) for q,v in zip(queries,qvec)];ids=[d['docid'] for d in docs];excluded={d:i+1 for i,d in enumerate(ids)}
  with psycopg.connect(**cfg,dbname='postgres',autocommit=True) as c:c.execute(sql.SQL('CREATE DATABASE {} TEMPLATE template0').format(sql.Identifier(db)));created=True
  with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
   c.execute("CREATE EXTENSION vexdb_lite VERSION '1.11'");c.execute("ALTER EXTENSION vexdb_lite UPDATE TO '1.12'");c.execute('SELECT vexdb_hybrid.init_corpus(768)');c.execute('DROP INDEX vexdb_hybrid.docs_embedding_idx')
   with c.cursor() as cur,cur.copy('COPY vexdb_hybrid.docs(doc_id,content,tokens,embedding) FROM STDIN') as copy:
    for i,(d,v) in enumerate(zip(docs,vectors),1):
     text=text_for_doc(d);copy.write_row((i,text,tokenize(text),vector_literal(v)))
   c.execute('CREATE INDEX docs_embedding_idx ON vexdb_hybrid.docs USING vexdb_graph(embedding floatvector_cosine_ops) WITH(m=16,ef_construction=128)');c.execute('ANALYZE vexdb_hybrid.docs');c.execute('ANALYZE vexdb_hybrid.postings');install_server_exact(c);configure(c)
   scores=[];ref={}
   for q in prepared:
    original=search(c,q[2],q[1],exclude_doc_id=excluded.get(q[0]));new=search_server_exact(c,q[2],q[1],exclude_doc_id=excluded.get(q[0]),access='doc_batch');equivalent(original,new)
    found=[h.doc_id for h in original];ref[q[0]]=found;scores.append(quality([ids[d-1] for d in found],labels[q[0]]))
   state['quality']={'ndcg@10':float(np.mean([r[0] for r in scores])),'recall@10':float(np.mean([r[1] for r in scores])),'verified_queries':len(scores)}
  write_json(out/'rankings.json',ref);state['stage']='timing';write_json(out/'summary.json',state);perf.retrieve=call
  for clients in (1,16):
   for repeat in range(3):
    for path in (('original','server') if repeat%2==0 else ('server','original')):
     run=perf.benchmark(cfg,db,prepared,excluded,SearchOptions(),path,clients,600);raw=run.pop('raw');assert all(r['ids']==ref[r['qid']] for r in raw)
     file=f'{path}-c{clients}-r{repeat}.json';write_json(out/file,raw);state['runs'].append({'clients':clients,'repeat':repeat,'path':path,'raw_file':file,**run});write_json(out/'summary.json',state)
  state.update(status='passed',stage='complete',finished=now())
 except BaseException as e:state.update(status='failed',error=repr(e));raise
 finally:
  if created:
   with psycopg.connect(**cfg,dbname='postgres',autocommit=True) as c:c.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(db)))
   state['cleanup']='own fixture dropped'
  write_json(out/'summary.json',state)
 print(json.dumps({'status':state['status'],'quality':state.get('quality')}))

if __name__=='__main__':main()
