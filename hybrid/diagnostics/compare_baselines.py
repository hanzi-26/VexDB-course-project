"""Same-round native VexDB comparison: vector, full BM25, bounded hybrid."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json,fcntl,subprocess,traceback
from datetime import datetime
from zoneinfo import ZoneInfo
from time import perf_counter
from types import SimpleNamespace
from statistics import mean
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmarks'))
import numpy as np,psycopg
from beir_benchmark import BENCHMARKS,load_dataset,tokenize
from evaluate import connection_args
from standard_metrics import quality
from hybrid_client.fusion import fuse
OUT=ROOT/'diagnostics/results/baseline-threeway-v1';OUT.mkdir(parents=True,exist_ok=True)
SQL={k:(ROOT/'tests'/f).read_text() for k,f in [('point','window_score.sql'),('forward','window_score_forward.sql')]}
MODES=('vector','bm25','hybrid')
PROTOCOL={'embedding':'BGE128768D same frozen cached query vectors','corpus':'Same existing vexdb_bge_score_* databases; fixed local BEIR subsets','methods':{'vector':'ANN global Top100','bm25':'Global BM25 Top100, current VexDB B-tree postings implementation','hybrid':'ANN100 then exact global-stat BM25 rescoring inside same100, normalized CC text0.3; point lookup if unique terms<24 else forward arrays. No independent lexical expansion.'},'top_k':[10,50,100],'timing':'End-to-end retrieval includes SQL, localhost transport, client normalization/fusion, excludes query embedding and metric computation. All modes fetch100 for metric comparability.','warmup':20,'repeats':3,'order':'rotate by query and repeat','concurrency':1,'settings':{'jit':'off','plan_cache_mode':'force_custom_plan','ef_search':100,'statement_timeout_ms':60000},'metrics':'linear nDCG@10; Recall@10/50/100; official trec_eval first-repeat audit'}

def event(**row):
 row={'time':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),**row}
 with (OUT/'status.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 print(row,flush=True)

def summarize():
 lines=['# 同轮纯向量、纯BM25与混合检索对照','','相同语料、BGE128768维、查询及数据库快照。全部取100条并评估10/50/100；预热20，单连接3轮、调用顺序轮换；P95含SQL与客户端往返，不含embedding推理。','',
 '纯BM25使用当前VexDB的B-tree postings实现，不代表专用全文索引的最佳性能。混合为向量100候选内补算BM25，不是两路全库召回。','',
 '| 数据集 | 方法 | nDCG@10 | Recall@10 | Recall@50 | Recall@100 | P95 ms |','|---|---|---:|---:|---:|---:|---:|']
 for name in BENCHMARKS:
  p=OUT/name/'summary.json'
  if not p.exists():lines.append(f'| {name} | 待完成 | | | | | |');continue
  s=json.loads(p.read_text())
  for method,m in s['methods'].items():lines.append(f"| {name} | {method} | {m['ndcg@10']:.4f} | {m['recall@10']:.2%} | {m['recall@50']:.2%} | {m['recall@100']:.2%} | {m['p95_ms']:.2f} |")
 tmp=OUT/'summary.md.tmp';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(OUT/'summary.md')

def audit(rows,labels,target):
 target.mkdir(exist_ok=True);first=[r for r in rows if r['repeat']==0]
 qrels=target/'qrels';qrels.write_text(''.join(f"{r['qid']} 0 {d} {rel}\n" for r in first for d,rel in labels[r['qid']].items()))
 for mode in MODES:
  run=target/(mode+'.run');run.write_text(''.join(f"{r['qid']} Q0 {d} {i} {1000-i} bench\n" for r in first for i,d in enumerate(r['methods'][mode]['ranked'],1)))
  raw=subprocess.check_output([str(ROOT/'baselines/tools/trec_eval'),'-q','-c','-m','ndcg_cut.10','-m','recall.10,50,100',str(qrels),str(run)],text=True)
  (target/(mode+'.txt')).write_text(raw)
  expected={r['qid']:r['methods'][mode] for r in first}
  for line in raw.splitlines():
   metric,qid,value=line.split()
   if qid=='all':continue
   key='ndcg@10' if metric=='ndcg_cut_10' else 'recall@'+metric.split('_')[-1]
   assert abs(float(value)-expected[qid][key])<.000051,(mode,qid,key)
 return True

def measure(name,settings):
 target=OUT/name;target.mkdir(exist_ok=True)
 docs,queries,labels,meta=load_dataset(name,20000,300)
 base=ROOT/'diagnostics/results'/('diagnostic-v1' if name in ('nfcorpus','arguana') else 'diagnostic-bge128-v1')/name/'vectors'
 qv=np.load(base/'bge-queries128.npy',mmap_mode='r')
 prepared=[(qid,sorted(set(tokenize(text))),json.dumps(vec.tolist())) for (qid,text),vec in zip(queries,qv,strict=True)]
 scores={m:[] for m in MODES};output=[]
 db='vexdb_bge_score_'+name.replace('-','_')
 with psycopg.connect(**settings,dbname=db,autocommit=True) as c:
  c.execute('VACUUM ANALYZE');c.execute('SET jit=off');c.execute('SET plan_cache_mode=force_custom_plan');c.execute('SET vexdb.ef_search=100');c.execute('SET statement_timeout=60000')
  c.execute('BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
  def call(mode,qid,terms,vector):
   if mode=='bm25':
    found=c.execute('SELECT doc_id FROM vexdb_hybrid.bm25_search(%s,101)',(terms,),prepare=False).fetchall()
    return [docs[d-1]['docid'] for d, in found if docs[d-1]['docid']!=qid][:100]
   found=c.execute('SELECT doc_id,1.-(embedding <=> %s::floatvector) FROM vexdb_hybrid.docs ORDER BY embedding <=> %s::floatvector LIMIT 101',(vector,vector),prepare=False).fetchall()
   found=[(d,s) for d,s in found if docs[d-1]['docid']!=qid][:100];dense=[docs[d-1]['docid'] for d,s in found]
   if mode=='vector':return dense
   sql=SQL['forward' if len(terms)>=24 else 'point']
   bm={d:float(s) for d,s in c.execute(sql,(terms,[d for d,s in found]),prepare=False).fetchall()}
   return fuse(dense,[],{docs[d-1]['docid']:s for d,s in found},{docs[d-1]['docid']:bm.get(d,0.) for d,s in found},method='window_cc',top_k=100)
  for rep in (-1,0,1,2):
   for i,(qid,terms,vector) in enumerate(prepared[:20] if rep<0 else prepared):
    row={'qid':qid,'repeat':rep,'methods':{}}
    offset=(i+max(rep,0))%len(MODES)
    for mode in MODES[offset:]+MODES[:offset]:
     started=perf_counter();ranked=call(mode,qid,terms,vector);ms=(perf_counter()-started)*1000
     if rep<0:continue
     n,r=quality(ranked,labels[qid]);positive={d for d,rel in labels[qid].items() if rel>0}
     values={'ranked':ranked,'ndcg@10':n,'recall@10':r,'recall@50':len(set(ranked[:50])&positive)/len(positive),'recall@100':len(set(ranked[:100])&positive)/len(positive),'ms':ms}
     row['methods'][mode]=values;scores[mode].append(values)
    if rep>=0:
     output.append(row)
     if len(output)%100==0:event(dataset=name,stage='measuring',requests_per_method=len(output),total_per_method=len(queries)*3)
  c.execute('COMMIT')
 (target/'queries.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in output))
 verified=audit(output,labels,target/'trec_eval')
 methods={m:{**{k:mean(x[k] for x in vals) for k in ('ndcg@10','recall@10','recall@50','recall@100')},'p95_ms':float(np.percentile([x['ms'] for x in vals],95))} for m,vals in scores.items()}
 p=target/'summary.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps({'dataset':name,'database':db,'metadata':meta,'protocol':PROTOCOL,'methods':methods,'official_metric_parity':verified},indent=2)+'\n');tmp.replace(p)
 event(dataset=name,stage='complete',metrics=methods)

def main():
 lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
 (OUT/'runner.pid').write_text(str(os.getpid())+'\n');(OUT/'protocol.json').write_text(json.dumps(PROTOCOL,indent=2)+'\n');summarize()
 settings=connection_args(SimpleNamespace(host='127.0.0.1',port=15433,user='postgres',env_file=ROOT/'.vexdb-pg18.env'))
 failures=[]
 for name in BENCHMARKS:
  if (OUT/name/'summary.json').exists():continue
  event(dataset=name,stage='starting')
  try:measure(name,settings)
  except Exception as e:
   traceback.print_exc();event(dataset=name,stage='failed',error=str(e));failures.append(name)
  summarize()
 event(stage='complete' if not failures else 'incomplete',failed_datasets=failures)
if __name__=='__main__':main()
