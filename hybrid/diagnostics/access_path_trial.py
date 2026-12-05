"""Compare exact BM25 window access paths, including ANN and client fusion."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,time
from pathlib import Path
from types import SimpleNamespace
from statistics import mean
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmarks'))
import numpy as np,psycopg
from beir_benchmark import load_dataset,BENCHMARKS,tokenize
from evaluate import connection_args
from hybrid_client.fusion import fuse
from standard_metrics import quality
OUT=ROOT/'diagnostics/results/access-path-v1';OUT.mkdir(parents=True,exist_ok=True)
SQL={k:(ROOT/'tests'/f).read_text() for k,f in [('point','window_score.sql'),('forward','window_score_forward.sql')]}

def event(**r):
 print(r,flush=True)
 with (OUT/'status.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')

def main():
 settings=connection_args(SimpleNamespace(host='127.0.0.1',port=15433,user='postgres',env_file=ROOT/'.vexdb-pg18.env'))
 for name in ('arguana','nfcorpus','fiqa','scidocs','trec-covid','quora'):
  out=OUT/name;out.mkdir(exist_ok=True)
  if (out/'summary.json').exists():continue
  event(dataset=name,stage='starting');docs,queries,labels,_=load_dataset(name,20000,300)
  base=ROOT/'diagnostics/results'/('diagnostic-v1' if name in ('nfcorpus','arguana') else 'diagnostic-bge128-v1')/name/'vectors'
  qv=np.load(base/'bge-queries128.npy');prepared=[(qid,sorted(set(tokenize(t))),json.dumps(v.tolist())) for (qid,t),v in zip(queries,qv,strict=True)]
  methods=('point','forward','adaptive');samples={m:[] for m in methods};rows=[]
  with psycopg.connect(**settings,dbname='vexdb_bge_score_'+name.replace('-','_'),autocommit=True) as c:
   c.execute('SET jit=off');c.execute('SET plan_cache_mode=force_custom_plan');c.execute('SET vexdb.ef_search=100');c.execute('SET statement_timeout=30000')
   for rep in (-1,0,1,2):
    for i,(qid,terms,v) in enumerate(prepared[:20] if rep<0 else prepared):
     result={};scores={}
     for m in methods[i%3:]+methods[:i%3]:
      start=time.perf_counter();found=c.execute('SELECT doc_id,1.-(embedding <=> %s::floatvector) FROM vexdb_hybrid.docs ORDER BY embedding <=> %s::floatvector LIMIT 101',(v,v),prepare=False).fetchall()
      found=[(d,s) for d,s in found if docs[d-1]['docid']!=qid][:100];ids=[d for d,s in found]
      mode=('forward' if len(terms)>=24 else 'point') if m=='adaptive' else m
      score={d:float(s) for d,s in c.execute(SQL[mode],(terms,ids),prepare=False).fetchall()}
      dense=[docs[d-1]['docid'] for d,s in found]
      ranked=fuse(dense,[],{docs[d-1]['docid']:s for d,s in found},{docs[d-1]['docid']:score.get(d,0.) for d,s in found},method='window_cc')
      ms=(time.perf_counter()-start)*1000;result[m]=ranked;scores[m]=score
      if rep>=0:samples[m].append((*quality(ranked,labels[qid]),ms))
     # Verify scoring on identical candidates; separate ANN calls may return different approximate tails.
     checked={}
     for path in ('point','forward'):
      checked[path]={d:float(s) for d,s in c.execute(SQL[path],(terms,ids),prepare=False).fetchall()}
     for doc in set(checked['point'])|set(checked['forward']):
      if not np.isclose(checked['point'].get(doc,0),checked['forward'].get(doc,0),rtol=1e-10,atol=1e-10):raise ValueError(f'BM25 parity failed {name}/{qid}/{doc}')
     orders=[]
     for path in ('point','forward'):
      orders.append(fuse(dense,[],{docs[d-1]['docid']:s for d,s in found},{docs[d-1]['docid']:checked[path].get(d,0.) for d,s in found},method='window_cc'))
     if orders[0]!=orders[1]:raise ValueError(f'Shared-candidate ranking parity failed {name}/{qid}')
     if rep>=0:rows.append({'qid':qid,'repeat':rep,'methods':result})
   metrics={m:{'ndcg@10':mean(r[0] for r in a),'recall@10':mean(r[1] for r in a),'p95_ms':float(np.percentile([r[2] for r in a],95))} for m,a in samples.items()}
   (out/'summary.json').write_text(json.dumps({'dataset':name,'methods':metrics,'exact_score_and_ranking_parity':True,'timing':'Includes ANN SQL, scoring SQL, network and client fusion; excludes encoding. Repeated3, interleaved, warmup20, jitoff, ef100. Adaptive threshold24 unique terms is an experimental heuristic, not trained from target relevance labels.'},indent=2)+'\n')
   event(dataset=name,stage='complete',metrics=metrics)
   lines=['# VexDB查询访问路径对比','','相同768维BGE128、100候选、全局BM25统计、0.3文本权重。逐查询核对两种路径分数及排名一致；计时含SQL和客户端、不含编码。','', '| 数据集 | 点查P95 ms | 前向词项P95 ms | 自适应P95 ms | nDCG@10 | Recall@10 |','|---|---:|---:|---:|---:|---:|']
   for p in sorted(OUT.glob('*/summary.json')):
    s=json.loads(p.read_text());m=s['methods'];lines.append(f"| {s['dataset']} | {m['point']['p95_ms']:.2f} | {m['forward']['p95_ms']:.2f} | {m['adaptive']['p95_ms']:.2f} | {m['adaptive']['ndcg@10']:.4f} | {m['adaptive']['recall@10']:.2%} |")
   (OUT/'summary.md').write_text('\n'.join(lines)+'\n')
 event(stage='all_complete')
if __name__=='__main__':main()
