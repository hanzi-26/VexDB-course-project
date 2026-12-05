"""Measure the bounded score-fusion prototype in isolated768D VexDB databases."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json,subprocess,fcntl
from datetime import datetime
from zoneinfo import ZoneInfo
from types import SimpleNamespace
from time import perf_counter
from statistics import mean
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmarks'))
import numpy as np,psycopg
from beir_benchmark import load_dataset,tokenize,BENCHMARKS
from evaluate import connection_args,setup_database,import_documents,digest
from standard_metrics import quality
from hybrid_client.fusion import fuse
OUT=ROOT/'diagnostics/results/fusion-score-online-v1';OUT.mkdir(parents=True,exist_ok=True)
CROSS=(ROOT/'tests/window_score.sql').read_text()

def save(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n')
def status(**kw):
 kw={'time':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),**kw}
 with (OUT/'status.jsonl').open('a') as f:f.write(json.dumps(kw)+'\n')
 print(kw,flush=True)

def main():
 lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
 (OUT/'runner.pid').write_text(str(os.getpid())+'\n')
 settings=connection_args(SimpleNamespace(host='127.0.0.1',port=15433,user='postgres',env_file=ROOT/'.vexdb-pg18.env'))
 for name in BENCHMARKS:
  target=OUT/name;target.mkdir(exist_ok=True)
  if (target/'summary.json').exists():continue
  status(dataset=name,stage='preparing')
  db='vexdb_bge_score_'+name.replace('-','_');setup_database(settings,db)
  base=ROOT/'diagnostics/results'/('diagnostic-v1' if name in ('nfcorpus','arguana') else 'diagnostic-bge128-v1')/name
  docs,queries,labels,meta=load_dataset(name,20000,300)
  dv=np.load(base/'vectors/bge128.npy',mmap_mode='r');qv=np.load(base/'vectors/bge-queries128.npy',mmap_mode='r')
  with psycopg.connect(**settings,dbname=db,autocommit=True) as c:
   import_documents(c,docs,dv,digest([meta,'bge128-score-v1']),tokenize=tokenize)
   c.execute('VACUUM ANALYZE');c.execute('SET jit=off');c.execute('SET plan_cache_mode=force_custom_plan')
   c.execute('SET vexdb.ef_search=100');c.execute('SET statement_timeout=30000')
   prepared=[(qid,sorted(set(tokenize(text))),json.dumps(v.tolist())) for (qid,text),v in zip(queries,qv,strict=True)]
   results={'vector':[],'window_cc':[]};rows=[]
   def call(qid,terms,v,mode):
    # Fetch101 to remove the query's self-document, then retain100.
    found=c.execute('SELECT doc_id,1.-(embedding <=> %s::floatvector) FROM vexdb_hybrid.docs ORDER BY embedding <=> %s::floatvector LIMIT 101',(v,v),prepare=False).fetchall()
    found=[(i,s) for i,s in found if docs[i-1]['docid']!=qid][:100]
    dense=[docs[i-1]['docid'] for i,s in found]
    if mode=='vector':return dense[:10]
    bm=c.execute(CROSS,(terms,[i for i,s in found]),prepare=False).fetchall()
    lexical_scores={docs[i-1]['docid']:score for i,score in bm}
    return fuse(dense,[],{docs[i-1]['docid']:s for i,s in found},lexical_scores,text_weight=.3,method='window_cc',top_k=10)
   status(dataset=name,stage='measuring')
   for rep in range(-1,3):
    for index,(qid,terms,v) in enumerate(prepared[:20] if rep<0 else prepared):
     modes=('vector','window_cc') if (index+rep)%2 else ('window_cc','vector')
     row={'qid':qid,'repeat':rep,'methods':{}}
     for mode in modes:
      started=perf_counter();ranked=call(qid,terms,v,mode);ms=(perf_counter()-started)*1000
      if rep>=0:
       ndcg,recall=quality(ranked,labels[qid]);results[mode].append((ndcg,recall,ms))
       row['methods'][mode]={'ranked':ranked,'ms':ms}
     if rep>=0:rows.append(row)
   (target/'queries.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
   metrics={m:{'ndcg@10':mean(x[0] for x in vals),'recall@10':mean(x[1] for x in vals),'p95_ms':float(np.percentile([x[2] for x in vals],95))} for m,vals in results.items()}
   save(target/'summary.json',{'dataset':name,'database':db,'metadata':meta,'methods':metrics,'queries':len(queries),'repeats':3,
      'config':{'embedding':'bge128','candidates':100,'lexical_weight':.3,'jit':'off','plan_cache_mode':'force_custom_plan','ef_search':100},
      'timing':'Includes ANN SQL and cross-scoring SQL plus network/client fusion, excludes model encoding. Corpus and indexes are newly built768D; compare same-round vector only. Experimental SQL; no extension migration installed.'})
   status(dataset=name,stage='complete',metrics=metrics)
  report=['# VexDB768维在线窗口融合验证','','同轮纯向量对照；单连接3轮；包含SQL、本机往返和客户端融合，不含查询编码。jit关闭，custom plan，ef_search100。','', '| 数据集 | 方法 | nDCG@10 | Recall@10 | P95 ms |','|---|---|---:|---:|---:|']
  for d in BENCHMARKS:
   p=OUT/d/'summary.json'
   if p.exists():
    s=json.loads(p.read_text())
    for m,v in s['methods'].items():report.append(f"| {d} | {m} | {v['ndcg@10']:.4f} | {v['recall@10']:.2%} | {v['p95_ms']:.2f} |")
  (OUT/'summary.md').write_text('\n'.join(report)+'\n')
 status(stage='all_complete')

if __name__=='__main__':main()
