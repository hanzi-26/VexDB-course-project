"""Small sparse/dense interaction ranker with cross-domain and query-held-out tests."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,sys,hashlib,time
from statistics import mean
import numpy as np
from lightgbm import LGBMRanker
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'benchmarks'))
from beir_benchmark import load_dataset,BENCHMARKS
from standard_metrics import quality
SOURCE=ROOT/'diagnostics/results/frontier-v1'
OUT=ROOT/'diagnostics/results/rank-interaction-v1';OUT.mkdir(parents=True,exist_ok=True)

def event(**r):
 print(r,flush=True)
 with (OUT/'status.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')

def load(name):
 _,_,labels,_=load_dataset(name,20000,300)
 rows=[json.loads(s) for s in (SOURCE/(name+'-candidates.jsonl')).read_text().splitlines()];groups=[]
 for row in rows:
  d=row['dense'][:100];b=row['lexical'][:100];ids=sorted(set(d)|set(b))
  dr={x:i for i,x in enumerate(d,1)};br={x:i for i,x in enumerate(b,1)}
  v=row['cosine_scores'];t=row['bm25_scores'];lo=min(v[x] for x in d);hi=max(v[x] for x in d);ma=max((t[x] for x in b),default=1.) or 1.
  x=[];prior=[]
  for doc in ids:
   semantic=max(0.,(v[doc]-lo)/max(hi-lo,1e-9));lexical=t[doc]/ma
   prior.append(.7*semantic+.3*lexical)
   x.append([v[doc],semantic,lexical,np.log1p(t[doc]),1/(60+dr[doc]) if doc in dr else 0,1/(60+br[doc]) if doc in br else 0,
             float(doc in dr),float(doc in br),semantic*lexical,semantic-lexical,min(semantic,lexical),max(semantic,lexical),*row['features']])
  groups.append({'qid':row['qid'],'ids':ids,'x':np.asarray(x,dtype=np.float32),'y':np.asarray([max(0,labels[row['qid']].get(doc,0)) for doc in ids]),'prior':np.asarray(prior),
                 'labels':labels[row['qid']],'fold':int.from_bytes(hashlib.sha256(('rank-v1:'+row['qid']).encode()).digest()[:4],'big')%3})
 return groups

def fit(groups):
 m=LGBMRanker(objective='lambdarank',n_estimators=60,num_leaves=7,max_depth=3,min_child_samples=100,learning_rate=.03,reg_lambda=10.,
              lambdarank_truncation_level=10,label_gain=[0,1,2,3,4],n_jobs=1,verbosity=-1,random_state=20261128,deterministic=True,force_col_wise=True)
 m.fit(np.concatenate([g['x'] for g in groups]),np.concatenate([g['y'] for g in groups]),group=[len(g['ids']) for g in groups],init_score=np.concatenate([g['prior'] for g in groups]))
 return m

def evaluate(model,groups):
 result=[]
 for g in groups:
  residual=model.predict(g['x'])
  # Keep the incumbent as a strong prior; limited residual avoids an abrupt full rerank.
  score=g['prior']+.25*residual
  order=np.argsort(-score,kind='stable');prior=np.argsort(-g['prior'],kind='stable')
  ranked=[g['ids'][i] for i in order[:10]];base=[g['ids'][i] for i in prior[:10]]
  result.append({'qid':g['qid'],'ranked':ranked,'base':base,'metrics':quality(ranked,g['labels']),'baseline':quality(base,g['labels'])})
 return result

def metrics(rows):
 rng=np.random.default_rng(20261128);d=np.asarray([r['metrics'][0]-r['baseline'][0] for r in rows]);ix=rng.integers(0,len(rows),size=(5000,len(rows)))
 return {'ndcg@10':mean(r['metrics'][0] for r in rows),'recall@10':mean(r['metrics'][1] for r in rows),'baseline_ndcg':mean(r['baseline'][0] for r in rows),
         'delta_ci95':np.percentile(d[ix].mean(1),[2.5,97.5]).tolist()}

def main():
 protocol={'encoder':'BGE128 unchanged','method':'LambdaMART residual sparse-dense score interaction, 60 trees,7 leaves,depth3; prior+.25*residual',
 'validation':'Cross-domain LODO and separate within-domain3-fold query holdout. No test query labels in corresponding ranker fit. All prior data previously inspected: post-hoc exploratory, not blind test.',
 'purpose':'Check whether cheap document-level interactions help where query-only routing failed; not claimed as reproduction of HybridSparse/QDAP.'}
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
 data={n:load(n) for n in BENCHMARKS};report={}
 for name in BENCHMARKS:
  event(dataset=name,stage='cross_domain_fit');m=fit([g for n in BENCHMARKS if n!=name for g in data[n]])
  transfer=evaluate(m,data[name]);m.booster_.save_model(str(OUT/(name+'-transfer-model.txt')))
  within=[]
  for fold in range(3):
   event(dataset=name,stage='within_domain_fold',fold=fold)
   train=[g for g in data[name] if g['fold']!=fold];test=[g for g in data[name] if g['fold']==fold]
   m=fit(train);within.extend(evaluate(m,test))
  report[name]={'cross_domain':metrics(transfer),'within_domain':metrics(within)}
  (OUT/(name+'-rankings.json')).write_text(json.dumps({'transfer':transfer,'within':within})+'\n')
  (OUT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
  event(dataset=name,stage='done',metrics=report[name])
 lines=['# 轻量残差排序实验','','固定BGE128，候选100＋100；LambdaMART学习稀疏/语义分数及查询统计交互。跨库迁移和库内3折留出分别报告，不混用；后验探索，不能称盲测。','',
 '| 数据集 | 固定分数融合nDCG | 跨库残差nDCG | 库内留出残差nDCG | 库内Recall@10 | 库内增益CI95 |','|---|---:|---:|---:|---:|---|']
 for n,r in report.items():
  a=r['cross_domain'];b=r['within_domain'];lines.append(f"| {n} | {a['baseline_ndcg']:.4f} | {a['ndcg@10']:.4f} | {b['ndcg@10']:.4f} | {b['recall@10']:.2%} | {b['delta_ci95']} |")
 for mode in ['cross_domain','within_domain']:lines.append(f"\n{mode}: nDCG={mean(r[mode]['ndcg@10'] for r in report.values()):.4f}, Recall={mean(r[mode]['recall@10'] for r in report.values()):.2%}")
 (OUT/'summary.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True);event(stage='complete')
if __name__=='__main__':main()
