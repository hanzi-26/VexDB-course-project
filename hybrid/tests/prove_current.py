"""Query-paired evidence from existing same-round runs; repeats are not independent queries."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
from collections import defaultdict
import json
from statistics import mean
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'diagnostics/results/baseline-threeway-v1'
rng=np.random.default_rng(20261129);by_dataset={};bootstrap=[]
for p in sorted(OUT.glob('*/summary.json')):
 name=p.parent.name;groups=defaultdict(list)
 for line in (p.parent/'queries.jsonl').open():
  row=json.loads(line);a=row['methods']['vector'];b=row['methods']['hybrid']
  groups[row['qid']].append([b[k]-a[k] for k in ('ndcg@10','recall@10','recall@50','recall@100')])
 delta=np.array([np.mean(v,axis=0) for v in groups.values()]);n=len(delta)
 sampled=delta[rng.integers(0,n,size=(5000,n))].mean(1);bootstrap.append(sampled)
 by_dataset[name]={'unique_queries':n,'delta_ndcg':float(delta[:,0].mean()),'delta_ndcg_ci95':np.percentile(sampled[:,0],[2.5,97.5]).tolist(),
  'improved_queries':int((delta[:,0]>1e-8).sum()),'worsened_queries':int((delta[:,0]<-1e-8).sum()),'tied_queries':int((abs(delta[:,0])<=1e-8).sum())}
macro=np.mean(bootstrap,axis=0)
result={'scope':'Post-hoc evidence on inspected public BEIR subsets; not independent blind validation. Average repeats within query, then paired bootstrap5000 within each dataset; dataset-macro average. CI conditional on these6 datasets, not a population of new domains.',
 'datasets':by_dataset,'macro_ci95':{k:np.percentile(macro[:,i],[2.5,97.5]).tolist() for i,k in enumerate(('delta_ndcg@10','delta_recall@10','delta_recall@50','delta_recall@100'))}}
(OUT/'paired-proof.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
