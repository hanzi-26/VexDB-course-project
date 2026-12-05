"""Independent trec_eval audit for exploratory adaptive-policy and ranker outputs."""
from pathlib import Path
import sys,json,tempfile,subprocess
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT/'benchmarks'))
from beir_benchmark import load_dataset,BENCHMARKS
from standard_metrics import quality
result={}
for name in BENCHMARKS:
 _,_,labels,_=load_dataset(name,20000,300)
 p=ROOT/'diagnostics/results/frontier-v1'/(name+'-rankings.jsonl')
 rows=[json.loads(s) for s in p.read_text().splitlines()]
 rank=json.loads((ROOT/'diagnostics/results/rank-interaction-v1'/(name+'-rankings.json')).read_text())
 for mode in ('transfer','within'):
  rows.extend({'qid':r['qid'],'method':mode,'ranked':r['ranked']} for r in rank[mode])
 with tempfile.TemporaryDirectory() as td:
  d=Path(td);qids={r['qid'] for r in rows};(d/'qrels').write_text(''.join(f'{q} 0 {x} {v}\n' for q in qids for x,v in labels[q].items()))
  for mode in {r['method'] for r in rows}:
   selected=[r for r in rows if r['method']==mode];expected={r['qid']:quality(r['ranked'],labels[r['qid']]) for r in selected}
   assert len(expected)==len(selected)
   (d/'run').write_text(''.join(f"{r['qid']} Q0 {x} {i} {100-i} test\n" for r in selected for i,x in enumerate(r['ranked'],1)))
   raw=subprocess.check_output([str(ROOT/'baselines/tools/trec_eval'),'-q','-c','-m','ndcg_cut.10','-m','recall.10',str(d/'qrels'),str(d/'run')],text=True)
   for line in raw.splitlines():
    metric,qid,value=line.split()
    if qid!='all':assert abs(float(value)-expected[qid][0 if metric=='ndcg_cut_10' else 1])<.000051
 result[name]=True
p=ROOT/'diagnostics/results/frontier-v1/official-audit.json';p.write_text(json.dumps(result,indent=2)+'\n')
print('Adaptive and residual-ranking outputs:6 datasets passed official trec_eval parity')
