"""Validate score contracts and compare actual optimized ranks with NIST trec_eval."""
from pathlib import Path
import json,subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmarks'))
from hybrid_client.fusion import fuse
assert 'torch' not in sys.modules
D=['a','b','c'];B=['b'];V={'a':.9,'b':.8,'c':.7};T={'a':0,'b':10,'c':0}
assert fuse(D,B,V,T,text_weight=0)==D
assert fuse(D,B,V,T,text_weight=.3)==D
assert fuse(D,B,V,T,text_weight=.5)[:2]==['b','a']
assert set(fuse(D,['x'],dict(V,x=.6),dict(T,x=100),method='window_cc'))==set(D)
from beir_benchmark import load_dataset,BENCHMARKS
from standard_metrics import quality
out=ROOT/'diagnostics/results/fusion-score-v1';verified={}
for name in BENCHMARKS:
 _,_,qrels,_=load_dataset(name,20000,300)
 rows=[json.loads(x) for x in (out/(name+'-rankings.jsonl')).read_text().splitlines()]
 with tempfile.TemporaryDirectory() as tmp:
  path=Path(tmp);qids={r['qid'] for r in rows}
  (path/'qrels').write_text(''.join(f'{q} 0 {d} {rel}\n' for q in qids for d,rel in qrels[q].items()))
  for method in ('vector','equal_rrf','optimized'):
   selected=[r for r in rows if r['method']==method]
   (path/'run').write_text(''.join(f"{r['qid']} Q0 {d} {rank} {100-rank} scorefusion\n" for r in selected for rank,d in enumerate(r['ranked'],1)))
   raw=subprocess.check_output([str(ROOT/'baselines/tools/trec_eval'),'-q','-c','-m','ndcg_cut.10','-m','recall.10',str(path/'qrels'),str(path/'run')],text=True)
   expected={r['qid']:quality(r['ranked'],qrels[r['qid']]) for r in selected}
   for line in raw.splitlines():
    metric,qid,val=line.split()
    if qid!='all':assert abs(float(val)-expected[qid][0 if metric=='ndcg_cut_10' else 1])<.000051
  verified[name]=True
(out/'official-audit.json').write_text(json.dumps(verified,indent=2)+'\n')
print('Score normalization, vector fallback, window boundaries and six-dataset official metric parity: passed')
