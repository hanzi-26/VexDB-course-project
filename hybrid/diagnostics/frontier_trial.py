"""Fixed BGE128, adaptive candidate depth and a tiny risk-sensitive query policy."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys,json,time,hashlib
from statistics import mean
import numpy as np
from sklearn.tree import DecisionTreeRegressor
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmarks'));sys.path.insert(0,str(ROOT/'diagnostics'))
from beir_benchmark import load_dataset,BENCHMARKS,tokenize
from standard_metrics import quality
from retrieval import BM25,top
from hybrid_client.fusion import fuse
from hybrid_client.adaptive import choose_action
OUT=ROOT/'diagnostics/results/frontier-v1';OUT.mkdir(parents=True,exist_ok=True)
ACTIONS=[{'name':'vector100','depth':100,'method':'window_cc','weight':0.},
         {'name':'window100_03','depth':100,'method':'window_cc','weight':.3}]
for depth,method,weights in [(100,'window_cc',(.1,.5)),(100,'cc_linear',(.3,.5)),(400,'window_cc',(.1,.3,.5)),(400,'cc_linear',(.1,.3,.5,.7))]:
 for w in weights:ACTIONS.append({'name':f'{method}{depth}_{w}','depth':depth,'method':method,'weight':w})
FEATURES=['cos1','gap1_2','gap1_10','gap1_100','std_top10','mean_top10','unique_terms','mean_idf','max_idf','rare_fraction','oov_fraction','digit_fraction']
PROTOCOL={'date':'2026-11-28','embedding':'frozen BGE128','actions':ACTIONS,'features':FEATURES,'tree_depth':3,'min_samples_leaf':60,'risk_penalty':.5,'expansion_cost_proxy':.003,'margin':.002,
 'validation':'Leave one whole dataset out. Macro-balanced training. All hyperparameters fixed before this run. Test labels not used for that fold. Exploratory on previously inspected public samples, not a new blind test.',
 'scope':'Inspired by query-adaptive fusion and adaptive-depth research; not reproduction of QDAP/EAHR, no certified complete-list equivalence. Policy features use ANN first100 and term statistics only; no query-time LLM.'}

def save(p,obj):p.write_text(json.dumps(obj,indent=2)+'\n')
def event(**r):
 print(r,flush=True)
 with (OUT/'status.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')

def collect(name):
 docs,queries,labels,meta=load_dataset(name,20000,300)
 base=ROOT/'diagnostics/results'/('diagnostic-v1' if name in ('nfcorpus','arguana') else 'diagnostic-bge128-v1')/name/'vectors'
 cache=OUT/(name+'-candidates.jsonl')
 if cache.exists():return [json.loads(s) for s in cache.read_text().splitlines()],labels
 dv=np.load(base/'bge128.npy');dv/=np.linalg.norm(dv,axis=1,keepdims=True)
 qv=np.load(base/'bge-queries128.npy');qv/=np.linalg.norm(qv,axis=1,keepdims=True)
 ids=[d['docid'] for d in docs];idx={d:i for i,d in enumerate(ids)}
 bm=BM25([tokenize(d['title']+'\n'+d['text']) for d in docs]);rows=[]
 for (qid,text),vec in zip(queries,qv,strict=True):
  terms=sorted(set(tokenize(text)));v=dv@vec;b=bm.score(terms)
  dense=top(v,ids,qid,k=400);lex=top(b,ids,qid,k=400,positive_only=True);union=set(dense)|set(lex)
  vs=[float(v[idx[x]]) for x in dense[:100]];idfs=[bm.postings[t][2] for t in terms if t in bm.postings]
  x=[vs[0],vs[0]-vs[1],vs[0]-vs[9],vs[0]-vs[-1],float(np.std(vs[:10])),mean(vs[:10]),len(terms),mean(idfs) if idfs else 0,max(idfs,default=0),
     sum(len(bm.postings[t][0])/len(docs)<.01 for t in terms if t in bm.postings)/max(len(terms),1),
     1-len(idfs)/max(len(terms),1),sum(any(c.isdigit() for c in t) for t in terms)/max(len(terms),1)]
  rows.append({'qid':qid,'dense':dense,'lexical':lex,'cosine_scores':{d:float(v[idx[d]]) for d in union},'bm25_scores':{d:float(b[idx[d]]) for d in union},'features':x})
 cache.write_text(''.join(json.dumps(r)+'\n' for r in rows));return rows,labels

def ranking(row,a):return fuse(row['dense'],row['lexical'],row['cosine_scores'],row['bm25_scores'],text_weight=a['weight'],method=a['method'],depth=a['depth'],top_k=100)

def export_tree(m,node=0):
 t=m.tree_
 if t.children_left[node]<0:return {'values':t.value[node].reshape(-1).tolist()}
 return {'feature':int(t.feature[node]),'threshold':float(t.threshold[node]),'left':export_tree(m,t.children_left[node]),'right':export_tree(m,t.children_right[node])}

def fit(names,data,quality_scores):
 x=np.concatenate([np.array([r['features'] for r in data[n][0]]) for n in names]);ys=[];weights=[]
 for n in names:
  scores=quality_scores[n][:,:,0];delta=scores-scores[:,1:2]
  target=delta-.5*np.maximum(-delta,0)-np.array([.003*(a['depth']/100-1) for a in ACTIONS])
  ys.append(target);weights.extend([1/len(target)]*len(target))
 model=DecisionTreeRegressor(max_depth=3,min_samples_leaf=60,random_state=20261128).fit(x,np.concatenate(ys),sample_weight=weights)
 return {'actions':ACTIONS,'fallback':1,'margin':.002,'feature_names':FEATURES,'tree':export_tree(model)}

def main():
 save(OUT/'protocol.json',PROTOCOL);data={};scores={}
 for name in BENCHMARKS:
  event(dataset=name,stage='collecting');rows,labels=collect(name);data[name]=(rows,labels)
  scores[name]=np.array([[quality(ranking(r,a),labels[r['qid']]) for a in ACTIONS] for r in rows]);event(dataset=name,stage='scored')
 report={};rng=np.random.default_rng(20261128)
 for name in BENCHMARKS:
  train=[n for n in BENCHMARKS if n!=name];profile=fit(train,data,scores);save(OUT/(name+'-policy.json'),profile)
  macro=np.mean([scores[n][:,:,0].mean(0) for n in train],axis=0);fixed=int(macro.argmax())
  indices=[ACTIONS.index(choose_action(r['features'],profile)) for r in data[name][0]]
  pairs=scores[name][np.arange(len(indices)),indices];base=scores[name][:,1,:];vector=scores[name][:,0,:]
  event(dataset=name,actions={a['name']:indices.count(i) for i,a in enumerate(ACTIONS) if i in indices})
  ci=rng.integers(0,len(indices),size=(5000,len(indices)));delta=pairs[:,0]-base[:,0]
  methods={}
  for m,v in [('vector',vector),('previous_window',base),('best_fixed_cross_domain',scores[name][:,fixed,:]),('adaptive',pairs)]:
   methods[m]={'ndcg@10':float(v[:,0].mean()),'recall@10':float(v[:,1].mean())}
  report[name]={'metrics':methods,'best_fixed_action':ACTIONS[fixed],'delta_ndcg_ci95':np.percentile(delta[ci].mean(1),[2.5,97.5]).tolist(),
   'improved_queries':int((delta>1e-8).sum()),'worsened_queries':int((delta< -1e-8).sum()),'expansion_rate':mean(ACTIONS[i]['depth']>100 for i in indices),
   'actions':{a['name']:indices.count(i) for i,a in enumerate(ACTIONS) if i in indices}}
  (OUT/(name+'-rankings.jsonl')).write_text(''.join(json.dumps({'qid':r['qid'],'method':m,'ranked':ranking(r,ACTIONS[j])[:10]})+'\n' for k,r in enumerate(data[name][0]) for m,j in [('vector',0),('previous_window',1),('best_fixed_cross_domain',fixed),('adaptive',indices[k])]))
 save(OUT/'summary.json',report);save(OUT/'fit-all-policy.json',fit(list(BENCHMARKS),data,scores))
 lines=['# 前沿思路实验：查询自适应＋候选扩展','', '固定BGE128。每次留出整个目标数据集，其他5组训练或选固定配置；树深3，叶子最少60查询，风险惩罚0.5。后验探索，非全新盲测。无在线LLM；400深度扩展不等同EAHR精确停止。','', '| 数据集 | 旧窗口nDCG | 固定配置nDCG | 自适应nDCG | 旧Recall@10 | 固定Recall@10 | 自适应Recall@10 | 自适应增益95%CI |','|---|---:|---:|---:|---:|---:|---:|---|']
 for n,r in report.items():
  m=r['metrics'];ci=r['delta_ndcg_ci95'];lines.append(f"| {n} | {m['previous_window']['ndcg@10']:.4f} | {m['best_fixed_cross_domain']['ndcg@10']:.4f} | {m['adaptive']['ndcg@10']:.4f} | {m['previous_window']['recall@10']:.2%} | {m['best_fixed_cross_domain']['recall@10']:.2%} | {m['adaptive']['recall@10']:.2%} | [{ci[0]:+.4f},{ci[1]:+.4f}] |")
 for m in ('vector','previous_window','best_fixed_cross_domain','adaptive'):lines.append(f"\n{m} 六组均值：nDCG={mean(r['metrics'][m]['ndcg@10'] for r in report.values()):.4f}，Recall={mean(r['metrics'][m]['recall@10'] for r in report.values()):.2%}")
 (OUT/'summary.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True);event(stage='complete')

if __name__=='__main__':main()
