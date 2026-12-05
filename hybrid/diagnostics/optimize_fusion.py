"""Exact-score fusion optimization, leave-one-dataset-out quality validation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import json
from pathlib import Path
import sys,time
from itertools import product
from statistics import mean
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmarks'));sys.path.insert(0,str(ROOT/'diagnostics'))
from hybrid_client.fusion import fuse
from beir_benchmark import BENCHMARKS,load_dataset,tokenize
from retrieval import BM25,top
from standard_metrics import quality
OUT=ROOT/'diagnostics/results/fusion-score-v1';OUT.mkdir(parents=True,exist_ok=True)
CONFIGS=[('cc_log',0.)]+list(product(('cc_log','cc_linear','rrf10','rrf60','window_cc'),(.025,.05,.1,.15,.2,.3,.4,.5)))


def event(**kw):
    print(kw,flush=True)
    with (OUT/'status.jsonl').open('a') as f:f.write(json.dumps(kw)+'\n')


def rows_for(name):
    base=ROOT/'diagnostics/results'/('diagnostic-v1' if name in ('nfcorpus','arguana') else 'diagnostic-bge128-v1')/name
    cache=OUT/(name+'-scores.jsonl')
    docs,queries,qrels,meta=load_dataset(name,20000,300)
    if cache.exists():return [json.loads(x) for x in cache.read_text().splitlines()],qrels
    ids=[d['docid'] for d in docs];vectors=np.load(base/'vectors/bge128.npy');vectors/=np.linalg.norm(vectors,axis=1,keepdims=True)
    qv=np.load(base/'vectors/bge-queries128.npy');qv/=np.linalg.norm(qv,axis=1,keepdims=True)
    bm=BM25([tokenize(d['title']+'\n'+d['text']) for d in docs]);indices={d:i for i,d in enumerate(ids)}
    rows=[]
    for (qid,text),v in zip(queries,qv,strict=True):
        vs=vectors@v;bs=bm.score(tokenize(text));d=top(vs,ids,qid);b=top(bs,ids,qid,positive_only=True)
        union=set(d)|set(b)
        rows.append({'qid':qid,'dense':d,'lexical':b,'cosine_scores':{x:float(vs[indices[x]]) for x in union},
                     'bm25_scores':{x:float(bs[indices[x]]) for x in union}})
    cache.write_text(''.join(json.dumps(r)+'\n' for r in rows));return rows,qrels


def rank(r,c):
    return fuse(r['dense'],r['lexical'],r['cosine_scores'],r['bm25_scores'],text_weight=c[1],method=c[0],top_k=100)


def main():
    (OUT/'protocol.json').write_text(json.dumps({'embedding':'bge128 frozen','configs':CONFIGS,'selection':'Hold out entire target dataset; choose parameters on other5 datasets, macro nDCG. No target qrels in selection. Tie favors lower lexical weight.','scope':'Exploratory post-hoc validation on previously inspected BEIR subsets; not a new blind test. Online SQL latency is not measured.'},indent=2)+'\n')
    data={};scores={}
    for name in BENCHMARKS:
        event(dataset=name,stage='collecting_scores');rows,labels=rows_for(name);data[name]=(rows,labels)
        scores[name]=np.asarray([[quality(rank(r,c),labels[r['qid']])[0] for r in rows] for c in CONFIGS])
        event(dataset=name,stage='scored')
    means={n:v.mean(1) for n,v in scores.items()};report={};rng=np.random.default_rng(20261127)
    for name in BENCHMARKS:
        train=np.mean([means[n] for n in BENCHMARKS if n!=name],axis=0)
        best=max(range(len(CONFIGS)),key=lambda j:(train[j],-CONFIGS[j][1]))
        config=CONFIGS[best];rows,labels=data[name]
        pure=scores[name][0];selected=scores[name][best]
        ix=rng.integers(0,len(rows),size=(5000,len(rows)))
        metrics={};rankings=[]
        for label,c in [('vector',CONFIGS[0]),('equal_rrf',('rrf60',.5)),('optimized',config)]:
            times=[];vals=[]
            for r in rows:
                start=time.perf_counter_ns();found=rank(r,c);times.append((time.perf_counter_ns()-start)/1e6)
                ndcg,recall=quality(found,labels[r['qid']]);vals.append((ndcg,recall))
                rankings.append({'qid':r['qid'],'method':label,'ranked':found[:10]})
            metrics[label]={'ndcg@10':mean(v[0] for v in vals),'recall@10':mean(v[1] for v in vals),'fusion_only_p95_ms':float(np.percentile(times,95))}
        delta=selected-pure;ci=np.percentile(delta[ix].mean(1),[2.5,97.5]).tolist()
        eligible=[j for j,c in enumerate(CONFIGS) if c[0]=='window_cc' or c[1]==0]
        window_best=max(eligible,key=lambda j:(train[j],-CONFIGS[j][1]))
        window_values=[quality(rank(r,CONFIGS[window_best]),labels[r['qid']]) for r in rows]
        metrics['window']={'ndcg@10':mean(v[0] for v in window_values),'recall@10':mean(v[1] for v in window_values)}
        report[name]={'window_config':CONFIGS[window_best],'config':config,'trained_on':[n for n in BENCHMARKS if n!=name],'queries':len(rows),'metrics':metrics,'delta_ndcg_ci95':ci,
                      'improved_queries':int(np.sum(delta>1e-8)),'worsened_queries':int(np.sum(delta< -1e-8))}
        (OUT/(name+'-rankings.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rankings))
    macro=np.mean([means[n] for n in BENCHMARKS],axis=0);best=max(range(len(CONFIGS)),key=lambda j:(macro[j],-CONFIGS[j][1]))
    (OUT/'summary-with-window.json').write_text(json.dumps(report,indent=2)+'\n')
    (OUT/'fit-all-profile.json').write_text(json.dumps({'method':CONFIGS[best][0],'text_weight':CONFIGS[best][1],'depth':100,'warning':'Fit on all inspected benchmark datasets; deployment candidate only; not independently validated by the LODO table.'},indent=2)+'\n')
    lines=['# 分数融合优化：跨数据集留一验证','','BGE128固定；每轮只用其他5个数据集选择融合参数，目标数据集标签只用于评估。此前已查看过这些数据集，属于后验验证，不能称全新盲测。','',
           '| 数据集 | 向量nDCG@10 | 等权RRF | 优化nDCG@10 | 向量Recall@10 | 优化Recall@10 | 配置 | nDCG增益95%CI |',
           '|---|---:|---:|---:|---:|---:|---|---|']
    for n,r in report.items():
        m=r['metrics'];ci=r['delta_ndcg_ci95'];lines.append(f"| {n} | {m['vector']['ndcg@10']:.4f} | {m['equal_rrf']['ndcg@10']:.4f} | {m['optimized']['ndcg@10']:.4f} | {m['vector']['recall@10']:.2%} | {m['optimized']['recall@10']:.2%} | {r['config']} | [{ci[0]:+.4f},{ci[1]:+.4f}] |")
    lines+=['','六组等权平均：']
    for m in ('vector','equal_rrf','optimized'):lines.append(f"- {m}: nDCG={mean(r['metrics'][m]['ndcg@10'] for r in report.values()):.4f}, Recall={mean(r['metrics'][m]['recall@10'] for r in report.values()):.2%}")
    lines+=['','融合耗时仅含客户端候选评分与排序；不含BM25、ANN、网络和编码，不能当作数据库P95。','', '方法参考：[Bruch等，An Analysis of Fusion Functions for Hybrid Retrieval](https://arxiv.org/abs/2210.11934)。']
    (OUT/'summary-with-window.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)
    event(stage='complete')

if __name__=='__main__':main()
