"""Same-round quality and performance for native, sparse and hybrid retrieval.

All six held-out development query sets, complete query cycles, 1/16 clients,
three rounds, Top10 IDs. No retuning and no model inference in retrieval timing.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
from threading import Barrier
from time import perf_counter,time
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import numpy as np
import psycopg
import optimize_hybrid as opt
from budget_trial import split_queries,digest
from preserved_trial import configure
from hybrid_client import search,SearchOptions
from hybrid_client.impact import ImpactOptions,search_impact
from hybrid_client.preserved import PreservedOptions
from hybrid_client.preserved_optimized import search_preserved_optimized
from sift_concurrency import settings,write_json,now
from standard_metrics import quality

MODES=('native64','embedding100','exact_bm25','original_hybrid','previous_impact','optimized_hybrid')
LABELS={'native64':'VexDB 原生向量 ef64','embedding100':'纯 embedding ef100',
 'exact_bm25':'纯 BM25（精确/B-tree）','original_hybrid':'原始混合 Our Hybrid 1.12',
 'previous_impact':'旧 Impact fast','optimized_hybrid':'新优化混合（冻结配置+batch）'}
ORIGINAL=SearchOptions(top_k=10,vector_candidates=100,bm25_candidates=50,text_weight=.3)
NATIVE_SQL='''WITH a AS MATERIALIZED (
 SELECT doc_id,embedding <=> %(v)s::floatvector AS distance
 FROM vexdb_hybrid.docs ORDER BY embedding <=> %(v)s::floatvector LIMIT 11
) SELECT doc_id FROM a WHERE %(excluded)s::bigint IS NULL OR doc_id<>%(excluded)s
ORDER BY distance,doc_id LIMIT 10'''
BM25_SQL='''WITH b AS MATERIALIZED (
 SELECT * FROM vexdb_hybrid.bm25_search(%(terms)s::text[],11)
) SELECT doc_id FROM b WHERE %(excluded)s::bigint IS NULL OR doc_id<>%(excluded)s
ORDER BY bm25_score DESC,doc_id LIMIT 10'''


def execute(c,mode,q,excluded,new,old):
    if mode in ('native64','embedding100'):
        return [r[0] for r in c.execute(NATIVE_SQL,dict(v=q[2],excluded=excluded),prepare=True).fetchall()]
    if mode=='exact_bm25':
        return [r[0] for r in c.execute(BM25_SQL,dict(terms=q[1],excluded=excluded),prepare=True).fetchall()]
    if mode=='original_hybrid':
        return [h.doc_id for h in search(c,q[2],q[1],options=ORIGINAL,exclude_doc_id=excluded)]
    if mode=='previous_impact':
        return search_impact(c,q[2],q[1],options=ImpactOptions(**old['options']),exclude_doc_id=excluded)
    return search_preserved_optimized(c,q[2],q[1],options=PreservedOptions(**new),exclude_doc_id=excluded,scoring_path='batch')


def measure(cfg,name,qs,ids,labels,mode,clients,repeat,new,old):
    excluded={d:i+1 for i,d in enumerate(ids)}
    # Identical, shuffled full query cycles in every method. Each unique query
    # contributes once per round; do not duplicate only the easy prefix.
    order=np.random.default_rng(20261206+repeat).permutation(len(qs)).tolist()
    clock={};barrier=Barrier(clients,action=lambda:clock.update(start=perf_counter(),wall_start=time()))
    def work(worker):
        try:
            raw=[]
            with psycopg.connect(**cfg,dbname='vexdb_impact_'+name.replace('-','_')+'_20261203',autocommit=True,
                                 application_name=f'unified_{mode}_{worker}') as c:
                configure(c)
                ef=64 if mode=='native64' else old['ef'] if mode=='previous_impact' else 100
                c.execute("SELECT set_config('vexdb.ef_search',%s,false)",(str(ef),))
                # Four global warmups for serial; two per connection for 16.
                warm=4 if clients==1 else 2
                for i in range(warm):
                    q=qs[order[(worker+i*clients)%len(order)]]
                    execute(c,mode,q,excluded.get(q[0]),new,old)
                barrier.wait(timeout=180)
                for i in order[worker::clients]:
                    q=qs[i];start=perf_counter();found=execute(c,mode,q,excluded.get(q[0]),new,old);end=perf_counter()
                    raw.append({'qid':q[0],'ids':found,'latency_ms':(end-start)*1000})
                return perf_counter(),raw
        except BaseException:
            barrier.abort();raise
    with ThreadPoolExecutor(max_workers=clients) as pool:parts=list(pool.map(work,range(clients)))
    wall=max(t for t,_ in parts)-clock['start']
    assert abs((time()-clock['wall_start'])-wall)<2,'Wall/monotonic clock divergence'
    raw=[r for _,rows in parts for r in rows]
    assert len(raw)==len(qs) and {r['qid'] for r in raw}=={q[0] for q in qs}
    scores=[]
    for r in raw:
        assert len(r['ids'])==len(set(r['ids'])) and len(r['ids'])<=10
        assert excluded.get(r['qid']) not in r['ids']
        n,rec=quality([ids[d-1] for d in r['ids']],labels[r['qid']]);r.update({'ndcg@10':n,'recall@10':rec});scores.append((n,rec))
    return {'dataset':name,'mode':mode,'clients':clients,'repeat':repeat,'requests':len(raw),
        'wall_seconds':wall,'qps':len(raw)/wall,'p95_ms':float(np.percentile([r['latency_ms'] for r in raw],95)),
        'ndcg@10':float(np.mean([s[0] for s in scores])),'recall@10':float(np.mean([s[1] for s in scores])),'raw':raw}


def report(out,state):
    rows=[]
    for name,meta in state['datasets'].items():
        for clients in (1,16):
            for mode in MODES:
                runs=[r for r in state['runs'] if (r['dataset'],r['clients'],r['mode'])==(name,clients,mode)]
                if not runs:continue
                raw=[r for run in runs for r in json.loads((out/run['raw_file']).read_text())]
                unique={}
                for r in raw:
                    if r['qid'] in unique:assert unique[r['qid']]['ids']==r['ids'],(name,mode,'ranking changed between rounds')
                    unique[r['qid']]=r
                rows.append({'dataset':name,'clients':clients,'mode':mode,'label':LABELS[mode],'rounds':len(runs),
                    'queries':len(unique),'requests':len(raw),'qps':sum(r['requests'] for r in runs)/sum(r['wall_seconds'] for r in runs),
                    'p95_ms':float(np.percentile([r['latency_ms'] for r in raw],95)),
                    'ndcg@10':float(np.mean([r['ndcg@10'] for r in unique.values()])),
                    'recall@10':float(np.mean([r['recall@10'] for r in unique.values()])),
                    'qps_min':min(r['qps'] for r in runs),'qps_max':max(r['qps'] for r in runs)})
    state['aggregates']=rows;write_json(out/'summary.json',state)
    if rows:
        with (out/'comparison.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['# 六数据集统一质量与性能对照','',f'状态：{state["status"]}；阶段：{state["stage"]}。',
        '同一测试库、固定BGE128缓存、同一留出查询、Top10返回；所有域冻结既有校准配置，不重新调参。每方法每并发三轮完整查询循环；每轮每个查询一次，轮换方法顺序。每数据集25–150个查询，快路径单轮可能不足1秒，属于短测而非长稳饱和吞吐。',
        'QPS=三轮总请求/三轮总wall；P95合并原始请求。质量按唯一查询计算，不用重复次数加权。SQL、本机往返、结果映射均计时；分词和embedding推理均不计时。纯BM25确实执行同样三轮，并非从旧单次质量参考外推。',
        'VexDB原生ef64与纯embedding ef100均只运行原生向量SQL，区别是搜索预算。原始混合为1.12 balanced（ANN100、窗口BM25最多50、权重0.3）；旧Impact fast为12月4日冻结配置；新优化为12月6日冻结候选/权重+batch，不是等权交叉评分速度消融。',
        '纯BM25为本项目精确B-tree postings实现，不代表专用全文引擎。单路检索取11条以便排除自身后返回10；混合使用各自冻结候选预算。原生SQL按距离/doc_id，BM25按分数/doc_id确定同分排序。','']
    for clients in (1,16):
        lines += [f'## {clients} 客户端','', '| 数据集 | 方法 | nDCG@10 | Recall@10 | QPS | P95 ms | 轮数 |',
                  '|---|---|---:|---:|---:|---:|---:|']
        for r in rows:
            if r['clients']==clients:
                lines.append(f'| {r["dataset"]} | {r["label"]} | {r["ndcg@10"]:.5f} | {r["recall@10"]:.3%} | {r["qps"]:.1f} | {r["p95_ms"]:.2f} | {r["rounds"]}/3 |')
        lines.append('')
    lines+=['## 方法配置','', '```json',json.dumps({n:{'new':v['new'],'previous_impact':v['old']} for n,v in state['datasets'].items()},ensure_ascii=False,indent=2),'```']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--resume',action='store_true')
    args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    files=[Path(__file__),ROOT/'hybrid_client/preserved.py',ROOT/'hybrid_client/preserved_optimized.py',ROOT/'hybrid_client/impact.py',
        ROOT/'hybrid_client/search.py',ROOT/'hybrid_client/profiles.json',ROOT/'hybrid_client/sql/impact_search.sql']
    hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    if (out/'summary.json').exists():
        assert args.resume,'Use a new directory or --resume'
        state=json.loads((out/'summary.json').read_text());assert state['source_sha256']==hashes
        assert state['status']!='complete';state.update(status='running');state.setdefault('previous_errors',[]).append(state.pop('error',None))
    else:
        state={'status':'running','stage':'preparing','started':now(),'source_sha256':hashes,'datasets':{},'runs':[],
            'planned_runs':len(MODES)*6*2*3,'original_hybrid_options':asdict(ORIGINAL)}
        for f in files:
            target=out/'source'/f.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,target)
    cfg=settings();profiles=json.loads((ROOT/'diagnostics/results/preserved-20261206-v2/frozen-profiles.json').read_text())
    contexts=[]
    for name in opt.BENCHMARKS:
        ids,qs,labels,meta=opt.inputs(name);_,test=split_queries(qs);profile=profiles[name]
        assert digest(qs)==profile['query_sha256'] and digest(ids)==profile['corpus_ids_sha256']
        assert [q[0] for q in test]==profile['evaluation_qids']
        old=json.loads((ROOT/f'diagnostics/results/impact-trial-20261204-v2/{name}/calibration.json').read_text())['fast']
        state['datasets'][name]={'new':profile['options'],'old':old,'qids':[q[0] for q in test],'metadata':meta,'corpus_ids_sha256':digest(ids)}
        contexts.append((name,ids,test,labels,profile['options'],old));(out/name).mkdir(exist_ok=True)
    report(out,state)
    try:
        completed={(r['dataset'],r['clients'],r['repeat'],r['mode']) for r in state['runs']}
        for name,ids,qs,labels,new,old in contexts:
            for clients in (1,16):
                for repeat in range(3):
                    order=list(MODES);order=order[repeat:]+order[:repeat]
                    for mode in order:
                        if (name,clients,repeat,mode) in completed:continue
                        state['stage']=f'{name}:c{clients}:r{repeat}:{mode}';report(out,state)
                        run=measure(cfg,name,qs,ids,labels,mode,clients,repeat,new,old);raw=run.pop('raw')
                        raw_file=f'{name}/{mode}-c{clients}-r{repeat}.json';write_json(out/raw_file,raw)
                        state['runs'].append({**run,'raw_file':raw_file});report(out,state)
                        print(state['stage']+f' QPS={run["qps"]:.1f} nDCG={run["ndcg@10"]:.5f} Recall={run["recall@10"]:.3%}',flush=True)
        state.update(status='complete',stage='complete',finished=now());report(out,state)
    except BaseException as exc:
        state.update(status='failed',error=repr(exc));report(out,state);raise


if __name__=='__main__':main()
