"""Prove score-reuse equivalence, then benchmark equivalent query plans."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import fcntl
import hashlib
import json
from pathlib import Path
import sys
from threading import Barrier
from time import perf_counter
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import numpy as np
import psycopg
import optimize_hybrid as opt
from budget_trial import split_queries
from preserved_trial import configure
from hybrid_client.preserved import PreservedOptions,search_preserved,inspect_preserved,parameters
from hybrid_client.preserved_optimized import search_preserved_optimized,inspect_preserved_optimized,optimized_statement
from sift_concurrency import settings,write_json,now


def retrieve(c,q,excluded,options,path):
    if path=='original':return search_preserved(c,q[2],q[1],options=options,exclude_doc_id=excluded)
    return search_preserved_optimized(c,q[2],q[1],options=options,exclude_doc_id=excluded,scoring_path=path)


def assert_equivalent(a,b):
    assert len(a)==len(b)
    for x,y in zip(a,b,strict=True):
        assert x[0]==y[0] and x[3:]==y[3:],(x,y)
        assert all((u is None and v is None) or (u is not None and v is not None and abs(u-v)<1e-10) for u,v in zip(x[1:3],y[1:3],strict=True)),(x,y)


def benchmark(cfg,db,qs,excluded,options,path,clients,requests):
    barrier=Barrier(clients)
    def work(worker):
        rows=[]
        with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
            configure(c)
            for q in qs[:8]:retrieve(c,q,excluded.get(q[0]),options,path)
            barrier.wait(timeout=90);start=perf_counter()
            for i in range(worker,requests,clients):
                q=qs[i%len(qs)];t=perf_counter();ids=retrieve(c,q,excluded.get(q[0]),options,path)
                rows.append({'qid':q[0],'ids':ids,'latency_ms':(perf_counter()-t)*1000})
            return perf_counter()-start,rows
    with ThreadPoolExecutor(max_workers=clients) as pool:runs=list(pool.map(work,range(clients)))
    rows=[r for _,rs in runs for r in rs];wall=max(t for t,_ in runs)
    return {'wall_seconds':wall,'qps':len(rows)/wall,'requests':len(rows),'raw':rows}


def report(out,state):
    write_json(out/'summary.json',state)
    lines=['# 相同质量的交叉评分执行优化','',f'状态：{state["status"]}；阶段：{state["stage"]}。',
        '固定ANN100与impact100并集、权重0.5、ef100；复用已有完整词法BM25，只补算向量独有候选的BM25。point逐词点查；batch按候选doc_id数组读取覆盖索引。',
        '逐查询核对整个候选池、分数、排名与原实现相同。仅按校准查询选择执行路径，留出结果不用于选路径。性能返回Top10、三轮单/16客户端、每轮512请求，不含模型推理。','',
        '| 数据集 | 并发 | 路径 | 轮数 | QPS | P95 ms |','|---|---:|---|---:|---:|---:|']
    for name,clients,path in sorted({(r['dataset'],r['clients'],r['path']) for r in state['runs']}):
        runs=[r for r in state['runs'] if (r['dataset'],r['clients'],r['path'])==(name,clients,path)]
        raw=[r for v in runs for r in json.loads((out/v['raw_file']).read_text())]
        qps=sum(r['requests'] for r in runs)/sum(r['wall_seconds'] for r in runs)
        p95=np.percentile([r['latency_ms'] for r in raw],95)
        lines.append(f'| {name} | {clients} | {path} | {len(runs)}/3 | {qps:.1f} | {p95:.2f} |')
    (out/'summary.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=settings();options=PreservedOptions(lexical_source='impact',fusion='cross_rrf')
    state={'status':'running','stage':'calibration','started':now(),'options':asdict(options),'profiles':{},'runs':[]}
    files=[Path(__file__),ROOT/'hybrid_client/preserved.py',ROOT/'hybrid_client/preserved_optimized.py']
    state['source_sha256']={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    for f in files:
        dest=out/'source'/f.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(f.read_bytes())
    report(out,state)
    try:
        contexts=[]
        for name in opt.BENCHMARKS:
            ids,qs,_,_=opt.inputs(name);cal,test=split_queries(qs);excluded={d:i+1 for i,d in enumerate(ids)}
            db='vexdb_impact_'+name.replace('-','_')+'_20261203';contexts.append((name,db,test,excluded))
            samples={path:[] for path in ('original','point','batch')}
            with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
                configure(c)
                for i,q in enumerate(cal[:32]):
                    base=inspect_preserved(c,q[2],q[1],options=options,exclude_doc_id=excluded.get(q[0]))
                    for path in ('point','batch'):
                        actual=inspect_preserved_optimized(c,q[2],q[1],options=options,exclude_doc_id=excluded.get(q[0]),scoring_path=path)
                        assert_equivalent(base,actual)
                    paths=list(samples);paths=paths[i%3:]+paths[:i%3]
                    for _ in range(3):
                        for path in paths:
                            t=perf_counter();retrieve(c,q,excluded.get(q[0]),options,path);samples[path].append((perf_counter()-t)*1000)
            medians={k:float(np.median(v)) for k,v in samples.items()}
            chosen=min(medians,key=medians.get)
            state['profiles'][name]={'scoring_path':chosen,'calibration_median_ms':medians,'calibration_raw_ms':samples,'calibration_qids':[q[0] for q in cal[:32]],'evaluation_qids':[q[0] for q in test]}
            report(out,state);print('calibrated '+name+' '+chosen,flush=True)
        write_json(out/'frozen-profiles.json',state['profiles'])
        for name,db,qs,excluded in contexts:
            state['stage']='equivalence:'+name;report(out,state);reference={}
            with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
                configure(c)
                for q in qs:
                    base=inspect_preserved(c,q[2],q[1],options=options,exclude_doc_id=excluded.get(q[0]));reference[q[0]]=[r[0] for r in base[:10]]
                    for path in ('point','batch'):
                        actual=inspect_preserved_optimized(c,q[2],q[1],options=options,exclude_doc_id=excluded.get(q[0]),scoring_path=path);assert_equivalent(base,actual)
                q=qs[0]
                for path in ('point','batch'):
                    plan=c.execute('EXPLAIN (ANALYZE,BUFFERS,FORMAT JSON) '+optimized_statement(options,path)+'SELECT doc_id FROM fused ORDER BY score DESC,doc_id LIMIT 10',
                        parameters(q[2],q[1],options,excluded.get(q[0]))).fetchone()[0]
                    dest=out/name;dest.mkdir(exist_ok=True);write_json(dest/('explain-'+path+'.json'),plan)
            state['profiles'][name]['verified_queries']=len(qs)
            for clients in (1,16):
                for repeat in range(3):
                    paths=['original','point','batch'];paths=paths[repeat:]+paths[:repeat]
                    for path in paths:
                        state['stage']=f'timing:{name}:{clients}:{repeat}:{path}';report(out,state)
                        run=benchmark(cfg,db,qs,excluded,options,path,clients,512);raw=run.pop('raw')
                        assert all(r['ids']==reference[r['qid']] for r in raw)
                        file=f'{name}/{path}-c{clients}-r{repeat}.json';write_json(out/file,raw)
                        state['runs'].append({'dataset':name,'clients':clients,'path':path,'repeat':repeat,'raw_file':file,**run});report(out,state)
                        print(state['stage']+f' qps={run["qps"]:.1f}',flush=True)
        state.update(status='complete',stage='complete',finished=now());report(out,state)
    except BaseException as exc:
        state.update(status='failed',error=repr(exc));report(out,state);raise


if __name__=='__main__':main()
