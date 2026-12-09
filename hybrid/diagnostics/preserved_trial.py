"""Read-only, staged candidate-preservation ablation on frozen development data.

Calibrate all domains before evaluating any held-out labels. Keep ANN100/ef100
fixed, sweep lexical budgets, compare branch RRF and union-wide cross scoring.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict,replace
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
from threading import Barrier
from time import perf_counter
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import numpy as np
import psycopg
import optimize_hybrid as opt
from budget_trial import split_queries,digest
from sift_concurrency import settings,write_json,now
from standard_metrics import quality
from hybrid_client.preserved import PreservedOptions,inspect_preserved,search_preserved,statement,parameters
from hybrid_client.impact import ImpactOptions,search_impact

WEIGHTS=(.1,.3,.5,.7,.9)
CONFIGS={
 'exact_rrf100':PreservedOptions(),
 'impact_rrf100':PreservedOptions(lexical_source='impact'),
 'impact_cross100':PreservedOptions(lexical_source='impact',fusion='cross_rrf'),
 'impact_rrf50':PreservedOptions(lexical_source='impact',lexical_candidates=50),
 'impact_rrf20':PreservedOptions(lexical_source='impact',lexical_candidates=20),
}


def configure(c):
    opt.configure(c)
    c.execute('SET plan_cache_mode=force_generic_plan')
    c.execute('SET statement_timeout=60000')


def rank(rows,weight):
    def score(r):
        return ((1-weight)/(60+r[6]) if r[6] else 0)+(weight/(60+r[7]) if r[7] else 0)
    return [r[0] for r in sorted(rows,key=lambda r:(-score(r),r[0]))[:10]]


def branch(rows,index,rank_index):
    return [r[0] for r in sorted((r for r in rows if r[index]),key=lambda r:r[rank_index])]


def metrics(rankings,qs,ids,labels):
    return np.mean([quality([ids[d-1] for d in ranked],labels[q[0]]) for ranked,q in zip(rankings,qs,strict=True)],axis=0).tolist()


def measure_quality(data,qs,ids,labels):
    result={}
    exact=data['exact_rrf100']
    result['native100']=metrics([branch(r,3,6)[:10] for r in exact],qs,ids,labels)
    result['exact_bm25']=metrics([branch(r,4,7)[:10] for r in exact],qs,ids,labels)
    for mode,queries in data.items():
        for weight in WEIGHTS:
            result[f'{mode}:w{weight}']=metrics([rank(r,weight) for r in queries],qs,ids,labels)
    return result


def collect(cfg,ctx,qs,out,phase):
    name,ids,_,labels=ctx;data={mode:[] for mode in CONFIGS};raw=[];exclusions={d:i+1 for i,d in enumerate(ids)}
    with psycopg.connect(**cfg,dbname='vexdb_impact_'+name.replace('-','_')+'_20261203',autocommit=True) as c:
        configure(c)
        for i,q in enumerate(qs):
            # Rotate method order to limit warm-cache/order effects. This pass
            # fetches complete pools for diagnostics, NOT Top10 throughput.
            modes=list(CONFIGS);modes=modes[i%len(modes):]+modes[:i%len(modes)]
            pools={}
            for mode in modes:
                t=perf_counter();rows=inspect_preserved(c,q[2],q[1],options=CONFIGS[mode],exclude_doc_id=exclusions.get(q[0]));ms=(perf_counter()-t)*1000
                data[mode].append(rows);pools[mode]=rows
                raw.append({'qid':q[0],'mode':mode,'pool_fetch_ms':ms})
            ann={r[0] for r in pools['exact_rrf100'] if r[3]}
            for mode,rows in pools.items():
                assert {r[0] for r in rows if r[3]}==ann,(q[0],mode,'ANN pool changed')
                assert {r[0] for r in rows} >= ann
            assert {r[0] for r in pools['impact_rrf100']}=={r[0] for r in pools['impact_cross100']}
            if (i+1)%25==0:print(f'{phase} {name}: {i+1}/{len(qs)}',flush=True)
    path=out/name;path.mkdir(exist_ok=True)
    write_json(path/(phase+'-pools.json'),{'qids':[q[0] for q in qs],'pools':data,'timing':raw})
    return data


def pools_summary(data,qs,ids,labels):
    result={}
    for mode,rows_list in data.items():
        rows=[]
        for q,pool in zip(qs,rows_list,strict=True):
            positive={i+1 for i,d in enumerate(ids) if labels[q[0]].get(d,0)>0}
            ann={r[0] for r in pool if r[3]};lex={r[0] for r in pool if r[4]};union=ann|lex
            rows.append({'qid':q[0],'ann_recall':len(ann&positive)/len(positive),'lexical_recall':len(lex&positive)/len(positive),
                'union_recall':len(union&positive)/len(positive),'lexical_added_relevant':len((lex-ann)&positive),'pool_size':len(union)})
        result[mode]={'mean':{k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='qid'},'queries':rows}
    return result


def call(c,mode,q,excluded,selected,old):
    if mode=='native100':
        return [d for d, in c.execute('WITH a AS MATERIALIZED (SELECT doc_id,embedding <=> %(v)s::floatvector AS distance FROM vexdb_hybrid.docs ORDER BY embedding <=> %(v)s::floatvector LIMIT 101) SELECT doc_id FROM a WHERE %(excluded)s::bigint IS NULL OR doc_id<>%(excluded)s ORDER BY distance,doc_id LIMIT 10',dict(v=q[2],excluded=excluded),prepare=True).fetchall()]
    if mode=='previous_fast':return search_impact(c,q[2],q[1],options=ImpactOptions(**old['options']),exclude_doc_id=excluded)
    opts=PreservedOptions(**selected) if mode=='selected' else CONFIGS[mode]
    return search_preserved(c,q[2],q[1],options=opts,exclude_doc_id=excluded)


def throughput(cfg,ctx,qs,mode,clients,requests,selected,old):
    name,ids,_,labels=ctx;excluded={d:i+1 for i,d in enumerate(ids)};barrier=Barrier(clients)
    def worker(worker_id):
        records=[]
        with psycopg.connect(**cfg,dbname='vexdb_impact_'+name.replace('-','_')+'_20261203',autocommit=True) as c:
            configure(c)
            if mode=='previous_fast':c.execute("SELECT set_config('vexdb.ef_search',%s,false)",(str(old['ef']),))
            for q in qs[:8]:call(c,mode,q,excluded.get(q[0]),selected,old)
            barrier.wait(timeout=90);start=perf_counter()
            for i in range(worker_id,requests,clients):
                q=qs[i%len(qs)];t=perf_counter();found=call(c,mode,q,excluded.get(q[0]),selected,old);ms=(perf_counter()-t)*1000
                records.append({'qid':q[0],'ids':found,'latency_ms':ms})
            return perf_counter()-start,records
    with ThreadPoolExecutor(max_workers=clients) as pool:
        results=list(pool.map(worker,range(clients)))
    wall=max(r[0] for r in results);records=[x for _,rows in results for x in rows]
    return {'requests':len(records),'wall_seconds':wall,'qps':len(records)/wall,
        'p95_ms':float(np.percentile([r['latency_ms'] for r in records],95)),'raw':records}


def plans(cfg,ctx,qs,selected,out):
    name,ids,_,_=ctx;excluded={d:i+1 for i,d in enumerate(ids)};result={}
    with psycopg.connect(**cfg,dbname='vexdb_impact_'+name.replace('-','_')+'_20261203',autocommit=True) as c:
        configure(c)
        for mode,opts in {**CONFIGS,'selected':PreservedOptions(**selected)}.items():
            stages=[]
            for q in qs[:5]:
                sql=statement(opts)+'SELECT doc_id FROM fused ORDER BY score DESC,doc_id LIMIT 10'
                plan=c.execute('EXPLAIN (ANALYZE,BUFFERS,FORMAT JSON) '+sql,parameters(q[2],q[1],opts,excluded.get(q[0]))).fetchone()[0]
                def walk(node):
                    entries=[]
                    if node.get('Subplan Name','').startswith('CTE '):
                        entries.append({k:node.get(k) for k in ('Subplan Name','Actual Total Time','Actual Loops','Actual Rows','Shared Hit Blocks','Shared Read Blocks')})
                    for child in node.get('Plans',[]):entries+=walk(child)
                    return entries
                stages.append({'qid':q[0],'execution_ms':plan[0]['Execution Time'],'cte_nodes':walk(plan[0]['Plan']),'plan':plan})
            result[mode]=stages
    write_json(out/name/'stage-plans.json',{'note':'Instrumented server times include child work; do not add CTE times. Not throughput samples.','modes':result})


def report(out,state):
    write_json(out/'summary.json',state)
    lines=['# 保留基线候选的混合检索工程优化','',f'状态：{state["status"]}；阶段：{state["stage"]}。',
        '固定已有BGE缓存、分词和语料。开发集qid哈希分半；所有域先校准并冻结，再评估。ANN100/ef100保持不变；精确BM25或impact独立召回。RRF保留原分支排名；cross在同一并集上补齐两路分数。',
        '质量与候选池诊断各查询一次，池抓取延迟不是Top10延迟；性能另跑Top10单/16客户端三轮。排除分词和embedding推理，不能声称端到端线上收益。',
        '精确BM25使用现有B-tree路径，只作质量锚点。近似impact参数不等同于精确BM25。所有失败保留并中止，不跳过困难查询。','',
        '| 数据集 | 方法 | nDCG@10 | Recall@10 |','|---|---|---:|---:|']
    for name,v in state.get('evaluation',{}).items():
        for mode,metrics_ in v['quality'].items():
            lines.append(f'| {name} | {mode} | {metrics_[0]:.5f} | {metrics_[1]:.3%} |')
    lines+=['','性能：三轮合并原始请求计算P95，QPS=总请求数/三轮总wall；闭环、含本机往返与映射。','',
        '| 数据集 | 并发 | 方法 | 轮数 | QPS | P95 ms |','|---|---:|---|---:|---:|---:|']
    keys=sorted({(r['dataset'],r['clients'],r['mode']) for r in state['runs']})
    for name,clients,mode in keys:
        runs=[r for r in state['runs'] if (r['dataset'],r['clients'],r['mode'])==(name,clients,mode)]
        raw=[x for r in runs for x in json.loads((out/r['raw_file']).read_text())]
        qps=sum(r['requests'] for r in runs)/sum(r['wall_seconds'] for r in runs)
        p95=np.percentile([x['latency_ms'] for x in raw],95)
        lines.append(f'| {name} | {clients} | {mode} | {len(runs)}/3 | {qps:.1f} | {p95:.2f} |')
    (out/'summary.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--datasets',nargs='+',default=list(opt.BENCHMARKS));p.add_argument('--requests',type=int,default=512)
    p.add_argument('--reuse-calibration',type=Path)
    args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=settings();state={'status':'running','stage':'calibration','started':now(),'profiles':{},'evaluation':{},'runs':[], 'requests_per_round':args.requests}
    files=[Path(__file__),ROOT/'hybrid_client/preserved.py',ROOT/'hybrid_client/impact.py',ROOT/'hybrid_client/sql/impact_search.sql']
    state['source_sha256']={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    for f in files:
        target=out/'source'/f.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,target)
    previous=None
    if args.reuse_calibration:
        previous=json.loads((args.reuse_calibration/'summary.json').read_text())
        assert not previous['evaluation'], 'Only pre-evaluation calibration may be reused'
        for key,value in state['source_sha256'].items():
            if key!='diagnostics/preserved_trial.py':
                assert previous['source_sha256'][key]==value, 'Retrieval code changed'
        state['calibration_reused_from']=str(args.reuse_calibration.resolve())
    report(out,state)
    try:
        contexts=[]
        for name in args.datasets:
            ids,qs,labels,meta=opt.inputs(name);ctx=(name,ids,qs,labels);contexts.append(ctx)
            cal,test=split_queries(qs)
            if previous and name in previous['profiles']:
                profile=previous['profiles'][name]
                assert profile['query_sha256']==digest(qs) and profile['corpus_ids_sha256']==digest(ids)
                assert profile['calibration_qids']==[q[0] for q in cal] and profile['evaluation_qids']==[q[0] for q in test]
                (out/name).mkdir(exist_ok=True)
                shutil.copyfile(args.reuse_calibration/name/'calibration-pools.json',out/name/'calibration-pools.json')
                state['profiles'][name]=profile;report(out,state)
                continue
            data=collect(cfg,ctx,cal,out,'calibration');scores=measure_quality(data,cal,ids,labels)
            ref=np.maximum(scores['native100'],scores['exact_bm25'])
            # Budget optimization only uses approximate configs; exact retrieval
            # remains the quality anchor, not a disguised cheap default.
            eligible=[k for k,v in scores.items() if k.startswith('impact_') and all(np.array(v)>=ref-1e-12)]
            costs={mode:float(np.median([r['pool_fetch_ms'] for r in json.loads((out/name/'calibration-pools.json').read_text())['timing'] if r['mode']==mode])) for mode in CONFIGS}
            if eligible:key=min(eligible,key=lambda k:(costs[k.split(':')[0]],-scores[k][0]))
            else:key=max((k for k in scores if k.startswith('impact_')),key=lambda k:(scores[k][0],scores[k][1],-costs[k.split(':')[0]]))
            mode,weight=key.split(':w');selected=replace(CONFIGS[mode],text_weight=float(weight))
            state['profiles'][name]={'options':asdict(selected),'selected_key':key,'eligible_count':len(eligible),
                'calibration_quality':scores,'calibration_qids':[q[0] for q in cal],'evaluation_qids':[q[0] for q in test],
                'corpus_ids_sha256':digest(ids),'query_sha256':digest(qs),'metadata':meta,
                'selection':'lowest measured pool-fetch median among configs meeting both baselines; otherwise highest quality, marked ineligible'}
            report(out,state)
        write_json(out/'frozen-profiles.json',state['profiles'])
        for ctx in contexts:
            name,ids,qs,labels=ctx;_,test=split_queries(qs);state['stage']='evaluation:'+name;report(out,state)
            data=collect(cfg,ctx,test,out,'evaluation');scores=measure_quality(data,test,ids,labels)
            selected=state['profiles'][name]['options'];key=state['profiles'][name]['selected_key']
            keep={k:v for k,v in scores.items() if k in ('native100','exact_bm25') or k.endswith(':w0.5') or k==key}
            keep['selected']=scores[key]
            state['evaluation'][name]={'quality':keep,'selected_quality_pass':all(np.array(scores[key])>=np.maximum(scores['native100'],scores['exact_bm25'])-1e-12)}
            write_json(out/name/'pool-diagnostics.json',pools_summary(data,test,ids,labels));report(out,state)
            plans(cfg,ctx,test,selected,out)
        for ctx in contexts:
            name,ids,qs,labels=ctx;_,test=split_queries(qs);selected=state['profiles'][name]['options']
            old=json.loads((ROOT/f'diagnostics/results/impact-trial-20261204-v2/{name}/calibration.json').read_text())['fast']
            modes=['native100','previous_fast','impact_rrf100','impact_cross100','selected']
            for clients in (1,16):
                for repeat in range(3):
                    order=modes[repeat:]+modes[:repeat]
                    for mode in order:
                        state['stage']=f'timing:{name}:{clients}:{repeat}:{mode}';report(out,state)
                        run=throughput(cfg,ctx,test,mode,clients,args.requests,selected,old)
                        raw=run.pop('raw');raw_file=f'{name}/{mode}-c{clients}-r{repeat}.json';write_json(out/raw_file,raw)
                        # Verify timed output matches expected quality path, excluding old mode which has its own published diagnostics.
                        if mode!='previous_fast':
                            cached=json.loads((out/name/'evaluation-pools.json').read_text())['pools']
                            if mode=='native100':expected={q[0]:branch(rows,3,6)[:10] for q,rows in zip(test,cached['exact_rrf100'],strict=True)}
                            else:
                                config=state['profiles'][name]['selected_key'].split(':')[0] if mode=='selected' else mode
                                w=selected['text_weight'] if mode=='selected' else .5
                                expected={q[0]:rank(rows,w) for q,rows in zip(test,cached[config],strict=True)}
                            assert all(r['ids']==expected[r['qid']] for r in raw),'Timed IDs differ from quality evaluation'
                        state['runs'].append({'dataset':name,'clients':clients,'repeat':repeat,'mode':mode,'raw_file':raw_file,**run});report(out,state)
                        print(state['stage']+f' qps={run["qps"]:.1f}',flush=True)
        state.update(status='complete',stage='complete',finished=now());report(out,state)
    except BaseException as exc:
        state.update(status='failed',error=repr(exc));report(out,state);raise


if __name__=='__main__':main()
