"""Actual native vector SQL versus BM25-scored hybrid, on frozen BEIR data."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import sys
from threading import Barrier
from time import perf_counter,time

ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import numpy as np
import psycopg
from beir_benchmark import BENCHMARKS,load_dataset,tokenize
from standard_metrics import quality
from sift_concurrency import settings,event,now,write_json,command
from hybrid_client.fusion import fuse

SQL={k:(ROOT/'tests'/f).read_text() for k,f in
     [('point','window_score.sql'),('forward','window_score_forward.sql')]}
MODES=('native_vector','our_hybrid')


def call(c,mode,prepared,docids):
    qid,terms,vec=prepared
    found=c.execute('SELECT doc_id,1.-(embedding <=> %s::floatvector) '
        'FROM vexdb_hybrid.docs ORDER BY embedding <=> %s::floatvector LIMIT 101',
        (vec,vec),prepare=True).fetchall()
    found=[(d,s) for d,s in found if docids[d-1]!=qid][:100]
    dense=[docids[d-1] for d,s in found]
    if mode=='native_vector':
        return dense
    bm=dict(c.execute(SQL['forward' if len(terms)>=24 else 'point'],
                      (terms,[d for d,s in found]),prepare=True).fetchall())
    return fuse(dense,[],{docids[d-1]:s for d,s in found},
                {docids[d-1]:float(bm.get(d,0.)) for d,s in found},
                method='window_cc',text_weight=.3,top_k=100)


def measure(config,db,mode,prepared,docids,labels,clients,repeat,target,minimum,call_fn=None,
            setup_fn=None,returned_k=100):
    execute=call_fn or call
    # Whole query cycles give every query equal weight, including in load runs.
    order=np.random.default_rng(20261201+repeat).permutation(len(prepared))
    indices=np.tile(order,max(1,(minimum+len(order)-1)//len(order)))
    clocks={};gate=Barrier(clients,action=lambda:clocks.update(start=perf_counter(),wall_start=time()))
    def worker(n):
        try:
            with psycopg.connect(**config,dbname=db,autocommit=True,
                    application_name=f'actual_hybrid_{mode}_{n}') as c:
                for statement in ('SET jit=off','SET plan_cache_mode=force_custom_plan',
                    'SET vexdb.ef_search=100','SET max_parallel_workers_per_gather=0','SET enable_seqscan=off',
                    'SET statement_timeout=60000','SET default_transaction_read_only=on'):
                    c.execute(statement)
                if setup_fn is not None:setup_fn(c,mode)
                if n==0:
                    vec=prepared[0][2]
                    plan=[r[0] for r in c.execute('EXPLAIN (COSTS OFF) SELECT doc_id FROM vexdb_hybrid.docs ORDER BY embedding <=> %s::floatvector LIMIT %s',(vec,returned_k+1))]
                    if not any('Index Scan' in line for line in plan):
                        raise RuntimeError('Expected native ANN index scan; optimizer chose another path')
                    clocks['plan']=plan
                for i in np.resize(order,64)[n::clients]:
                    execute(c,mode,prepared[i],docids)
                gate.wait(timeout=180)
                seen={};times=[];requests=[]
                for i in indices[n::clients]:
                    start=perf_counter();ranked=execute(c,mode,prepared[i],docids)
                    times.append((perf_counter()-start)*1000)
                    requests.append(int(i))
                    if int(i) not in seen:seen[int(i)]=ranked
                return seen,times,requests,perf_counter()
        except BaseException:
            gate.abort();raise
    with ThreadPoolExecutor(max_workers=clients) as pool:
        parts=[f.result() for f in [pool.submit(worker,n) for n in range(clients)]]
    seconds=max(p[3] for p in parts)-clocks['start']
    # On macOS sleep may advance wall time but not the monotonic timer.
    if abs((time()-clocks['wall_start'])-seconds)>2:
        raise RuntimeError('Invalid timing: wall/monotonic divergence (sleep or clock change)')
    seen={};latencies=[];requests=[]
    for ranks,times,ids,_ in parts:
        for i,ranked in ranks.items():
            if i in seen and seen[i]!=ranked:
                raise RuntimeError('Inconsistent rankings across clients')
            seen[i]=ranked
        latencies.extend(times);requests.extend(ids)
    if set(seen)!=set(range(len(prepared))) or len(requests)!=len(indices):
        raise RuntimeError('Missing benchmark queries')
    metrics=[];ranking_rows=[]
    for i in range(len(prepared)):
        qid=prepared[i][0];ranked=seen[i]
        n,r=quality(ranked,labels[qid]);positive={d for d,rel in labels[qid].items() if rel>0}
        metrics.append({'ndcg@10':n,'recall@10':r,
            f'recall@{returned_k}':len(set(ranked)&positive)/len(positive)})
        ranking_rows.append({'qid':qid,'ranked':ranked,**metrics[-1]})
    stem=f'{mode}-clients{clients}-repeat{repeat}'
    np.savez_compressed(target/(stem+'.npz'),latency_ms=latencies,query_index=requests)
    (target/(stem+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in ranking_rows))
    return {'mode':mode,'clients':clients,'repeat':repeat,'requests':len(requests),
        'wall_seconds':seconds,'qps':len(requests)/seconds,
        'p95_ms':float(np.percentile(latencies,95)),
        **{k:float(np.mean([m[k] for m in metrics])) for k in metrics[0]},'plan':clocks['plan']}


def summarize(out,result):
    aggregates=[]
    for name in BENCHMARKS:
        for clients in (1,16):
            for mode in MODES:
                runs=[r for r in result['runs'] if (r['dataset'],r['clients'],r['mode'])==(name,clients,mode)]
                if not runs:continue
                times=[]
                for r in runs:
                    with np.load(out/name/f"{mode}-clients{clients}-repeat{r['repeat']}.npz") as f:
                        times.append(f['latency_ms'])
                aggregates.append({'dataset':name,'clients':clients,'mode':mode,'repeats':len(runs),
                    'qps':sum(r['requests'] for r in runs)/sum(r['wall_seconds'] for r in runs),
                    'p95_ms':float(np.percentile(np.concatenate(times),95)),
                    **{k:float(np.mean([r[k] for r in runs])) for k in ('ndcg@10','recall@10','recall@100')}})
    result['aggregates']=aggregates;write_json(out/'summary.json',result)
    lines=['# VexDB原生向量检索与我们的实际混合检索对照','',
        '原生组仅执行VexDB向量ANN SQL；混合组实际执行相同ANN、100候选内BM25补分以及0.7向量+0.3关键词分数融合。两组均取100候选并评估前10；混合不增加独立关键词候选。','',
        '相同数据库、BGE-base-en-v1.5 128-token固定向量缓存、原生索引ef_search=100和查询集。六个既有BEIR固定子集；每配置至少2048次请求，使用完整查询循环使每条查询等权；1/16个客户端、3轮，轮换方法先后顺序。预热64次，指标计算在计时结束后。','',
        '计时含SQL、取回100个ID/向量分数、客户端融合和本机传输；不含分词、embedding推理、连接建立及预热。单查询最多ANN一次和BM25补分一次，混合的两次SQL往返完整计时。原生组使用相同扩展库中的原生向量路径，不执行我们的关键词或融合代码；不是商业版fulltext混合检索对照。','',
        '| 数据集 | 并发 | 方法 | 轮数 | QPS | nDCG@10 | Recall@10 | Recall@100 | P95 ms |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for a in aggregates:
        label='VexDB原生向量' if a['mode']=='native_vector' else '我们的实际混合'
        lines.append(f"| {a['dataset']} | {a['clients']} | {label} | {a['repeats']} | {a['qps']:.1f} | {a['ndcg@10']:.4f} | {a['recall@10']:.2%} | {a['recall@100']:.2%} | {a['p95_ms']:.2f} |")
    lines+=['',f"状态：{result['status']}；更新：{now()}。",'','SIFT只有向量，没有文本，不能做此BM25对照。此前SIFT 1.2与1.11比较都是纯向量回归检查，本报告才实际执行混合检索。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'summary.json').exists():raise FileExistsError('Use a fresh output folder')
    (out/'runner.pid').write_text(str(os.getpid())+'\n')
    result={'status':'running','started':now(),'runs':[],'metadata':{},
        'protocol':{'minimum_requests':2048,'repeats':3,'clients':[1,16],'enable_seqscan':False,
            'native_vector':'VexDB ANN100 only','our_hybrid':'ANN100 + actual BM25 window rescoring + normalized CC text0.3',
            'query_embedding':'frozen BGE-base-en-v1.5 max128tokens 768D',
            'measurement':'retrieval+SQL+localhost transport+client fusion; excludes embedding and tokenization'},
        'starting_load':command('docker','stats','--no-stream','--format','{{.Name}} {{.CPUPerc}} {{.MemUsage}}')}
    summarize(out,result);config=settings()
    try:
        for name in BENCHMARKS:
            target=out/name;target.mkdir(exist_ok=True)
            event(out,stage='preparing',dataset=name)
            docs,queries,labels,meta=load_dataset(name,20000,300)
            base=ROOT/'diagnostics/results'/('diagnostic-v1' if name in ('nfcorpus','arguana') else 'diagnostic-bge128-v1')/name/'vectors'
            vectors=np.load(base/'bge-queries128.npy',mmap_mode='r')
            prepared=[(qid,sorted(set(tokenize(text))),json.dumps(vec.tolist())) for (qid,text),vec in zip(queries,vectors,strict=True)]
            docids=[d['docid'] for d in docs];db='vexdb_bge_score_'+name.replace('-','_')
            with psycopg.connect(**config,dbname=db,autocommit=True) as c:
                count=c.execute('SELECT count(*) FROM vexdb_hybrid.docs').fetchone()[0]
                if count!=len(docs):raise ValueError('Corpus mismatch')
                meta['extension']=c.execute("SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'").fetchone()[0]
            result['metadata'][name]={'dataset':meta,'unique_queries':len(prepared),'database':db}
            for repeat in range(3):
                for clients in ((1,16) if repeat%2==0 else (16,1)):
                    modes=MODES if (repeat+(clients==16))%2==0 else MODES[::-1]
                    for mode in modes:
                        event(out,stage='measuring',dataset=name,mode=mode,clients=clients,repeat=repeat)
                        run=measure(config,db,mode,prepared,docids,labels,clients,repeat,target,2048)
                        run['dataset']=name;result['runs'].append(run);summarize(out,result)
                        event(out,stage='run_complete',**{k:v for k,v in run.items() if k!='plan'})
        result.update(status='complete',finished=now());summarize(out,result)
        event(out,stage='complete',runs=len(result['runs']))
    except BaseException as exc:
        result.update(status='failed',error=str(exc));summarize(out,result)
        event(out,stage='failed',error=str(exc));raise


if __name__=='__main__':main()
