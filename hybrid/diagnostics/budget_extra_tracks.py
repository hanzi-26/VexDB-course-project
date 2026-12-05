"""Serial supplementary MIRACL and vector-only tracks, plus one final report."""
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
from time import perf_counter,time
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks'),str(ROOT/'diagnostics')]
import numpy as np
import psycopg
from psycopg import sql
import budget_trial as trial
import readiness_background as base
import evaluate as miracl
import vector_benchmark as vb
from sift_concurrency import settings,write_json,now


def report(out,state,main_dir):
    write_json(out/'summary.json',state)
    main=json.loads((main_dir/'summary.json').read_text()) if (main_dir/'summary.json').exists() else {}
    lines=['# 全部本地数据集同轮对照总览','',
        f'英文主任务：{main.get("status","pending")}；补充任务：{state["status"]}；补充阶段：{state["stage"]}。','',
        '各轨道内部原生/扩展串行交替同轮比较；轨道之间模型、维度和相关性定义不同，禁止将所有QPS直接平均。已下载数据均列入：六个BEIR子集、Quora100k、MIRACL10k/100k、SIFT1M、DBpedia100k、Catalog20k。','',
        '英文文本使用BGE-base-en-v1.5/128tokens/768维；中文MIRACL沿用已有Xenova/bge-small-zh-v1.5/256tokens/int8/512维和jieba分词，不改模型生成新优势。文本组按qid哈希分半校准与留出评估，全部返回Top10。',
        'SIFT/DBpedia/Catalog复用已下载向量及精确Top10真值，不含BM25和语义qrels；nDCG不适用。本地新扩展在这些输入上仅回退原生向量，不能宣称是BM25算法加速。','',
        '| 数据集 | 并发 | 方法 | 完成轮数 | QPS | P95 ms | nDCG@10 | Recall@10 |',
        '|---|---:|---|---:|---:|---:|---:|---:|']
    for r in main.get('aggregates',[])+state.get('text_aggregates',[])+state.get('vector_aggregates',[]):
        ndcg=f'{r["ndcg@10"]:.5f}' if r.get('ndcg@10') is not None else '不适用'
        lines.append(f'| {r["dataset"]} | {r["clients"]} | {r["mode"]} | {r["rounds"]}/3 | {r["qps"]:.1f} | {r["p95_ms"]:.2f} | {ndcg} | {r["recall@10"]:.3%} |')
    lines+=['','英文预算选择和四指标门槛见英文任务summary.md；中文配置见本目录frozen-profiles.json。性能优势要求至少QPS+5%、P95-5%且质量观测不降；与native100、native64及校准原生都列出，不挑单个有利配置。',
        '文本Recall分母为所有标注相关文档，向量Recall分母为精确近邻10个点。正文质量与规模组分别看，中文不混入英文六领域宏平均。公开数据曾参与开发，本轮留出不等于独立业务盲测。',
        '若任一轨道失败会保留错误及未完成状态，不跳过失败后声称所有数据集完成。正式1.12默认配置不自动升级。']
    (out/'all-datasets.md').write_text('\n'.join(lines)+'\n')
    write_json(out/'all-datasets.json',{'updated':now(),'english_status':main.get('status'),
        'extra_status':state['status'],'english':main,'extras':state})


def vector_measure(cfg,db,queries,truth,operator,clients,repeat,target,mode):
    statement=f'SELECT id FROM vectors ORDER BY embedding {operator} %s::floatvector LIMIT 10'
    order=np.random.default_rng(20261203+repeat).permutation(len(queries))
    timed_indices=np.tile(order,max(1,(2048+len(order)-1)//len(order)))
    clocks={};gate=Barrier(clients,action=lambda:clocks.update(start=perf_counter(),wall=time()))
    def worker(n):
        try:
            with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
                trial.opt.configure(c);c.execute('SET plan_cache_mode=force_generic_plan')
                if n==0:
                    plan=[r[0] for r in c.execute('EXPLAIN (COSTS OFF) '+statement,(queries[0],))]
                    assert any('Index Scan using vectors_graph' in r for r in plan),plan
                for i in np.resize(order,64)[n::clients]:c.execute(statement,(queries[i],),prepare=True).fetchall()
                gate.wait(timeout=180);rows=[];lat=[];indices=[]
                for i in timed_indices[n::clients]:
                    start=perf_counter();ranked=c.execute(statement,(queries[i],),prepare=True).fetchall()
                    lat.append((perf_counter()-start)*1000);rows.append([r[0] for r in ranked]);indices.append(int(i))
                return indices,rows,lat,perf_counter()
        except BaseException:gate.abort();raise
    with ThreadPoolExecutor(max_workers=clients) as pool:
        parts=[f.result() for f in [pool.submit(worker,n) for n in range(clients)]]
    duration=max(p[3] for p in parts)-clocks['start']
    if abs(time()-clocks['wall']-duration)>2:raise RuntimeError('Sleep/clock divergence invalidated vector track')
    predictions=np.empty((len(queries),10),dtype=np.int64);latencies=[];seen=[];rankings={}
    for indices,rows,lat,_ in parts:
        for i,row in zip(indices,rows,strict=True):
            if i in rankings:assert rankings[i]==row,'Unstable repeated vector ranking'
            rankings[i]=row;predictions[i]=row
        latencies.extend(lat);seen.extend(indices)
    assert sorted(seen)==sorted(timed_indices.tolist())
    assert all(len(set(row))==10 for row in predictions)
    hits=[len(set(row)&set(expected)) for row,expected in zip(predictions,truth,strict=True)]
    np.savez_compressed(target/f'{mode}-clients{clients}-repeat{repeat}.npz',predictions=predictions,latency_ms=latencies,query_index=seen,hits=hits)
    return {'mode':mode,'clients':clients,'repeat':repeat,'requests':len(timed_indices),'wall_seconds':duration,
        'qps':len(timed_indices)/duration,'p95_ms':float(np.percentile(latencies,95)),
        'recall@10':float(np.mean(hits)/10),'ndcg@10':None,'metric':'exact nearest-neighbor overlap, not text relevance'}


def aggregate_vectors(out,state):
    result=[]
    for name in ('sift','dbpedia','catalog'):
        for clients in (1,16):
            for mode in ('original12','extension112_vector_fallback'):
                rows=[r for r in state['vector_runs'] if (r['dataset'],r['clients'],r['mode'])==(name,clients,mode)]
                if not rows:continue
                lat=np.concatenate([np.load(out/name/f'{mode}-clients{clients}-repeat{r["repeat"]}.npz')['latency_ms'] for r in rows])
                result.append({'dataset':name,'clients':clients,'mode':mode,'rounds':len(rows),
                    'qps':sum(r['requests'] for r in rows)/sum(r['wall_seconds'] for r in rows),
                    'p95_ms':float(np.percentile(lat,95)),'ndcg@10':None,
                    'recall@10':float(np.mean([r['recall@10'] for r in rows]))})
    state['vector_aggregates']=result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--main-output',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    out=args.output.resolve();main_dir=args.main_output.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Use a fresh supplementary output')
    state={'status':'waiting','stage':'waiting_for_runner_lock','profiles':{},'runs':[],'vector_runs':[],
           'started':now(),'planned_text_runs':60,'planned_vector_runs':36}
    (out/'runner.pid').write_text(str(os.getpid())+'\n');report(out,state,main_dir)
    lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    state.update(status='running',stage='preparing_miracl');report(out,state,main_dir);cfg=settings()
    try:
        contexts=[]
        for subset in ('10k','100k'):
            name='miracl-'+subset;target=out/name;target.mkdir(exist_ok=True)
            previous=json.loads((ROOT/f'benchmarks/results/miracl-{subset}-dev/summary.json').read_text())
            docs,queries,labels,hashes=miracl.load_inputs(ROOT/'benchmarks/miracl-zh',subset,'dev')
            key=miracl.digest([hashes['topics.miracl-v1.0-zh-dev.tsv'],previous['model']])
            vectors=np.load(ROOT/f'benchmarks/.cache/queries-{key}.npy',mmap_mode='r')
            ids=[d['docid'] for d in docs]
            prepared=[(qid,sorted(set(miracl.tokens(text))),json.dumps(vec.tolist())) for (qid,text),vec in zip(queries,vectors,strict=True) if labels[qid]]
            db='vexdb_budget_miracl_'+subset;base.clone(cfg,previous['database'],db)
            with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
                if c.execute("SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'").fetchone()[0]!='1.12':
                    c.execute("ALTER EXTENSION vexdb_lite UPDATE TO '1.12'")
                assert c.execute('SELECT count(*) FROM vexdb_hybrid.docs').fetchone()[0]==len(ids)
                for i in (0,len(ids)//2,len(ids)-1):
                    content,vector=c.execute('SELECT content,embedding::text FROM vexdb_hybrid.docs WHERE doc_id=%s',(i+1,)).fetchone()
                    assert content==miracl.text_for_doc(docs[i]) and len(json.loads(vector))==vectors.shape[1]
            context=(name,db,ids,prepared,labels,{'model':previous['model'],'data_sha256':hashes,'language':'zh'})
            contexts.append(context);state['profiles'][name]=trial.calibrate(cfg,context,out,state);report(out,state,main_dir)
        frozen={name:{key:profile[key] for key in ('selected','native_calibrated','calibration_fingerprint','evaluation_fingerprint','corpus_id_fingerprint')}
                for name,profile in state['profiles'].items()}
        write_json(out/'frozen-profiles.json',{'sha256':trial.digest(frozen),'frozen_at':now(),'profiles':frozen})
        for name,db,ids,queries,labels,meta in contexts:
            _,test=trial.split_queries(queries);profile=state['profiles'][name];exclude={d:i+1 for i,d in enumerate(ids)}
            mapped={'native100':{'kind':'native','ef_search':100},'native64':{'kind':'native','ef_search':64},
                    'native_calibrated':profile['native_calibrated'],'budget_selected':profile['selected']}
            def configure(c,mode):trial.setup(c,mapped.get(mode,{'ef_search':100}))
            def call(c,mode,q,docids):
                if mode=='current112':
                    return [docids[h.doc_id-1] for h in trial.search(c,q[2],q[1],options=trial.SearchOptions(top_k=10),exclude_doc_id=exclude.get(q[0]))]
                return trial.execute(c,mapped[mode],q,docids,exclude)
            for repeat in range(3):
                for clients in ((1,16) if repeat%2==0 else (16,1)):
                    offset=(repeat+(clients==16))%5
                    for mode in trial.MODES[offset:]+trial.MODES[:offset]:
                        state['stage']=f'{name}:{mode}:{clients}:{repeat+1}';report(out,state,main_dir)
                        r=trial.bench.measure(cfg,db,mode,test,ids,labels,clients,repeat,out/name,2048,call_fn=call,setup_fn=configure,returned_k=10)
                        r['dataset']=name;state['runs'].append(r)
                        state['text_aggregates']=trial.aggregates(out,state);report(out,state,main_dir)
        trial.paired_quality(out,state)
        for name in ('sift','dbpedia','catalog'):
            target=out/name;target.mkdir(exist_ok=True);state['stage']='preparing_vector:'+name;report(out,state,main_dir)
            source='vexdb_bench_'+name+'_12';db='vexdb_budget_vector_'+name
            base.clone(cfg,source,db)
            with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
                if c.execute("SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'").fetchone()[0]!='1.12':
                    c.execute("ALTER EXTENSION vexdb_lite UPDATE TO '1.12'")
            vectors,queries,truth,metric=vb.inputs(name)
            literals=[json.dumps(q.tolist(),separators=(',',':')) for q in queries]
            state.setdefault('vector_inventory',{})[name]={'documents':len(vectors),'dimensions':vectors.shape[1],
                'queries':len(queries),'metric':metric,'ef_search':100,'hybrid_used':False}
            with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
                assert c.execute('SELECT count(*) FROM vectors').fetchone()[0]==len(vectors)
                for i in (0,len(vectors)-1):
                    stored=json.loads(c.execute('SELECT embedding::text FROM vectors WHERE id=%s',(i,)).fetchone()[0])
                    assert np.allclose(stored,vectors[i],atol=1e-6)
            for repeat in range(3):
                for clients in ((1,16) if repeat%2==0 else (16,1)):
                    modes=('original12','extension112_vector_fallback')
                    if (repeat+(clients==16))%2:modes=modes[::-1]
                    for mode in modes:
                        state['stage']=f'{name}:{mode}:{clients}:{repeat+1}';report(out,state,main_dir)
                        r=vector_measure(cfg,source if mode=='original12' else db,literals,truth,
                            '<->' if metric=='l2' else '<=>',clients,repeat,target,mode)
                        r['dataset']=name;state['vector_runs'].append(r);aggregate_vectors(out,state);report(out,state,main_dir)
            parity=[]
            for repeat in range(3):
                for clients in (1,16):
                    a=np.load(target/f'original12-clients{clients}-repeat{repeat}.npz')['predictions']
                    b=np.load(target/f'extension112_vector_fallback-clients{clients}-repeat{repeat}.npz')['predictions']
                    parity.append({'clients':clients,'repeat':repeat,'identical_top10':bool(np.array_equal(a,b))})
            write_json(target/'parity.json',parity)
        main_state=json.loads((main_dir/'summary.json').read_text())
        state.update(status='complete' if main_state['status']=='complete' else 'complete_main_failed',stage='complete',finished=now())
        report(out,state,main_dir)
    except BaseException as exc:
        state.update(status='failed',error=repr(exc));report(out,state,main_dir);raise


if __name__=='__main__':main()
