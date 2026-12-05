"""Profile then compare native, two-SQL hybrid, and single-SQL 100/50/20."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import numpy as np
import psycopg
from beir_benchmark import BENCHMARKS,load_dataset,tokenize
from sift_concurrency import settings,event,now,write_json,command
from hybrid_client.fusion import fuse
from hybrid_client.window_sql import scored_window,STATEMENTS
import compare_hybrid_throughput as baseline

MODES=('native_vector','our_hybrid','sql100','sql50','sql20')


def configure(c):
    for s in ('SET jit=off','SET plan_cache_mode=force_custom_plan','SET vexdb.ef_search=100',
              'SET max_parallel_workers_per_gather=0','SET enable_seqscan=off',
              'SET statement_timeout=60000','SET default_transaction_read_only=on'):
        c.execute(s)


def inputs(name):
    docs,queries,labels,meta=load_dataset(name,20000,300)
    base=ROOT/'diagnostics/results'/('diagnostic-v1' if name in ('nfcorpus','arguana') else 'diagnostic-bge128-v1')/name/'vectors'
    vectors=np.load(base/'bge-queries128.npy',mmap_mode='r')
    prepared=[(qid,sorted(set(tokenize(text))),json.dumps(vec.tolist()))
              for (qid,text),vec in zip(queries,vectors,strict=True)]
    return [d['docid'] for d in docs],prepared,labels,meta


def executor(docids):
    exclusions={doc:i+1 for i,doc in enumerate(docids)}
    def call(c,mode,query,ids):
        if mode in ('native_vector','our_hybrid'):
            return baseline.call(c,mode,query,ids)
        qid,terms,vec=query
        rows=scored_window(c,vec,terms,int(mode[3:]),exclusions.get(qid))
        # Resolve exact-score ties by the same external BEIR ID as baseline.
        # SQL already computes scores; this does not recompute fusion.
        return [ids[d-1] for d,score in sorted(rows,key=lambda r:(-r[1],ids[r[0]-1]))]
    return call


def profile(config,name,ids,prepared,out):
    raw=[];db='vexdb_bge_score_'+name.replace('-','_')
    with psycopg.connect(**config,dbname=db,autocommit=True) as c:
        configure(c)
        for query in prepared[:5]:baseline.call(c,'our_hybrid',query,ids)
        chosen=np.random.default_rng(20261201).permutation(len(prepared))[:30]
        for i in chosen:
            qid,terms,vec=prepared[i]
            a=perf_counter()
            found=c.execute('SELECT doc_id,1.-(embedding <=> %s::floatvector) FROM vexdb_hybrid.docs '
                'ORDER BY embedding <=> %s::floatvector LIMIT 101',(vec,vec),prepare=True).fetchall()
            b=perf_counter()
            found=[(d,s) for d,s in found if ids[d-1]!=qid][:100]
            dense=[ids[d-1] for d,s in found]
            params=(terms,[d for d,s in found])
            statement=baseline.SQL['forward' if len(terms)>=24 else 'point']
            d=perf_counter()
            bm=dict(c.execute(statement,params,prepare=True).fetchall())
            e=perf_counter()
            fuse(dense,[],{ids[d-1]:s for d,s in found},{ids[d-1]:float(bm.get(d,0.)) for d,s in found},
                 method='window_cc',text_weight=.3,top_k=100)
            f=perf_counter()
            raw.append({'qid':qid,'unique_terms':len(terms),'vector_sql_ms':(b-a)*1000,
                'client_prepare_ms':(d-b)*1000,'bm25_sql_ms':(e-d)*1000,
                'client_fusion_ms':(f-e)*1000,'total_ms':(f-a)*1000})
        # Server execution with instrumentation is diagnostic, not a QPS sample.
        qid,terms,vec=prepared[int(chosen[0])]
        found=c.execute('SELECT doc_id FROM vexdb_hybrid.docs ORDER BY embedding <=> %s::floatvector LIMIT 101',(vec,)).fetchall()
        candidates=[d for d, in found if ids[d-1]!=qid][:100]
        plans={}
        for label,statement,params in [
            ('vector','SELECT doc_id FROM vexdb_hybrid.docs ORDER BY embedding <=> %s::floatvector LIMIT 101',(vec,)),
            ('bm25',baseline.SQL['forward' if len(terms)>=24 else 'point'],(terms,candidates))]:
            plans[label]=c.execute('EXPLAIN (ANALYZE,BUFFERS,FORMAT JSON) '+statement,params).fetchone()[0]
    keys=('vector_sql_ms','client_prepare_ms','bm25_sql_ms','client_fusion_ms','total_ms')
    means={k:float(np.mean([r[k] for r in raw])) for k in keys}
    summary={'dataset':name,'requests':len(raw),'mean_ms':means,
        'p95_ms':{k:float(np.percentile([r[k] for r in raw],95)) for k in keys},
        'mean_share':{k:means[k]/means['total_ms'] for k in keys[:-1]},
        'note':'SQL stages include driver, localhost transport, server and fetching. Not isolated server CPU time. Stage P95 values must not be added.'}
    write_json(out/name/'profile.json',{'summary':summary,'raw':raw,'server_explain':plans})
    return summary


def validate(config,name,ids,prepared,out,call):
    checks=[];excluded={doc:i+1 for i,doc in enumerate(ids)}
    with psycopg.connect(**config,dbname='vexdb_bge_score_'+name.replace('-','_'),autocommit=True) as c:
        configure(c)
        for i,query in enumerate(prepared):
            reference=call(c,'our_hybrid',query,ids)
            full=call(c,'sql100',query,ids)
            if reference!=full:
                write_json(out/name/'parity_failure.json',{'qid':query[0],'baseline':reference,'sql100':full})
                raise RuntimeError(f'{name}: merged100 ranking differs from current hybrid; see parity_failure.json')
            for mode in ('sql50','sql20'):
                ranked=call(c,mode,query,ids)
                if set(ranked)!=set(reference):raise RuntimeError('Reduced BM25 depth changed ANN100 candidate set')
            checks.append(query[0])
        plans={}
        for mode in ('sql100','sql50','sql20'):
            qid,terms,vec=prepared[0]
            plan=c.execute('EXPLAIN (ANALYZE,BUFFERS,FORMAT JSON) '+STATEMENTS['forward' if len(terms)>=24 else 'point'],
                dict(vector=vec,terms=terms,depth=int(mode[3:]),exclude=excluded.get(qid))).fetchone()[0]
            def native_scan(node):
                return (node.get('Node Type')=='Index Scan' and node.get('Index Name')=='docs_embedding_idx') or any(native_scan(n) for n in node.get('Plans',[]))
            if not native_scan(plan[0]['Plan']):raise RuntimeError('Merged SQL did not use native vector graph index')
            plans[mode]=plan
    write_json(out/name/'validation.json',{'full100_exact_rank_parity_queries':len(checks),
        'reduced_depth_preserves_ann100':True,'merged_server_explain':plans})
    return len(checks)


def summarize(out,result):
    aggregates=[]
    for name in BENCHMARKS:
        for clients in (1,16):
            for mode in MODES:
                runs=[r for r in result['runs'] if (r['dataset'],r['clients'],r['mode'])==(name,clients,mode)]
                if not runs:continue
                times=[]
                for r in runs:
                    with np.load(out/name/f"{mode}-clients{clients}-repeat{r['repeat']}.npz") as f:times.append(f['latency_ms'])
                aggregates.append({'dataset':name,'clients':clients,'mode':mode,'repeats':len(runs),
                    'qps':sum(r['requests'] for r in runs)/sum(r['wall_seconds'] for r in runs),
                    'p95_ms':float(np.percentile(np.concatenate(times),95)),
                    **{k:float(np.mean([r[k] for r in runs])) for k in ('ndcg@10','recall@10','recall@100')}})
    result['aggregates']=aggregates;write_json(out/'summary.json',result)
    lines=['# 混合检索耗时拆分与单SQL优化对照','',
        '同一BEIR固定子集、BGE128向量、ANN100候选、ef_search=100；单/16并发、3轮。每配置至少2048次计时请求，完整查询循环等权重复。方法顺序按轮次轮换，均包含客户端处理与SQL往返，不含分词和embedding。', '',
        'native_vector：原生向量；our_hybrid：当前两SQL+客户端融合；sql100/50/20：一次SQL完成ANN100与BM25补分和融合，只对向量前100/50/20条补分，其余候选BM25记零，归一化向量范围仍为ANN100。权重固定0.7/0.3，不依测试标签调参。所有路径均输出100条供Recall@100评估。', '',
        'sql100上线前验证与当前混合逐查询排名完全相同；20/50候选方案允许排序变化，只比较质量-吞吐权衡，不保证优于原方案。客户端仅保留与原BEIR ID一致的同分排序，不再计算融合分数。原默认实现未替换。', '',
        '| 数据集 | 并发 | 方法 | 轮数 | QPS | P95 ms | nDCG@10 | Recall@10 | Recall@100 |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for a in aggregates:
        lines.append(f"| {a['dataset']} | {a['clients']} | {a['mode']} | {a['repeats']} | {a['qps']:.1f} | {a['p95_ms']:.2f} | {a['ndcg@10']:.4f} | {a['recall@10']:.2%} | {a['recall@100']:.2%} |")
    lines+=['',f"状态：{result['status']}；阶段：{result.get('stage')}；更新时间：{now()}。",'','耗时定位见profile.md；每数据集profile.json保留原始阶段计时及EXPLAIN，validation.json保留合并SQL执行计划和一致性验证。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    lines=['# 当前混合路径的阶段耗时（30个固定随机查询）','',
        'SQL阶段包含数据库执行、传输与驱动，不能据此把全部时间归因于服务器CPU。EXPLAIN仅作辅助诊断；吞吐测试不启用分段计时。','',
        '| 数据集 | 向量SQL均值 ms | BM25 SQL均值 ms | 客户端准备均值 ms | 客户端融合均值 ms | 总均值 ms | BM25阶段占比 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for p in result['profiles']:
        m=p['mean_ms'];lines.append(f"| {p['dataset']} | {m['vector_sql_ms']:.3f} | {m['bm25_sql_ms']:.3f} | {m['client_prepare_ms']:.3f} | {m['client_fusion_ms']:.3f} | {m['total_ms']:.3f} | {p['mean_share']['bm25_sql_ms']:.1%} |")
    (out/'profile.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'summary.json').exists():raise FileExistsError('Use a fresh result directory')
    (out/'runner.pid').write_text(str(os.getpid())+'\n')
    config=settings();result={'status':'running','stage':'profiling','started':now(),'runs':[],
        'profiles':[],'validation':{},'metadata':{},'protocol':{'methods':list(MODES),'minimum_requests':2048,
        'clients':[1,16],'repeats':3,'warmup':64,'ef_search':100,'ann_candidates':100,'lexical_depths':[100,50,20],
        'weights':{'vector':.7,'bm25':.3},'enable_seqscan':False,'parameter_selection':'fixed in advance, no qrels tuning'},
        'starting_load':command('docker','stats','--no-stream','--format','{{.Name}} {{.CPUPerc}} {{.MemUsage}}')}
    summarize(out,result)
    try:
        # Diagnose all datasets before spending time on the throughput sweep.
        for name in BENCHMARKS:
            (out/name).mkdir(exist_ok=True);ids,prepared,labels,meta=inputs(name)
            result['metadata'][name]={'unique_queries':len(prepared),'documents':len(ids),'source':meta}
            event(out,stage='profiling',dataset=name)
            result['profiles'].append(profile(config,name,ids,prepared,out));summarize(out,result)
        result['stage']='validation';summarize(out,result)
        for name in BENCHMARKS:
            ids,prepared,labels,meta=inputs(name);execute=executor(ids)
            event(out,stage='validating',dataset=name)
            result['validation'][name]=validate(config,name,ids,prepared,out,execute);summarize(out,result)
        result['stage']='benchmarking';summarize(out,result)
        for name in BENCHMARKS:
            ids,prepared,labels,meta=inputs(name);execute=executor(ids)
            db='vexdb_bge_score_'+name.replace('-','_')
            for repeat in range(3):
                for clients in ((1,16) if repeat%2==0 else (16,1)):
                    offset=(repeat+(clients==16))%len(MODES)
                    order=MODES[offset:]+MODES[:offset]
                    if repeat%2:order=order[::-1]
                    for mode in order:
                        event(out,stage='measuring',dataset=name,mode=mode,clients=clients,repeat=repeat)
                        run=baseline.measure(config,db,mode,prepared,ids,labels,clients,repeat,out/name,2048,call_fn=execute)
                        run['dataset']=name;result['runs'].append(run);summarize(out,result)
                        event(out,stage='run_complete',**{k:v for k,v in run.items() if k!='plan'})
        result.update(status='complete',stage='complete',finished=now());summarize(out,result)
        event(out,stage='complete',runs=len(result['runs']))
    except BaseException as exc:
        result.update(status='failed',error=str(exc));summarize(out,result)
        event(out,stage='failed',error=str(exc));raise


if __name__=='__main__':main()
