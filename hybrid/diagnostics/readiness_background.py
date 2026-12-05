"""Fair native baseline, open-arrival load, sustained reads and isolated writes."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import sys
from threading import Barrier,BoundedSemaphore,Event,Lock,Thread,local
from time import perf_counter,sleep

ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import numpy as np
import psycopg
from psycopg import sql
import optimize_hybrid as opt
import compare_hybrid_throughput as bench
from sift_concurrency import settings,event,now,write_json,command

MODES=('native_minimal','our_hybrid','sql100','sql50','sql20')


def executor(ids):
    old=opt.executor(ids)
    def execute(c,mode,q,docids):
        if mode!='native_minimal':return old(c,mode,q,docids)
        qid,terms,vector=q
        found=c.execute('SELECT doc_id FROM vexdb_hybrid.docs '
            'ORDER BY embedding <=> %s::floatvector LIMIT 101',(vector,),prepare=True).fetchall()
        return [docids[d-1] for d, in found if docids[d-1]!=qid][:100]
    return execute


def report(out,state):
    write_json(out/'summary.json',state)
    lines=['# 工程准入验证（不自动判定工业级）','',
        '精简原生向量基线仅返回ID、仅绑定一次向量；混合使用同一BGE128、ANN100、权重0.7/0.3。所有性能计时排除embedding和分词。','',
        '开放到达负载固定发送速率，最多16执行线程、64个在途请求；饱和时拒绝计入失败，不静默丢弃。延迟从计划到达时刻计算，包含调度排队；P99不只是数据库服务时间。持续测试为每方法30分钟，不替代更长时间生产验证。','',
        f"状态：{state['status']}；阶段：{state['stage']}；更新：{now()}。",'',
        '| 语料/规模 | 方法 | 类型 | 目标QPS | 完成QPS | P95 ms | P99 ms | 失败/拒绝 |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for r in state['loads']:
        lines.append(f"| {r['dataset']} | {r['mode']} | {r['kind']} | {r['offered_qps']} | {r['completed_qps']:.1f} | {r['p95_ms']:.2f} | {r['p99_ms']:.2f} | {r['errors']}/{r['rejected']} |")
    lines+=['','精简基线三轮对照见fair-summary.md；并发写入仅作用于专用副本，测试后核对文档数、总长度和全部DF统计。', '',
        '本轮扩大到10万篇真实Quora文本；百万篇英文文本尚无同口径本地语料与完整embedding，明确留作待验证，不复制文档伪造规模。不执行服务重启或崩溃注入。没有业务SLO，结果只报告观测值，不生成“工业级合格”结论。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')


def fair_report(out,state):
    rows=[]
    for name in opt.BENCHMARKS:
        for clients in (1,16):
            for mode in MODES:
                runs=[r for r in state['fair_runs'] if (r['dataset'],r['clients'],r['mode'])==(name,clients,mode)]
                if not runs:continue
                times=[]
                for r in runs:
                    with np.load(out/'fair'/name/f"{mode}-clients{clients}-repeat{r['repeat']}.npz") as f:times.append(f['latency_ms'])
                rows.append({'dataset':name,'clients':clients,'mode':mode,'repeats':len(runs),
                    'qps':sum(r['requests'] for r in runs)/sum(r['wall_seconds'] for r in runs),
                    'p95_ms':float(np.percentile(np.concatenate(times),95)),
                    'p99_ms':float(np.percentile(np.concatenate(times),99)),
                    **{k:float(np.mean([r[k] for r in runs])) for k in ('ndcg@10','recall@10','recall@100')}})
    state['fair_aggregates']=rows
    lines=['# 精简原生基线与实际混合同轮对照','','native_minimal仅返回ID并绑定一次向量；其余固定参数与上一轮相同，1/16并发、3轮。','',
        '| 数据集 | 并发 | 方法 | 轮数 | QPS | P95 ms | P99 ms | nDCG@10 | Recall@10 |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['dataset']} | {r['clients']} | {r['mode']} | {r['repeats']} | {r['qps']:.1f} | {r['p95_ms']:.2f} | {r['p99_ms']:.2f} | {r['ndcg@10']:.4f} | {r['recall@10']:.2%} |")
    (out/'fair-summary.md').write_text('\n'.join(lines)+'\n')


def clone(config,source,target):
    with psycopg.connect(**config,dbname='postgres',autocommit=True) as c:
        if not c.execute('SELECT 1 FROM pg_database WHERE datname=%s',(target,)).fetchone():
            c.execute(sql.SQL('CREATE DATABASE {} WITH TEMPLATE {} STRATEGY FILE_COPY').format(sql.Identifier(target),sql.Identifier(source)))


def writer(config,db,doc_id,stop,errors,stats):
    try:
        with psycopg.connect(**config,dbname=db,autocommit=True) as c:
            c.execute('SET statement_timeout=10000')
            while not stop.is_set():
                try:
                    c.execute("INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding) SELECT %s,content,tokens,embedding FROM vexdb_hybrid.docs WHERE doc_id=1",(doc_id,))
                    c.execute("UPDATE vexdb_hybrid.docs SET tokens=array_append(tokens,'readinessmarker') WHERE doc_id=%s",(doc_id,))
                    c.execute('DELETE FROM vexdb_hybrid.docs WHERE doc_id=%s',(doc_id,))
                    stats['committed_cycles']+=1
                except Exception as exc:
                    errors.append({'error':type(exc).__name__,'sqlstate':getattr(exc,'sqlstate',None)})
                    break
                stop.wait(.5)
    except Exception as exc:errors.append({'error':type(exc).__name__})
    finally:
        with psycopg.connect(**config,dbname=db,autocommit=True) as c:
            c.execute('SET statement_timeout=10000')
            c.execute('DELETE FROM vexdb_hybrid.docs WHERE doc_id=%s',(doc_id,))


def audit(config,db,expected):
    with psycopg.connect(**config,dbname=db) as c:
        c.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
        row=c.execute('SELECT (SELECT n FROM vexdb_hybrid.bm25_corpus_stats),'
            '(SELECT total_len FROM vexdb_hybrid.bm25_corpus_stats),count(*),coalesce(sum(doc_len),0) FROM vexdb_hybrid.docs').fetchone()
        mismatches=c.execute('SELECT count(*) FROM vexdb_hybrid.bm25_term_stats s FULL JOIN '
            '(SELECT term,count(*) AS df FROM vexdb_hybrid.postings GROUP BY term) p USING(term) WHERE s.df IS DISTINCT FROM p.df').fetchone()[0]
    result={'documents':row[2],'expected_documents':expected,'counts_and_lengths_match':row[:2]==row[2:],
            'df_mismatches':mismatches,'passed':row[2]==expected and row[:2]==row[2:] and mismatches==0}
    return result


def load(config,db,name,mode,ids,prepared,out,rate,seconds,kind,with_writer=False):
    execute=executor(ids);tls=local();connections=[];lock=Lock();slots=BoundedSemaphore(64)
    values=[];errors=[];rejected=0;stop=Event();writer_errors=[];writer_stats={'committed_cycles':0}
    def init():
        tls.c=psycopg.connect(**config,dbname=db,autocommit=True)
        opt.configure(tls.c)
        with lock:connections.append(tls.c)
    def task(i,due):
        try:
            execute(tls.c,mode,prepared[i%len(prepared)],ids)
            end=perf_counter()
            with lock:values.append((end,(end-due)*1000))
        except Exception as exc:
            with lock:errors.append({'error':type(exc).__name__,'sqlstate':getattr(exc,'sqlstate',None)})
        finally:slots.release()
    writer_thread=None
    try:
        with ThreadPoolExecutor(max_workers=16,initializer=init) as pool:
            gate=Barrier(16)
            def warm():
                execute(tls.c,mode,prepared[0],ids);gate.wait(timeout=120)
            futures=[pool.submit(warm) for _ in range(16)]
            for f in futures:f.result()
            if with_writer:
                writer_thread=Thread(target=writer,args=(config,db,len(ids),stop,writer_errors,writer_stats),daemon=True)
                writer_thread.start()
            start=perf_counter();deadline=start+seconds;last=start
            for i in range(int(rate*seconds)):
                due=start+i/rate;delay=due-perf_counter()
                if delay>0:sleep(delay)
                if slots.acquire(blocking=False):pool.submit(task,i,due)
                else:rejected+=1
                if perf_counter()-last>=60:
                    with lock:n=len(values);e=len(errors)
                    event(out,stage='load_progress',dataset=name,mode=mode,kind=kind,elapsed_seconds=round(perf_counter()-start),completed=n,errors=e,rejected=rejected)
                    last=perf_counter()
        stop.set()
        if writer_thread:writer_thread.join(timeout=30)
        elapsed=perf_counter()-start
    finally:
        stop.set()
        if writer_thread:writer_thread.join(timeout=30)
        for c in connections:c.close()
    latencies=[v for end,v in values];completed=sum(end<=deadline for end,_ in values)
    row={'dataset':name,'database':db,'mode':mode,'kind':kind,'duration_seconds':seconds,'offered_qps':rate,
        'offered':int(rate*seconds),'completed_in_window':completed,'completed_total':len(values),
        'completed_qps':completed/seconds,'drain_inclusive_seconds':elapsed,'errors':len(errors),'rejected':rejected,
        'failure_fraction':(len(errors)+rejected)/int(rate*seconds),
        'p95_ms':float(np.percentile(latencies,95)) if latencies else 0.,
        'p99_ms':float(np.percentile(latencies,99)) if latencies else 0.,
        'writer_errors':writer_errors,'writer_stats':writer_stats,
        'latency_scope':'successful accepted requests, measured from scheduled arrival; rejections/errors reported separately',
        'error_examples':errors[:10]}
    assert len(values)+len(errors)+rejected==int(rate*seconds)
    target=out/'loads';target.mkdir(exist_ok=True)
    stem=f'{name}-{mode}-{kind}-{rate}'
    np.savez_compressed(target/(stem+'.npz'),latency_ms=latencies)
    write_json(target/(stem+'.json'),row)
    if with_writer and (writer_errors or writer_stats['committed_cycles']==0):
        raise RuntimeError('Concurrent writer failed; see persisted load result')
    return row


def smoke(config,out):
    ids,prepared,labels,meta=opt.inputs('quora');execute=executor(ids)
    with psycopg.connect(**config,dbname='vexdb_bge_score_quora',autocommit=True) as c:
        opt.configure(c)
        for q in prepared[:10]:
            assert execute(c,'native_minimal',q,ids)==bench.call(c,'native_vector',q,ids)
    return load(config,'vexdb_bge_score_quora','quora20k','sql50',ids,prepared,out,20,5,'smoke')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true')
    args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'summary.json').exists():raise FileExistsError('Use fresh output directory')
    (out/'runner.pid').write_text(str(os.getpid())+'\n');config=settings()
    state={'status':'running','stage':'preflight','started':now(),'fair_runs':[],'loads':[],
        'slo':'not specified; report observations, no industrial-grade pass claim',
        'environment':command('docker','stats','--no-stream','--format','{{.Name}} {{.CPUPerc}} {{.MemUsage}}')}
    report(out,state)
    try:
        state['loads'].append(smoke(config,out));report(out,state)
        state['stage']='write_preflight';report(out,state)
        ids,prepared,labels,meta=opt.inputs('quora')
        preflight_db='vexdb_admit_quora20k_20261202'
        clone(config,'vexdb_bge_score_quora',preflight_db)
        state['loads'].append(load(config,preflight_db,'quora20k','sql50',ids+['__readiness_writer__'],prepared,out,20,5,'write_smoke',True))
        check=audit(config,preflight_db,len(ids));state['write_preflight']=check
        if not check['passed']:raise RuntimeError('Write preflight statistics audit failed')
        report(out,state)
        if args.smoke:
            state.update(status='complete',stage='smoke_complete');report(out,state);return
        state['stage']='fair_baseline';report(out,state)
        for name in opt.BENCHMARKS:
            ids,prepared,labels,meta=opt.inputs(name);execute=executor(ids);db='vexdb_bge_score_'+name.replace('-','_')
            target=out/'fair'/name;target.mkdir(parents=True,exist_ok=True)
            with psycopg.connect(**config,dbname=db,autocommit=True) as c:
                opt.configure(c)
                for q in prepared:
                    if execute(c,'native_minimal',q,ids)!=bench.call(c,'native_vector',q,ids):
                        raise RuntimeError(f'{name}: minimal native SQL changed ranking')
            for rep in range(3):
                for clients in ((1,16) if rep%2==0 else (16,1)):
                    offset=(rep+(clients==16))%len(MODES)
                    for mode in MODES[offset:]+MODES[:offset]:
                        event(out,stage='fair_measuring',dataset=name,mode=mode,clients=clients,repeat=rep)
                        r=bench.measure(config,db,mode,prepared,ids,labels,clients,rep,target,2048,call_fn=execute)
                        r['dataset']=name;state['fair_runs'].append(r);fair_report(out,state);report(out,state)
        state['stage']='scale100k';report(out,state)
        # Separate process releases model/GPU memory before throughput tests.
        import subprocess
        subprocess.run([sys.executable,str(Path(__file__).with_name('readiness_scale.py')),'--output',str(out/'scale100k')],check=True)
        contexts=[]
        ids,prepared,labels,meta=opt.inputs('quora')
        db='vexdb_admit_quora20k_20261202';clone(config,'vexdb_bge_score_quora',db)
        contexts.append(('quora20k',db,ids,prepared))
        scale=json.loads((out/'scale100k/context.json').read_text())
        contexts.append(('quora100k',scale['database'],scale['ids'],[tuple(q) for q in scale['prepared']]))
        for name,db,ids,prepared in contexts:
            # Finite open-arrival sweep, followed by 30-minute sustained reads.
            for mode in ('native_minimal','our_hybrid','sql50','sql20'):
                for rate in (100,500,1500):
                    state['stage']=f'open_load:{name}:{mode}:{rate}';report(out,state)
                    state['loads'].append(load(config,db,name,mode,ids,prepared,out,rate,60,'open'))
                    report(out,state)
            for mode in ('native_minimal','our_hybrid','sql50','sql20'):
                state['stage']=f'soak:{name}:{mode}';report(out,state)
                state['loads'].append(load(config,db,name,mode,ids,prepared,out,200,1800,'soak30min'));report(out,state)
            for mode in ('native_minimal','sql50','sql20'):
                state['stage']=f'concurrent_write:{name}:{mode}';report(out,state)
                # Reserved ID N+1 has a known mapping, and is removed by writer.
                state['loads'].append(load(config,db,name,mode,ids+['__readiness_writer__'],prepared,out,200,120,'read_write',True))
                check=audit(config,db,len(ids));write_json(out/'loads'/f'{name}-{mode}-stats-audit.json',check)
                if not check['passed']:raise RuntimeError('Corpus statistics inconsistent after writes')
                report(out,state)
        state.update(status='complete',stage='complete',finished=now());report(out,state)
    except BaseException as exc:
        state.update(status='failed',error=str(exc));report(out,state);event(out,stage='failed',error=str(exc));raise


if __name__=='__main__':main()
