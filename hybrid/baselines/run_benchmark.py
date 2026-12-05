"""Serial, reproducible BM25+dense comparisons on the same local BEIR subsets."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BENCH=ROOT/'benchmarks'
sys.path.insert(0,str(BENCH))
import numpy as np
from beir_benchmark import BENCHMARKS, SEED, load_dataset, tokenize
from evaluate import digest
from standard_metrics import quality
from adapters import create

ENGINES=('qdrant','pgtext','paradedb','milvus','weaviate','elasticsearch','vexdb')
COMPOSE=['docker','compose','-f',str(HERE/'compose.yaml')]
STACKS={e:([e] if e!='milvus' else ['milvus','etcd','minio']) for e in ENGINES}
DATA_PATHS={'qdrant':'/qdrant/storage','pgtext':'/var/lib/postgresql','paradedb':'/var/lib/postgresql',
 'milvus':'/var/lib/milvus','etcd':'/etcd','minio':'/data','weaviate':'/var/lib/weaviate',
 'elasticsearch':'/usr/share/elasticsearch/data','vexdb':'/var/lib/postgresql'}


def command(args):
    return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT).strip()


def save(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str)+'\n')
    tmp.replace(path)


def event(out,**fields):
    row={'time':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),**fields}
    with (out/'status.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(json.dumps(row,ensure_ascii=False),flush=True)


@contextmanager
def suspend_previous(out):
    """Pause the known evaluation tree, never unrelated user services; always resume."""
    paused=[]
    try:
        rows=[line.split(None,2) for line in command(['ps','-axo','pid,ppid,command']).splitlines()[1:]]
        parents={int(pid) for pid,ppid,cmd in rows if 'benchmarks/run_beir111.py' in cmd and 'python' in cmd and 'caffeinate' not in cmd}
        for pid in sorted(parents):
            os.kill(pid,signal.SIGSTOP);paused.append(pid)
        for pid,ppid,cmd in rows:
            if int(ppid) in parents and 'evaluate_bounded.py' in cmd:
                os.kill(int(pid),signal.SIGSTOP);paused.append(int(pid))
        if paused:
            save(out/'paused-processes.json',{'pids':paused,'resume_command':'kill -CONT '+' '.join(map(str,paused))})
            event(out,state='paused_previous_suite',pids=paused)
            # A stopped client can still have an in-flight query on the server.
            from types import SimpleNamespace
            import psycopg
            from evaluate import connection_args
            settings=connection_args(SimpleNamespace(host='127.0.0.1',port=15433,user='postgres',env_file=ROOT/'.vexdb-pg18.env'))
            with psycopg.connect(**settings,dbname='postgres',autocommit=True) as conn:
                for _ in range(600):
                    active=conn.execute("SELECT count(*) FROM pg_stat_activity WHERE application_name='' AND state='active' AND datname LIKE 'vexdb_run111_%'").fetchone()[0]
                    if not active: break
                    time.sleep(1)
                else:raise RuntimeError('Previous SQL did not quiesce; no latency measurement was performed')
        yield
    finally:
        for pid in reversed(paused):
            try:os.kill(pid,signal.SIGCONT)
            except ProcessLookupError:pass
        if paused:event(out,state='resumed_previous_suite',pids=paused)


def resources(engine):
    result={'containers':[]}
    for name in STACKS[engine]:
        container='vexbench-'+name
        info=json.loads(command(['docker','inspect',container]))[0]
        image=json.loads(command(['docker','image','inspect',info['Image']]))[0]
        stat=json.loads(command(['docker','stats','--no-stream','--format','{{json .}}',container]))
        mount=next(m for m in info['Mounts'] if m['Destination']==DATA_PATHS[name])
        raw=command(['docker','run','--rm','--network','none','--read-only','--mount',f"type=volume,src={mount['Name']},dst=/measure,readonly",'--entrypoint','du','vexdb-bench/pgvector-pgtext:0.8.7-1.6.0','-sb','/measure'])
        result['containers'].append({'name':name,'data_volume_apparent_bytes':int(raw.split()[0]),
            'image':info['Config']['Image'],'image_id':info['Image'],'docker_inspect_size_bytes':image['Size'],
            'memory_limit_bytes':info['HostConfig']['Memory'],'cpu_limit':info['HostConfig']['NanoCpus']/1e9,
            'memory_sample':stat['MemUsage'],'memory_percent':stat['MemPerc'],
            'docker_cli_image':json.loads(command(['docker','image','ls','--format','{{json .}}',info['Config']['Image']]))})
    result['data_volume_apparent_bytes']=sum(x['data_volume_apparent_bytes'] for x in result['containers'])
    return result


def dataset(name):
    docs,queries,qrels,meta=load_dataset(name,20000,300)
    base=json.loads((BENCH/'results/local-1.8/beir-local'/name/'summary.json').read_text())
    key=digest([meta['archive_sha256'],20000,300,SEED,base['model']])
    dpath=BENCH/'.cache'/f'beir-docs-{key}.npy';qpath=BENCH/'.cache'/f'beir-queries-{key}.npy'
    dv=np.load(dpath,mmap_mode='r');qv=np.load(qpath,mmap_mode='r')
    if dv.shape!=(len(docs),384) or qv.shape!=(len(queries),384):raise ValueError('Embedding rows mismatch')
    meta.update({'model':base['model'],'cache_key':key,'embedding_docs_sha256':hashlib.sha256(dpath.read_bytes()).hexdigest(),
                 'embedding_queries_sha256':hashlib.sha256(qpath.read_bytes()).hexdigest(),
                 'document_order_sha256':hashlib.sha256('\n'.join(d['docid'] for d in docs).encode()).hexdigest(),
                 'query_order_sha256':hashlib.sha256('\n'.join(q for q,_ in queries).encode()).hexdigest()})
    return docs,queries,qrels,dv,qv,meta


def rank_fusion(branches):
    scores=defaultdict(float)
    for ranked in branches.values():
        for i,doc in enumerate(ranked,1):scores[doc]+=.5/(60+i)
    return sorted(scores,key=lambda d:(-scores[d],d))[:10]


def evaluate(adapter,docs,queries,qrels,qv,out,repeats):
    prepared=[(qid,sorted(set(tokenize(text))),v) for (qid,text),v in zip(queries,qv,strict=True)]
    metrics=defaultdict(list)
    modes=['bm25','vector']
    if adapter.name=='vexdb':modes+=['bounded111']
    count=0
    with (out/'queries.jsonl').open('w') as f:
        for rep in range(-1,repeats):
            items=prepared[:20] if rep==-1 else prepared
            for i,(qid,terms,v) in enumerate(items):
                order=modes[(i+max(rep,0))%len(modes):]+modes[:(i+max(rep,0))%len(modes)]
                branches={};times={};native={}
                for mode in order:
                    start=time.perf_counter_ns()
                    found=adapter.search(mode,terms,v)
                    if len(found)!=len(set(found)):raise ValueError('Duplicate result id')
                    mapped=[docs[idx]['docid'] for idx in found if docs[idx]['docid']!=qid]
                    if mode=='bounded111':native[mode]=mapped[:10]
                    else:branches[mode]=mapped[:50]
                    times[mode]=(time.perf_counter_ns()-start)/1e6
                start=time.perf_counter_ns()
                fused=rank_fusion(branches)
                fusion_ms=(time.perf_counter_ns()-start)/1e6
                times['hybrid_rrf']=times['bm25']+times['vector']+fusion_ms
                ranked={m:ids[:10] for m,ids in branches.items()}
                ranked.update(native);ranked['hybrid_rrf']=fused
                if rep!=-1:
                    row={'qid':qid,'repeat':rep,'methods':{}}
                    for mode,ids in ranked.items():
                        ndcg,recall=quality(ids,qrels[qid])
                        metrics[mode].append((ndcg,recall,times[mode]))
                        row['methods'][mode]={'ranked':ids,'ndcg@10':ndcg,'recall@10':recall,'ms':times[mode]}
                    f.write(json.dumps(row)+'\n')
                    count+=1
                    if count%100==0:print(adapter.name,out.name,'queries',count,flush=True);f.flush()
    return {mode:{'ndcg@10':float(np.mean([r[0] for r in rows])),'recall@10':float(np.mean([r[1] for r in rows])),
                  'p50_ms':float(np.percentile([r[2] for r in rows],50)),
                  'p95_ms':float(np.percentile([r[2] for r in rows],95)),
                  'p99_ms':float(np.percentile([r[2] for r in rows],99))} for mode,rows in metrics.items()}


def audit(out,qrels):
    binary=HERE/'tools/trec_eval'
    if not binary.exists():raise RuntimeError('Official trec_eval is required for a completed run')
    rows=[json.loads(line) for line in (out/'queries.jsonl').read_text().splitlines()]
    first=[r for r in rows if r['repeat']==0]
    (out/'qrels.trec').write_text(''.join(f"{r['qid']} 0 {d} {rel}\n" for r in first for d,rel in qrels[r['qid']].items()))
    results={}
    for mode in first[0]['methods']:
        path=out/(mode+'.trec')
        path.write_text(''.join(f"{r['qid']} Q0 {d} {rank} {100-rank} bench\n" for r in first for rank,d in enumerate(r['methods'][mode]['ranked'],1)))
        raw=command([str(binary),'-q','-c','-m','ndcg_cut.10','-m','recall.10',str(out/'qrels.trec'),str(path)])
        (out/(mode+'.trec_eval.txt')).write_text(raw+'\n')
        scores={}
        for line in raw.splitlines():
            metric,qid,val=line.split()
            if qid!='all':scores.setdefault(qid,{})[metric]=float(val)
        for r in first:
            for metric,key in [('ndcg_cut_10','ndcg@10'),('recall_10','recall@10')]:
                if abs(scores[r['qid']][metric]-r['methods'][mode][key])>0.000051:raise RuntimeError('Metric audit mismatch')
        results[mode]={'first_repeat_per_query_verified':True}
    return results


def summary(out):
    lines=['# 各系统统一 BM25＋Embedding 评测','',
           '本地 BEIR 固定子集，同一缓存向量、分词、候选50＋50、客户端等权RRF(k=60)、Top10。每查询3轮，单客户端，含本机往返，不含模型推理。',
           '纯BM25/向量也取50候选后评估前10；不是各家官方最优调参成绩。VexDB bounded111单独列出，算法与统一RRF不同。','',
           '| 系统 | 数据集 | 方法 | nDCG@10 | Recall@10 | P95 ms | 数据卷 MiB |','|---|---|---|---:|---:|---:|---:|']
    found=[]
    for engine in ENGINES:
        for name in BENCHMARKS:
            p=out/engine/name/'summary.json'
            if not p.exists():continue
            obj=json.loads(p.read_text());found.append(obj)
            for mode,m in obj['metrics'].items():
                lines.append(f"| {engine} | {name} | {mode} | {m['ndcg@10']:.4f} | {m['recall@10']:.2%} | {m['p95_ms']:.2f} | {obj['resources_after']['data_volume_apparent_bytes']/2**20:.1f} |")
    lines+=['','数据卷包含系统目录、WAL/日志与索引，不能视作纯索引大小。镜像与内存详见各组 summary.json。',f'','已完成组数：'+str(len(found))+' / 42。所有失败见 status.jsonl；没有测完的组不填估计值。']
    temp=out/'summary.md.tmp';temp.write_text('\n'.join(lines)+'\n');temp.replace(out/'summary.md')


def wait_ready(engine):
    for _ in range(120):
        try:
            a=create(engine)
            if hasattr(a,'conn'):a.conn.close()
            elif engine=='milvus':
                a.req('POST','/v2/vectordb/collections/list',{})
            elif engine=='qdrant':a.req('GET','/')
            elif engine=='weaviate':a.req('GET','/v1/meta')
            else:a.req('GET','/')
            return
        except Exception:time.sleep(2)
    raise RuntimeError(f'{engine} failed readiness')


def main():
    global COMPOSE
    base_compose=COMPOSE.copy()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',choices=BENCHMARKS,default=list(BENCHMARKS))
    p.add_argument('--engines',nargs='+',choices=ENGINES,default=list(ENGINES))
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--output',type=Path,default=HERE/'results/shared-rrf-v1')
    p.add_argument('--validate-only',action='store_true',help='Imports full NFCorpus and checks 3 queries; no publishable latency')
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    lock=(HERE/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (out/'runner.pid').write_text(str(os.getpid())+'\n')
    save(out/'protocol.json',json.loads((HERE/'protocol.json').read_text()))
    save(out/'host.json',{'docker_info':json.loads(command(['docker','info','--format','{{json .}}'])),
         'running_before':command(['docker','ps','--format','{{json .}}'])})
    def terminate(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,terminate)
    try:
        command(COMPOSE+['down'])
        with suspend_previous(out):
            # Dataset-first: compare every engine on NFCorpus before moving on.
            for name in args.datasets:
                COMPOSE=base_compose+['-p',f'vexbench-{out.name}-{name}']
                docs,queries,qrels,dv,qv,meta=dataset(name)
                ts=[tokenize(d['title']+'\n'+d['text']) for d in docs]
                for engine in args.engines:
                    target=out/engine/name;target.mkdir(parents=True,exist_ok=True)
                    if (target/'summary.json').exists():event(out,engine=engine,dataset=name,state='reused');continue
                    adapter=None
                    try:
                        event(out,engine=engine,dataset=name,state='starting')
                        command(COMPOSE+['up','-d',*STACKS[engine]])
                        wait_ready(engine)
                        before=resources(engine)
                        adapter=create(engine)
                        start=time.monotonic();adapter.prepare(name,docs,dv,ts)
                        load_seconds=time.monotonic()-start
                        if args.validate_only:
                            for i in range(3):
                                terms=sorted(set(tokenize(queries[i][1])))
                                assert adapter.search('bm25',terms,qv[i])
                                assert adapter.search('vector',terms,qv[i])
                            save(target/'validation.json',{'engine':engine,'dataset':name,'documents':len(docs),'metadata':adapter.metadata,'load_seconds':load_seconds})
                            event(out,engine=engine,dataset=name,state='validated')
                        else:
                            event(out,engine=engine,dataset=name,state='measuring',documents=len(docs),queries=len(queries))
                            time.sleep(10)
                            mem_warm=resources(engine)
                            metrics=evaluate(adapter,docs,queries,qrels,qv,target,args.repeats)
                            audited=audit(target,qrels)
                            after=resources(engine)
                            save(target/'summary.json',{'engine':engine,'dataset':name,'metadata':meta,'native':adapter.metadata,
                                'unique_queries':len(queries),'repeats':args.repeats,'metrics':metrics,'metric_audit':audited,
                                'load_seconds':load_seconds,'resources_before':before,'resources_warm':mem_warm,'resources_after':after,
                                'volume_increment_bytes':after['data_volume_apparent_bytes']-before['data_volume_apparent_bytes']})
                            event(out,engine=engine,dataset=name,state='done',hybrid=metrics['hybrid_rrf'])
                    except Exception as exc:
                        traceback.print_exc();event(out,engine=engine,dataset=name,state='failed',error=str(exc))
                    finally:
                        if adapter is not None:
                            try:adapter.cleanup()
                            except Exception:traceback.print_exc()
                        command(COMPOSE+['down'])
                        summary(out)
        completed=len(list(out.glob('*/*/'+('validation.json' if args.validate_only else 'summary.json'))))
        event(out,state=('validated' if args.validate_only else 'complete') if completed==len(args.engines)*len(args.datasets) else 'incomplete')
    finally:
        command(COMPOSE+['down'])
        summary(out)

if __name__=='__main__':main()
