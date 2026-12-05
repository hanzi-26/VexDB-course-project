"""Sleep-aware load test with service/queue latency, arrivals and resource samples."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier,BoundedSemaphore,Event,Lock,Thread,local
from time import time,perf_counter,sleep
import json
import subprocess
import numpy as np
import psycopg
import readiness_background as base
from load_accounting import ClockCheck,accounting
from sift_concurrency import write_json,event,now


def resources(out,stop):
    with (out/'resources.jsonl').open('a') as f:
        while not stop.is_set():
            try:
                r=subprocess.run(['docker','stats','--no-stream','--format','{{json .}}','vexdb-hybrid-pg18'],capture_output=True,text=True,timeout=10,check=True)
                f.write(json.dumps({'time':now(),'container':json.loads(r.stdout)})+'\n');f.flush()
            except Exception as exc:
                f.write(json.dumps({'time':now(),'monitor_error':type(exc).__name__})+'\n');f.flush()
            stop.wait(5)


def run(config,db,ids,queries,mode,rate,seconds,pattern,out,with_writer=False,execute_fn=None,writer_fn=None):
    out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20261202)
    if pattern=='poisson':
        # Generate until the configured wall-time window is covered.
        offset=0.;parts=[]
        while offset<seconds:
            block=offset+np.cumsum(rng.exponential(1/rate,max(1000,int(rate*seconds))))
            parts.extend(block[block<seconds]);offset=float(block[-1])
        arrivals=np.asarray(parts)
    elif pattern=='burst':
        arrivals=np.concatenate([np.arange(int(rate*seconds/3*f))/(rate*f)+seconds*j/3 for j,f in enumerate((.5,2.,.5))])
    else:arrivals=np.arange(int(rate*seconds))/rate
    tls=local();conns=[];mutex=Lock();slots=BoundedSemaphore(64);stop=Event()
    success=[];errors=[];rejected=0;submitted=0;writer_errors=[];writer_stats={'committed_cycles':0}
    execute=execute_fn or base.executor(ids);monitor=Thread(target=resources,args=(out,stop),daemon=True);monitor.start()
    def init():
        tls.c=psycopg.connect(**config,dbname=db,autocommit=True);base.opt.configure(tls.c)
        with mutex:conns.append(tls.c)
    def task(i,due):
        start=perf_counter()
        try:
            execute(tls.c,mode,queries[i%len(queries)],ids)
            end=perf_counter()
            with mutex:success.append((end,(end-due)*1000,(end-start)*1000,(start-due)*1000))
        except Exception as exc:
            with mutex:errors.append({'sqlstate':getattr(exc,'sqlstate',None),'type':type(exc).__name__})
        finally:slots.release()
    writer=None
    try:
        with ThreadPoolExecutor(max_workers=16,initializer=init) as pool:
            gate=Barrier(16)
            def warm():execute(tls.c,mode,queries[0],ids);gate.wait(timeout=120)
            for f in [pool.submit(warm) for _ in range(16)]:f.result()
            if with_writer:
                writer=Thread(target=writer_fn or base.writer,args=(config,db,len(ids),stop,writer_errors,writer_stats),daemon=True);writer.start()
            wall_start=time();start=perf_counter();clock=ClockCheck(wall_start,start);last=start
            for i,offset in enumerate(arrivals):
                due=start+float(offset);delay=due-perf_counter()
                if delay>0:sleep(delay)
                if not clock.sample(time(),perf_counter()):
                    event(out,stage='invalid_clock_divergence',gap_seconds=clock.max_gap);break
                if slots.acquire(blocking=False):pool.submit(task,i,due);submitted+=1
                else:rejected+=1
                if perf_counter()-last>=60:
                    event(out,stage='load_v2',mode=mode,pattern=pattern,completed=len(success),errors=len(errors),rejected=rejected)
                    last=perf_counter()
        clock.sample(time(),perf_counter())
        wall_elapsed=time()-wall_start
    finally:
        stop.set()
        if writer:writer.join(timeout=30)
        monitor.join(timeout=15)
        for c in conns:c.close()
    counts=accounting(len(arrivals),submitted,len(success),len(errors),rejected)
    metrics={}
    names=('end','response_ms','service_ms','schedule_and_queue_ms')
    for j,key in enumerate(names[1:],1):
        metrics[key]={str(p):float(np.percentile([r[j] for r in success],p)) if success else None for p in (50,95,99)}
    valid=clock.max_gap<=2. and counts['unsent']==0
    row={'mode':mode,'database':db,'rate':rate,'duration_seconds':seconds,'arrivals':pattern,
        'completed_qps':sum(r[0]<=start+seconds for r in success)/seconds if valid else None,
        'measurement_valid':valid,'clock_gap_seconds':clock.max_gap,'wall_elapsed_seconds':wall_elapsed,
        'counts':counts,'latencies_success_only':metrics,'error_examples':errors[:10],
        'writer_errors':writer_errors,'writer_stats':writer_stats,'finished':now(),
        'interpretation':'Invalid clock/unsent tests are not capacity measurements. Rejections are failures, not latency samples. 16 workers/64 in-flight; no business SLO verdict.'}
    np.savez_compressed(out/'raw.npz',success=np.asarray(success).reshape(-1,4))
    write_json(out/'result.json',row)
    if writer_errors or (with_writer and writer_stats['committed_cycles']==0):raise RuntimeError('Writer failed')
    return row
