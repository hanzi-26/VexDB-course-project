"""Label-free concurrent calibration with throughput/P95/P99 admission gates."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,json,fcntl,hashlib,shutil,sys
from dataclasses import asdict
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import numpy as np
import psycopg
from budget_trial import split_queries,digest
import optimize_hybrid as opt
import preserved_execution_trial as perf
from preserved_trial import configure
from original_exact_trial import equivalent
from hybrid_client import search,SearchOptions
from hybrid_client.original_exact import search_original_profile
from hybrid_client.guarded import search_guarded
from sift_concurrency import settings,write_json,now
OPTIONS=SearchOptions();PROFILE={};ACCESS={}


def call(c,q,excluded,options,path):
    kwargs=dict(options=options,exclude_doc_id=excluded)
    if path=='original':hits=search(c,q[2],q[1],**kwargs)
    elif path=='routed':hits=search_original_profile(c,q[2],q[1],policy=ACCESS,**kwargs)
    else:hits=search_guarded(c,q[2],q[1],profile=PROFILE,**kwargs)
    return [h.doc_id for h in hits]


def aggregate(out,runs):
    raw=[r for run in runs for r in json.loads((out/run['raw_file']).read_text())]
    return {'qps':sum(r['requests'] for r in runs)/sum(r['wall_seconds'] for r in runs),
        **{f'p{q}_ms':float(np.percentile([r['latency_ms'] for r in raw],q)) for q in (50,95,99)}}


def save(out,state):
    write_json(out/'summary.json',state)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--reuse-calibration',type=Path);args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=settings();old=json.loads((ROOT/'diagnostics/results/original-exact-20261209-v2/summary.json').read_text())
    state={'status':'running','stage':'calibration','started':now(),'profiles':{},'calibration_runs':[],'runs':[],
        'gate':{'qps_ratio_min':1.05,'p95_ratio_max':.95,'p99_ratio_max':1.,'positive_qps_rounds_min':2},
        'protocol':'Same ef100/ANN100/BM25 window50/weight0.3. 512 requests per round, 3 rounds, 1/16 clients. Calibrate on first64 hash-split calibration queries; freeze all policies before held-out evaluation. Existing development data, not a new blind test.'}
    files=[Path(__file__),ROOT/'hybrid_client/guarded.py',ROOT/'hybrid_client/original_exact.py',ROOT/'hybrid_client/search.py',ROOT/'diagnostics/preserved_execution_trial.py']
    state['source_sha256']={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    for f in files:
        dst=out/'source'/f.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,dst)
    previous=None
    if args.reuse_calibration:
        previous=json.loads((args.reuse_calibration/'summary.json').read_text())
        assert len(previous['calibration_runs'])==72
        assert sum(len(p) for p in previous['profiles'].values())==12
        state['calibration_reused_from']=str(args.reuse_calibration.resolve())
        state['revision_note']='Same frozen admission policies; move original-backend fallback before duplicate token/options validation.'
        state['profiles']=previous['profiles'];state['calibration_runs']=previous['calibration_runs']
    contexts=[];save(out,state)
    global ACCESS,PROFILE
    perf.retrieve=call
    try:
        for name in opt.BENCHMARKS:
            ids,qs,labels,meta=opt.inputs(name);cal,test=split_queries(qs);excluded={d:i+1 for i,d in enumerate(ids)}
            assert digest(qs)==old['profiles'][name]['query_sha256']
            contexts.append((name,ids,test,labels,excluded));ACCESS=old['profiles'][name]['policy']
            db='vexdb_impact_'+name.replace('-','_')+'_20261203';target=out/name;target.mkdir(exist_ok=True)
            if previous:
                for profile in state['profiles'][name].values():assert profile['query_sha256']==digest(qs)
                for file in (args.reuse_calibration/name).glob('cal-*.json'):shutil.copyfile(file,target/file.name)
                continue
            state['profiles'][name]={}
            for clients in (1,16):
                for repeat in range(3):
                    for path in (('original','routed') if repeat%2==0 else ('routed','original')):
                        state['stage']=f'cal:{name}:{clients}:{repeat}:{path}';save(out,state)
                        run=perf.benchmark(cfg,db,cal[:64],excluded,OPTIONS,path,clients,512);raw=run.pop('raw')
                        file=f'{name}/cal-{path}-c{clients}-r{repeat}.json';write_json(out/file,raw)
                        state['calibration_runs'].append({'dataset':name,'clients':clients,'repeat':repeat,'path':path,'raw_file':file,**run});save(out,state)
                runs=[r for r in state['calibration_runs'] if r['dataset']==name and r['clients']==clients]
                metrics={p:aggregate(out,[r for r in runs if r['path']==p]) for p in ('original','routed')}
                a,b=metrics['original'],metrics['routed']
                positive=sum(next(r['qps'] for r in runs if r['repeat']==i and r['path']=='routed')>next(r['qps'] for r in runs if r['repeat']==i and r['path']=='original') for i in range(3))
                admit=b['qps']>=a['qps']*1.05 and b['p95_ms']<=a['p95_ms']*.95 and b['p99_ms']<=a['p99_ms'] and positive>=2
                state['profiles'][name][str(clients)]={'version':1,'options':asdict(OPTIONS),'backend':'routed' if admit else 'original','access_policy':ACCESS,
                    'calibration_metrics':metrics,'positive_qps_rounds':positive,'calibration_qids':[q[0] for q in cal[:64]],'evaluation_qids':[q[0] for q in test],
                    'query_sha256':digest(qs),'corpus_ids_sha256':digest(ids)}
                save(out,state);print('frozen',name,clients,'routed' if admit else 'original',flush=True)
        write_json(out/'frozen-profiles.json',state['profiles'])
        for name,ids,qs,labels,excluded in contexts:
            db='vexdb_impact_'+name.replace('-','_')+'_20261203';ACCESS=old['profiles'][name]['policy'];references={}
            with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
                configure(c)
                for q in qs:
                    original=search(c,q[2],q[1],options=OPTIONS,exclude_doc_id=excluded.get(q[0]));references[q[0]]=[h.doc_id for h in original]
                    for clients in (1,16):equivalent(original,search_guarded(c,q[2],q[1],options=OPTIONS,exclude_doc_id=excluded.get(q[0]),profile=state['profiles'][name][str(clients)]))
            write_json(out/name/'verified-rankings.json',references)
            for clients in (1,16):
                PROFILE=state['profiles'][name][str(clients)]
                for repeat in range(3):
                    paths=['original','routed','guarded'];paths=paths[repeat:]+paths[:repeat]
                    for path in paths:
                        state['stage']=f'eval:{name}:{clients}:{repeat}:{path}';save(out,state)
                        run=perf.benchmark(cfg,db,qs,excluded,OPTIONS,path,clients,512);raw=run.pop('raw')
                        assert all(r['ids']==references[r['qid']] for r in raw)
                        file=f'{name}/{path}-c{clients}-r{repeat}.json';write_json(out/file,raw)
                        state['runs'].append({'dataset':name,'clients':clients,'repeat':repeat,'path':path,'raw_file':file,**run});save(out,state)
                        print(state['stage'],round(run['qps'],1),flush=True)
        state.update(status='complete',stage='complete',finished=now());save(out,state)
    except BaseException as exc:
        state.update(status='failed',error=repr(exc));save(out,state);raise


if __name__=='__main__':main()
