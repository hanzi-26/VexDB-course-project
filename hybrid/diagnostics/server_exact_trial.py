"""Original hybrid semantics: exact-access ablation and frozen physical routing."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,json,hashlib,fcntl,sys,shutil
from pathlib import Path
from time import perf_counter
from dataclasses import asdict
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import numpy as np
import psycopg
import optimize_hybrid as opt
from budget_trial import split_queries,digest
from sift_concurrency import settings,write_json,now
from standard_metrics import quality
from hybrid_client import search,SearchOptions
from hybrid_client.original_exact import query_bucket
from hybrid_client.server_exact import search_server_exact as search_original_exact,install_server_exact,uninstall_server_exact
import preserved_execution_trial as perf
from preserved_trial import configure
PLANS=('point','forward','doc_batch','term_batch')
OPTIONS=SearchOptions()
POLICY={}


def search_original_profile(c,vector,terms,*,policy,**kwargs):
    fallback='forward' if len(set(terms))>=24 else 'point'
    return search_original_exact(c,vector,terms,access=policy.get(query_bucket(terms),fallback),**kwargs)


def call(c,q,excluded,options,path):
    if path=='original':hits=search(c,q[2],q[1],options=options,exclude_doc_id=excluded)
    elif path=='direct_auto':hits=search_original_exact(c,q[2],q[1],options=options,exclude_doc_id=excluded,access='forward' if len(q[1])>=24 else 'point')
    else:hits=search_original_profile(c,q[2],q[1],policy=POLICY,options=options,exclude_doc_id=excluded)
    return [h.doc_id for h in hits]


def equivalent(a,b):
    assert [h.doc_id for h in a]==[h.doc_id for h in b], 'ranking changed'
    for x,y in zip(a,b,strict=True):
        assert (x.bm25_evaluated,x.candidate_count)==(y.bm25_evaluated,y.candidate_count)
        for k in ('bm25_score','vector_distance','hybrid_score'):assert abs(getattr(x,k)-getattr(y,k))<1e-10,(k,x,y)


def report(out,state):
    write_json(out/'summary.json',state)
    rows=[]
    for name in state['profiles']:
        for clients in (1,16):
            for path in ('original','direct_auto','selected'):
                runs=[r for r in state['runs'] if (r['dataset'],r['clients'],r['path'])==(name,clients,path)]
                if not runs:continue
                raw=[r for run in runs for r in json.loads((out/run['raw_file']).read_text())]
                rows.append({'dataset':name,'clients':clients,'path':path,'rounds':len(runs),
                    'qps':sum(r['requests'] for r in runs)/sum(r['wall_seconds'] for r in runs),
                    'p95_ms':float(np.percentile([r['latency_ms'] for r in raw],95)),**state.get('quality',{}).get(name,{})})
    state['aggregates']=rows;write_json(out/'summary.json',state)
    lines=['# 服务端原始混合执行优化发布验证','',f'状态：{state["status"]}；阶段：{state["stage"]}。',
        '候选ANN100、BM25窗口50、权重0.3、归一化与同分规则固定为原1.12 balanced。比较原API、相同point/forward选择的服务端函数、校准冻结的服务端批量访问。',
        '以去重词数<8、8–23、>=24分桶；只用校准查询计时选择物理计划，不用质量标签。所有域冻结后再检查留出开发查询；数据已经多轮使用，不是业务盲测。',
        '同一语料索引、ef100；三轮每轮512请求，单/16客户端，旋转顺序；返回Top10，包含SQL与传输，不含分词和embedding推理。分数容差1e-10，返回ID和排序必须完全相同。','',
        '| 数据集 | 并发 | 路径 | 轮数 | nDCG@10 | Recall@10 | QPS | P95 ms |','|---|---:|---|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f'| {r["dataset"]} | {r["clients"]} | {r["path"]} | {r["rounds"]}/3 | {r.get("ndcg@10",0):.5f} | {r.get("recall@10",0):.3%} | {r["qps"]:.1f} | {r["p95_ms"]:.2f} |')
    (out/'summary.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--reuse-calibration',type=Path);args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=settings();state={'status':'running','stage':'calibration','started':now(),'options':asdict(OPTIONS),'profiles':{},'quality':{},'runs':[]}
    files=[Path(__file__),ROOT/'hybrid_client/server_exact.py',ROOT/'hybrid_client/sql/server_exact_install.sql',ROOT/'hybrid_client/sql/window_fast.sql',ROOT/'hybrid_client/window_sql.py',ROOT/'hybrid_client/search.py',ROOT/'diagnostics/preserved_execution_trial.py']
    state['source_sha256']={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    for f in files:
        dest=out/'source'/f.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,dest)
    previous=None
    if args.reuse_calibration:
        previous=json.loads((args.reuse_calibration/'summary.json').read_text())
        assert previous['status']=='complete'
        state['calibration_reused_from']=str(args.reuse_calibration.resolve())
        state['revision_note']='Reuse frozen physical choices; fix vector-literal compatibility and invalid token-sequence validation. No candidate/scoring changes or evaluation-based policy selection.'
    contexts=[];report(out,state)
    installed=[]
    try:
        for name in opt.BENCHMARKS:
            ids,qs,labels,meta=opt.inputs(name);cal,test=split_queries(qs);excluded={d:i+1 for i,d in enumerate(ids)}
            db='vexdb_impact_'+name.replace('-','_')+'_20261203';contexts.append((name,db,ids,test,labels,excluded))
            with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:install_server_exact(c)
            installed.append(db)
            if previous:
                profile=previous['profiles'][name]
                assert profile['query_sha256']==digest(qs) and profile['corpus_ids_sha256']==digest(ids)
                assert profile['evaluation_qids']==[q[0] for q in test]
                state['profiles'][name]=profile;report(out,state)
                continue
            samples=[]
            with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
                configure(c)
                for i,q in enumerate(cal[:32]):
                    ref=search(c,q[2],q[1],options=OPTIONS,exclude_doc_id=excluded.get(q[0]))
                    plans=list(PLANS);plans=plans[i%4:]+plans[:i%4]
                    for plan in plans:
                        found=search_original_exact(c,q[2],q[1],options=OPTIONS,exclude_doc_id=excluded.get(q[0]),access=plan);equivalent(ref,found)
                        for repeat in range(3):
                            t=perf_counter();search_original_exact(c,q[2],q[1],options=OPTIONS,exclude_doc_id=excluded.get(q[0]),access=plan)
                            samples.append({'qid':q[0],'bucket':query_bucket(q[1]),'plan':plan,'ms':(perf_counter()-t)*1000})
            policy={};costs={}
            for bucket in sorted({r['bucket'] for r in samples}):
                costs[bucket]={plan:float(np.median([r['ms'] for r in samples if r['bucket']==bucket and r['plan']==plan])) for plan in PLANS}
                policy[bucket]=min(costs[bucket],key=costs[bucket].get)
            state['profiles'][name]={'policy':policy,'costs':costs,'raw':samples,'calibration_qids':[q[0] for q in cal[:32]],'evaluation_qids':[q[0] for q in test],'query_sha256':digest(qs),'corpus_ids_sha256':digest(ids),'metadata':meta}
            report(out,state);print('calibrated',name,policy,flush=True)
        write_json(out/'frozen-profiles.json',state['profiles'])
        for name,db,ids,qs,labels,excluded in contexts:
            state['stage']='equivalence:'+name;report(out,state);quality_rows=[];references={};details=[]
            with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
                configure(c)
                for q in qs:
                    ref=search(c,q[2],q[1],options=OPTIONS,exclude_doc_id=excluded.get(q[0]));references[q[0]]=[h.doc_id for h in ref]
                    for plan in PLANS:equivalent(ref,search_original_exact(c,q[2],q[1],options=OPTIONS,exclude_doc_id=excluded.get(q[0]),access=plan))
                    n,r=quality([ids[h.doc_id-1] for h in ref],labels[q[0]]);quality_rows.append((n,r));details.append({'qid':q[0],'ids':references[q[0]],'ndcg@10':n,'recall@10':r})
            target=out/name;target.mkdir(exist_ok=True);write_json(target/'equivalence.json',details)
            state['quality'][name]={'ndcg@10':float(np.mean([r[0] for r in quality_rows])),'recall@10':float(np.mean([r[1] for r in quality_rows])),'verified_queries':len(qs)}
            global POLICY
            POLICY=state['profiles'][name]['policy'];perf.retrieve=call
            for clients in (1,16):
                for repeat in range(3):
                    paths=['original','direct_auto','selected'];paths=paths[repeat:]+paths[:repeat]
                    for path in paths:
                        state['stage']=f'{name}:{clients}:{repeat}:{path}';report(out,state)
                        run=perf.benchmark(cfg,db,qs,excluded,OPTIONS,path,clients,512);raw=run.pop('raw')
                        assert all(r['ids']==references[r['qid']] for r in raw)
                        file=f'{name}/{path}-c{clients}-r{repeat}.json';write_json(out/file,raw)
                        state['runs'].append({'dataset':name,'clients':clients,'repeat':repeat,'path':path,'raw_file':file,**run});report(out,state)
                        print(state['stage'],round(run['qps'],1),flush=True)
        state.update(status='complete',stage='complete',finished=now());report(out,state)
    except BaseException as exc:
        state.update(status='failed',error=repr(exc));report(out,state);raise
    finally:
        failures=[]
        for db in installed:
            try:
                with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:uninstall_server_exact(c)
            except Exception as exc:failures.append({'database':db,'error':repr(exc)})
        state['cleanup_failures']=failures
        if failures:state['status']='failed'
        report(out,state)


if __name__=='__main__':main()
