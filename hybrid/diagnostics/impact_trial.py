"""Independent lexical candidates: calibrated quality/speed and engineering checks.

Only dedicated database clones are mutated. Frozen parameters, raw rankings,
posting budgets, access plans, index bytes and failure checkpoints are retained.
"""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse
from dataclasses import asdict
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
from threading import Thread
from time import perf_counter
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import numpy as np
import psycopg
import budget_trial as common
import readiness_background as base
import readiness_load_v2 as load
import evaluate as miracl
from hybrid_client import search,SearchOptions
from hybrid_client.impact import (ImpactOptions,install_impact,search_impact,
    inspect_impact,search_lexical,impact_status,_DETAILS,_parameters)
from sift_concurrency import settings,write_json,now
from standard_metrics import quality

MODES=('native100','native64','current112','impact_bm25','impact_quality','impact_fast')
LEXICAL=ImpactOptions(lexical_candidates=100,max_terms=12,per_term=32)


def contexts():
    result=[]
    for name in common.opt.BENCHMARKS:
        ids,qs,labels,meta=common.opt.inputs(name)
        result.append((name,'vexdb_bound113_'+name.replace('-','_'),ids,qs,labels,meta))
    ctx=json.loads((ROOT/'diagnostics/results/readiness-20261202/scale100k/context.json').read_text())
    _,_,labels,meta=common.opt.load_dataset('quora',100000,300)
    result.append(('quora100k','vexdb_engineering113',ctx['ids'],[tuple(q) for q in ctx['prepared']],labels,meta))
    for subset in ('10k','100k'):
        previous=json.loads((ROOT/f'benchmarks/results/miracl-{subset}-dev/summary.json').read_text())
        docs,qs,labels,hashes=miracl.load_inputs(ROOT/'benchmarks/miracl-zh',subset,'dev')
        key=miracl.digest([hashes['topics.miracl-v1.0-zh-dev.tsv'],previous['model']])
        vectors=np.load(ROOT/f'benchmarks/.cache/queries-{key}.npy',mmap_mode='r')
        prepared=[(qid,sorted(set(miracl.tokens(text))),json.dumps(v.tolist())) for (qid,text),v in zip(qs,vectors,strict=True) if labels[qid]]
        result.append(('miracl-'+subset,'vexdb_budget_miracl_'+subset,[d['docid'] for d in docs],prepared,labels,
                       {'model':previous['model'],'dataset_sha256':hashes}))
    return result


def candidates():
    result=[]
    for ef,ann in ((40,20),(64,40),(100,40),(100,100)):
        for terms,per,lex in ((8,16,16),(12,32,32)):
            for fusion,weights in (('cosine',(.025,.075,.15)),('rrf',(.1,.3))):
                for weight in weights:
                    result.append({'ef':ef,'options':asdict(ImpactOptions(ann,lex,terms,per,weight,fusion))})
    return result


def configure(c,ef=100):
    common.opt.configure(c);c.execute('SET plan_cache_mode=force_generic_plan')
    c.execute("SELECT set_config('vexdb.ef_search',%s,false)",(str(ef),))
    c.execute('SET statement_timeout=5000')


def retrieve(c,action,q,ids,exclude):
    if action is None:
        return [ids[d-1] for d, in c.execute(common.NATIVE_SQL,(q[2],),prepare=True).fetchall() if ids[d-1]!=q[0]][:10]
    opts=ImpactOptions(**action['options'])
    return [ids[d-1] for d in search_impact(c,q[2],q[1],options=opts,exclude_doc_id=exclude.get(q[0]))]


def checkpoint(out,state):write_json(out/'summary.json',state)


def aggregate(out,state):
    rows=[]
    for name in state['profiles']:
        for clients in (1,16):
            for mode in MODES:
                rs=[r for r in state['runs'] if (r['dataset'],r['clients'],r['mode'])==(name,clients,mode)]
                if not rs:continue
                times=np.concatenate([np.load(out/name/f'{mode}-clients{clients}-repeat{r["repeat"]}.npz')['latency_ms'] for r in rs])
                rows.append({'dataset':name,'clients':clients,'mode':mode,'rounds':len(rs),
                    'qps':sum(r['requests'] for r in rs)/sum(r['wall_seconds'] for r in rs),
                    'qps_range':[min(r['qps'] for r in rs),max(r['qps'] for r in rs)],
                    'p95_ms':float(np.percentile(times,95)),
                    **{m:float(np.mean([r[m] for r in rs])) for m in ('ndcg@10','recall@10')}})
    return rows


def report(out,state):
    checkpoint(out,state)
    state['aggregates']=aggregate(out,state)
    lines=['# 有界独立词法召回与向量交叉评分','',f'状态：{state["status"]}；阶段：{state["stage"]}；更新：{now()}。','',
        '九个已有文本场景：六BEIR固定子集、Quora100k、MIRACL10k/100k。英文BGE768维/128tokens，中文沿用BGE512维/256tokens。语料与查询缓存不重编码。既有公开数据已参与多轮开发，本轮是开发评测，不称独立业务盲测。',
        '新增impact排序覆盖索引；词法候选生成阶段最多返回max_terms*(per_term+1)条倒排记录，完整补分的点查/前向词频成本另计，不声称限制了所有物理I/O。词法候选从全库独立产生；只对选中词法候选计算全部查询词的当前BM25，并为新增词法候选计算真实向量距离；ANN已有距离直接复用。余弦+饱和BM25或交叉评分后的加权RRF。不把未补分的BM25零贡献称为真实零分。',
        'anchor avgdl只用于索引候选排序，写入与原始postings在同一事务内维护；最终BM25采用实时全局统计。截断候选为近似召回，不是精确WAND或Seismic实现。',
        '参数仅按qid哈希分出的校准半集选择，全部九个配置在任何留出评测前冻结。原生ef100/64、原1.12混合、独立词法impact_bm25、impact_quality、impact_fast同轮比较；1/16并发、3轮，每组至少2048请求、预热64、轮换顺序，均返回Top10 ID。计时含SQL、传输与结果映射，不含模型/分词。',
        'impact_quality选择校准质量两指标不低于native100的最高nDCG实际混合配置；impact_fast选择其中最低中位延迟的实际混合配置。没有合格混合配置时会明确记录失败并保留实际混合负结果。部署策略单独映射到native100或impact_fast，禁止将重复测量的相同纯向量路径写成算法提升。','',
        '| 数据集 | 并发 | 方法 | 轮数 | QPS | P95 ms | nDCG@10 | Recall@10 |',
        '|---|---:|---|---:|---:|---:|---:|---:|']
    for r in state['aggregates']:
        lines.append(f'| {r["dataset"]} | {r["clients"]} | {r["mode"]} | {r["rounds"]}/3 | {r["qps"]:.1f} | {r["p95_ms"]:.2f} | {r["ndcg@10"]:.5f} | {r["recall@10"]:.3%} |')
    gates=[]
    for name in state['profiles']:
        for clients in (1,16):
            rs={r['mode']:r for r in state['aggregates'] if r['dataset']==name and r['clients']==clients and r['rounds']==3}
            if len(rs)!=len(MODES):continue
            ref=rs['native100']
            for mode in ('impact_quality','impact_fast'):
                ours=rs[mode]
                gates.append({'dataset':name,'clients':clients,'mode':mode,
                    'ndcg_delta':ours['ndcg@10']-ref['ndcg@10'],
                    'recall_delta':ours['recall@10']-ref['recall@10'],
                    'qps_ratio':ours['qps']/ref['qps'],'p95_ratio':ours['p95_ms']/ref['p95_ms'],
                    'observed_pass':all(ours[m]>=ref[m]-1e-12 for m in ('ndcg@10','recall@10'))
                        and ours['qps']>=ref['qps']*1.05 and ours['p95_ms']<=ref['p95_ms']*.95,
                    'observed_pass_vs_native64':all(ours[m]>=rs['native64'][m]-1e-12 for m in ('ndcg@10','recall@10'))
                        and ours['qps']>=rs['native64']['qps']*1.05 and ours['p95_ms']<=rs['native64']['p95_ms']*.95})
    state['gates']=gates
    macro=[]
    for clients in (1,16):
        for mode in ('impact_quality','impact_fast'):
            gs=[g for g in gates if g['clients']==clients and g['mode']==mode and g['dataset'] in common.opt.BENCHMARKS]
            if len(gs)==6:
                macro.append({'scope':'six English BEIR domains','clients':clients,'mode':mode,
                    'ndcg_delta':float(np.mean([g['ndcg_delta'] for g in gs])),
                    'recall_delta':float(np.mean([g['recall_delta'] for g in gs])),
                    'qps_ratio_geomean':float(np.exp(np.mean(np.log([g['qps_ratio'] for g in gs])))),
                    'p95_ratio_geomean':float(np.exp(np.mean(np.log([g['p95_ratio'] for g in gs])))),
                    'all_six_observed_passed':all(g['observed_pass'] for g in gs)})
    state['macro']=macro
    lines+=['','门槛：两质量观测值不降、QPS至少+5%、P95至少-5%，只对三轮完成组判定。统计区间见paired-quality.json。索引构建/占用见inventory；候选新增相关文档见pool-diagnostics.json；开放到达读写见loads。正式默认配置不自动修改。',
        '本轮未改原生动态库；SIFT/DBpedia/Catalog没有BM25输入，不重复声称它们有混合收益，之前306组向量回归保留在budget-all-tracks-20261203。',
        '技术依据：[PostgreSQL 18覆盖索引](https://www.postgresql.org/docs/18/indexes-index-only-scans.html)；[SIGIR2024 Seismic](https://arxiv.org/abs/2404.18812)，仅借鉴按impact访问有界倒排的思想，不声称复现其聚类、summary或效果。']
    lines+=['','英文六领域宏平均质量差值与性能比几何平均，100k与中文另列：','```json',json.dumps(macro,ensure_ascii=False,indent=2),'```']
    lines+=['','索引空间与构建（插件代码和索引数据分开统计）：','',
        '| 数据集 | 文档数 | impact索引 MiB | 覆盖辅助索引 MiB | 数据库 MiB | 构建与VACUUM秒 |',
        '|---|---:|---:|---:|---:|---:|']
    for name,v in state['inventory'].items():
        access=v['access_path'];lines.append(f'| {name} | {v["documents"]} | {access["index_bytes"]/2**20:.2f} | {access["covering_helper_bytes"]/2**20:.2f} | {v["database_bytes_after"]/2**20:.2f} | {v["installation_vacuum_seconds"]:.2f} |')
    lines+=['','传统全量BM25参考只执行留出集一次，用于核对近似词法路径的质量；不与三轮饱和QPS混算。超时单独记录，并计零分，不删除困难查询。','',
        '| 数据集 | 查询数 | 全量BM25 nDCG@10 | 全量BM25 Recall@10 | 超时数 |',
        '|---|---:|---:|---:|---:|']
    for name,v in state.get('exact_bm25',{}).items():
        lines.append(f'| {name} | {v["queries"]} | {v["ndcg@10"]:.5f} | {v["recall@10"]:.3%} | {v["timeouts"]} |')
    (out/'summary.md').write_text('\n'.join(lines)+'\n');checkpoint(out,state)


def calibrate(cfg,context,out,state):
    name,db,ids,queries,labels,meta=context;cal,test=common.split_queries(queries);exclude={d:i+1 for i,d in enumerate(ids)}
    rows=[];references={}
    with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
        for ef in (100,64):
            configure(c,ef);scores=[];times=[]
            for q in cal[:64]:retrieve(c,None,q,ids,exclude)
            for q in cal:
                start=perf_counter();ranked=retrieve(c,None,q,ids,exclude);times.append((perf_counter()-start)*1000);scores.append(quality(ranked,labels[q[0]]))
            references[str(ef)]={'ndcg@10':float(np.mean([r[0] for r in scores])),
                'recall@10':float(np.mean([r[1] for r in scores])),
                'median_ms':float(np.median(times)),'p95_ms':float(np.percentile(times,95))}
        actions=candidates();order=np.random.default_rng(20261203).permutation(len(actions))
        for index in order:
            action=actions[int(index)];configure(c,action['ef']);scores=[];times=[]
            for q in cal[:4]:retrieve(c,action,q,ids,exclude)
            for q in cal:
                start=perf_counter();ranked=retrieve(c,action,q,ids,exclude);times.append((perf_counter()-start)*1000)
                assert len(ranked)==len(set(ranked))==10 and q[0] not in ranked
                scores.append(quality(ranked,labels[q[0]]))
            rows.append({'action':action,'ndcg@10':float(np.mean([r[0] for r in scores])),
                'recall@10':float(np.mean([r[1] for r in scores])),
                'median_ms':float(np.median(times)),'p95_ms':float(np.percentile(times,95))})
            state['stage']=f'calibration:{name}:{len(rows)}/{len(actions)}';checkpoint(out,state)
    ref=references['100'];valid=[r for r in rows if all(r[m]>=ref[m]-1e-12 for m in ('ndcg@10','recall@10'))]
    eligible=valid or rows
    best=max(eligible,key=lambda r:(r['ndcg@10'],r['recall@10'],-r['median_ms']))
    fast=min(eligible,key=lambda r:r['median_ms'])
    deploy='impact_fast' if valid and fast['median_ms']<=ref['median_ms']*.95 and fast['p95_ms']<=ref['p95_ms']*.95 else 'native100'
    profile={'quality':best['action'],'fast':fast['action'],'eligible_configs':len(valid),
        'deployment_policy':deploy,'calibration_references':references,'calibration':rows,
        'calibration_qids':[q[0] for q in cal],'evaluation_qids':[q[0] for q in test],
        'calibration_sha256':common.digest(cal),'evaluation_sha256':common.digest(test),'corpus_ids_sha256':common.digest(ids),
        'metadata':meta,'no_evaluation_label_selection':True}
    write_json(out/name/'calibration.json',profile);return profile


def pool_diagnostics(cfg,context,profile,out):
    name,db,ids,queries,labels,meta=context;_,test=common.split_queries(queries);exclude={d:i+1 for i,d in enumerate(ids)}
    native={};result={}
    with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
        configure(c)
        for q in test:
            found=c.execute('SELECT doc_id FROM vexdb_hybrid.docs ORDER BY embedding <=> %s::floatvector LIMIT 101',(q[2],),prepare=True).fetchall()
            native[q[0]]=set([ids[d-1] for d, in found if ids[d-1]!=q[0]][:100])
        for key in ('quality','fast'):
            action=profile[key];configure(c,action['ef']);opts=ImpactOptions(**action['options']);rows=[]
            for q in test:
                found=inspect_impact(c,q[2],q[1],options=opts,exclude_doc_id=exclude.get(q[0]))
                assert all(r[6]<=opts.max_terms*(opts.per_term+1) for r in found)
                positive={d for d,rel in labels[q[0]].items() if rel>0};union={ids[r[0]-1] for r in found}
                ann={ids[r[0]-1] for r in found if r[3]};lex={ids[r[0]-1] for r in found if r[4]}
                rows.append({'qid':q[0],'pool_size':len(union),'ann_pool_recall':len(ann&positive)/len(positive),
                    'union_pool_recall':len(union&positive)/len(positive),'native100_pool_recall':len(native[q[0]]&positive)/len(positive),
                    'lexical_relevant_outside_ann':len((lex-ann)&positive),
                    'lexical_relevant_outside_native100':len((lex-native[q[0]])&positive),
                    'posting_rows':found[0][6] if found else 0})
            result[key]={'queries':len(rows),'mean':{k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='qid'},'per_query':rows}
            q=test[0];params=_parameters(q[2],q[1],opts,exclude.get(q[0]))
            path='forward' if len(params['terms'])>=24 else 'point'
            plan=c.execute('EXPLAIN (ANALYZE,BUFFERS,FORMAT JSON) '+_DETAILS[path],params).fetchone()[0]
            def scan(n):
                return (n.get('Index Name')=='postings_impact_idx' and n.get('Node Type') in ('Index Only Scan','Index Scan')) or any(scan(p) for p in n.get('Plans',[]))
            assert scan(plan[0]['Plan']),'Missing impact-ordered index access'
            write_json(out/name/f'explain-{key}.json',plan)
    write_json(out/name/'pool-diagnostics.json',result)


def writer4(cfg,db,first_id,stop,errors,stats):
    parts=[{'committed_cycles':0} for _ in range(4)]
    threads=[Thread(target=base.writer,args=(cfg,db,first_id+1001+i,stop,errors,parts[i])) for i in range(4)]
    for t in threads:t.start()
    for t in threads:t.join()
    stats['committed_cycles']=sum(p['committed_cycles'] for p in parts)


def exact_reference(cfg,context,out):
    name,db,ids,queries,labels,meta=context;_,test=common.split_queries(queries);rows=[]
    with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
        configure(c);c.execute('SET statement_timeout=5000')
        for q in test:
            start=perf_counter();error=None
            try:
                found=c.execute('SELECT doc_id FROM vexdb_hybrid.bm25_search(%s,11)',(q[1],),prepare=True).fetchall()
                rank=[ids[d-1] for d, in found if ids[d-1]!=q[0]][:10]
            except psycopg.errors.QueryCanceled:
                rank=[];error='statement_timeout_5000ms'
            n,r=quality(rank,labels[q[0]])
            rows.append({'qid':q[0],'ranked':rank,'ndcg@10':n,'recall@10':r,
                         'elapsed_ms':(perf_counter()-start)*1000,'error':error})
    result={'queries':len(rows),'ndcg@10':float(np.mean([r['ndcg@10'] for r in rows])),
            'recall@10':float(np.mean([r['recall@10'] for r in rows])),
            'timeouts':sum(r['error'] is not None for r in rows),'per_query':rows,
            'timing_protocol':'one quality-reference sweep, not saturation QPS'}
    write_json(out/name/'exact-bm25-reference.json',result)
    return {k:v for k,v in result.items() if k!='per_query'}


def paired(out,state):
    result={};rng=np.random.default_rng(20261203)
    for name in state['profiles']:
        def read(mode):
            return {r['qid']:r for r in map(json.loads,(out/name/f'{mode}-clients1-repeat0.jsonl').read_text().splitlines())}
        ref=read('native100');result[name]={}
        for mode in ('impact_quality','impact_fast'):
            ours=read(mode);metrics={}
            for metric in ('ndcg@10','recall@10'):
                delta=np.array([ours[q][metric]-ref[q][metric] for q in sorted(ref)])
                samples=rng.choice(delta,(3000,len(delta))).mean(axis=1)
                metrics[metric]={'mean_delta':float(delta.mean()),'paired_bootstrap_95_ci':np.percentile(samples,[2.5,97.5]).tolist(),
                    'better':int(sum(delta>1e-12)),'worse':int(sum(delta < -1e-12))}
            result[name][mode]=metrics
    write_json(out/'paired-quality.json',result)


def measure_dataset(cfg,db,name,queries,ids,labels,clients,repeat,out,mode,call,setup,minimum=2048):
    target=out/name;target.mkdir(exist_ok=True)
    r=common.bench.measure(cfg,db,mode,queries,ids,labels,clients,repeat,target,minimum,
        call_fn=call,setup_fn=setup,returned_k=10)
    r['dataset']=name
    return r


def record_failure(out,state,exc):
    state.update(status='failed',error=repr(exc));checkpoint(out,state)
    try:report(out,state)
    except Exception as report_error:
        state['report_error']=repr(report_error);checkpoint(out,state)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--resume',action='store_true')
    parser.add_argument('--reuse-calibration',type=Path)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    job_lock=(out/'job.lock').open('a');fcntl.flock(job_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    source_files=[Path(__file__),ROOT/'hybrid_client/impact.py',*sorted((ROOT/'hybrid_client/sql').glob('impact_*.sql')),
        ROOT/'diagnostics/compare_hybrid_throughput.py',ROOT/'diagnostics/readiness_load_v2.py',
        ROOT/'diagnostics/load_accounting.py']
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    if (out/'summary.json').exists():
        if not args.resume:raise FileExistsError('Use --resume or a new directory')
        state=json.loads((out/'summary.json').read_text());assert state['source_sha256']==hashes,'Code changed; use a new result directory'
        assert state['status']!='complete';state.setdefault('previous_errors',[]).append(state.get('error'))
    else:
        state={'status':'waiting','stage':'waiting_for_runner_lock','started':now(),'source_sha256':hashes,
            'profiles':{},'inventory':{},'runs':[],'loads':[],'planned_runs':324,
            'client_module_sql_bytes':sum(p.stat().st_size for p in source_files if p.is_relative_to(ROOT/'hybrid_client')),
            'english_embedding_profile':json.loads((ROOT/'embedding-profile.json').read_text())}
        snapshots=out/'source';snapshots.mkdir(exist_ok=True)
        for p in source_files:
            dest=snapshots/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
        if args.reuse_calibration:
            previous_dir=args.reuse_calibration.resolve()
            previous=json.loads((previous_dir/'summary.json').read_text())
            for name,value in hashes.items():
                if name!='diagnostics/impact_trial.py':
                    assert previous['source_sha256'][name]==value,'Retrieval or measurement code changed; recalibration required'
            assert len(previous['profiles'])==9 and not previous['runs'],'Reuse only the frozen pre-evaluation calibration'
            state['profiles']=previous['profiles']
            state['calibration_reused_from']=str(previous_dir)
            state['original_frozen_profiles_sha256']=json.loads((previous_dir/'frozen-profiles.json').read_text())['sha256']
    (out/'runner.pid').write_text(str(os.getpid())+'\n');report(out,state)
    lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    cfg=settings();state.pop('error',None);state.update(status='running',stage='preparing');checkpoint(out,state)
    try:
        prepared_contexts=[]
        for name,source,ids,qs,labels,meta in contexts():
            target=out/name;target.mkdir(exist_ok=True);db='vexdb_impact_'+name.replace('-','_')+'_20261203'
            base.clone(cfg,source,db)
            with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
                assert c.execute('SELECT count(*) FROM vexdb_hybrid.docs').fetchone()[0]==len(ids)
                before=c.execute('SELECT pg_database_size(current_database())').fetchone()[0];start=perf_counter()
                installed=c.execute("SELECT to_regclass('vexdb_hybrid.impact_settings')").fetchone()[0] is not None
                if not installed:install_impact(c)
                c.execute('VACUUM (ANALYZE) vexdb_hybrid.postings')
                state['inventory'][name]={'database':db,'documents':len(ids),'unique_queries':len(qs),'reused_impact_schema':installed,
                    'installation_vacuum_seconds':perf_counter()-start,'database_bytes_before':before,
                    'database_bytes_after':c.execute('SELECT pg_database_size(current_database())').fetchone()[0],
                    'source_database':source,'source_database_bytes':c.execute('SELECT pg_database_size(%s)',(source,)).fetchone()[0],
                    'access_path':impact_status(c)}
            context=(name,db,ids,qs,labels,meta);prepared_contexts.append(context)
            if name not in state['profiles']:state['profiles'][name]=calibrate(cfg,context,out,state)
            else:
                cal,test=common.split_queries(qs);p=state['profiles'][name]
                assert (p['calibration_sha256'],p['evaluation_sha256'],p['corpus_ids_sha256'])==(common.digest(cal),common.digest(test),common.digest(ids))
                write_json(target/'calibration.json',p)
            checkpoint(out,state)
        frozen={name:{k:v[k] for k in ('quality','fast','deployment_policy','calibration_sha256','evaluation_sha256','corpus_ids_sha256')}
                for name,v in state['profiles'].items()}
        if 'original_frozen_profiles_sha256' in state:assert common.digest(frozen)==state['original_frozen_profiles_sha256']
        write_json(out/'frozen-profiles.json',{'sha256':common.digest(frozen),'frozen_at':now(),'profiles':frozen})
        for context in prepared_contexts:
            name,db,ids,qs,labels,meta=context;profile=state['profiles'][name];_,test=common.split_queries(qs);exclude={d:i+1 for i,d in enumerate(ids)}
            state['stage']='pool_diagnostics:'+name;report(out,state);pool_diagnostics(cfg,context,profile,out)
            if name not in state.setdefault('exact_bm25',{}):
                state['stage']='exact_bm25_reference:'+name;report(out,state)
                state['exact_bm25'][name]=exact_reference(cfg,context,out);report(out,state)
            def setup(c,mode):configure(c,profile['quality' if mode=='impact_quality' else 'fast']['ef'] if mode in ('impact_quality','impact_fast') else 64 if mode=='native64' else 100)
            def call(c,mode,q,docids):
                if mode in ('native100','native64'):return retrieve(c,None,q,docids,exclude)
                if mode=='current112':return [docids[h.doc_id-1] for h in search(c,q[2],q[1],options=SearchOptions(top_k=10),exclude_doc_id=exclude.get(q[0]))]
                if mode=='impact_bm25':return [docids[d-1] for d in search_lexical(c,q[1],options=LEXICAL,exclude_doc_id=exclude.get(q[0]))]
                return retrieve(c,profile['quality' if mode=='impact_quality' else 'fast'],q,docids,exclude)
            for repeat in range(3):
                for clients in ((1,16) if repeat%2==0 else (16,1)):
                    offset=(repeat+(clients==16))%len(MODES)
                    for mode in MODES[offset:]+MODES[:offset]:
                        if any((r['dataset'],r['mode'],r['clients'],r['repeat'])==(name,mode,clients,repeat) for r in state['runs']):continue
                        state['stage']=f'{name}:{mode}:{clients}:{repeat+1}';report(out,state)
                        r=measure_dataset(cfg,db,name,test,ids,labels,clients,repeat,out,mode,call,setup)
                        state['runs'].append(r);report(out,state)
        paired(out,state)
        for context in prepared_contexts:
            name,db,ids,qs,labels,meta=context
            if name not in ('quora','quora100k'):continue
            profile=state['profiles'][name];source=state['inventory'][name]['source_database']
            for mode in ('native100','impact_fast'):
                load_db='vexdb_impact_load_'+name+'_'+mode
                base.clone(cfg,source if mode=='native100' else db,load_db)
                action=None if mode=='native100' else profile['fast'];ef=100 if action is None else action['ef']
                seen=set();exclude={d:i+1 for i,d in enumerate(ids)}
                def execute(c,unused,q,docids):
                    if c not in seen:configure(c,ef);seen.add(c)
                    return retrieve(c,action,q,docids,exclude)
                for pattern in ('poisson','burst'):
                    key=(name,mode,pattern)
                    if any(tuple(r['key'])==key for r in state['loads']):continue
                    state['stage']='load:'+':'.join(key);report(out,state)
                    target=out/'loads'/name/mode/pattern
                    with psycopg.connect(**cfg,dbname=load_db,autocommit=True) as c:
                        configure(c,ef)
                        for q in qs[:64]:retrieve(c,action,q,ids,exclude)
                    r=load.run(cfg,load_db,ids,qs,mode,200,60,pattern,target,with_writer=True,execute_fn=execute,writer_fn=writer4)
                    r['key']=list(key);r['post_write_audit']=base.audit(cfg,load_db,len(ids))
                    if mode=='impact_fast':
                        with psycopg.connect(**cfg,dbname=load_db,autocommit=True) as c:
                            r['impact_length_mismatches']=c.execute('SELECT count(*) FROM vexdb_hybrid.postings p JOIN vexdb_hybrid.docs d USING(doc_id) WHERE p.impact_doc_len<>d.doc_len').fetchone()[0]
                    state['loads'].append(r);report(out,state)
        failures=[r['key'] for r in state['loads'] if not r['measurement_valid'] or not r['post_write_audit']['passed']
            or r['writer_errors'] or r['counts'].get('sql_errors',0) or r['counts'].get('rejected',0) or r.get('impact_length_mismatches',0)]
        state.update(status='complete_with_failures' if failures else 'complete',stage='complete',finished=now(),load_failures=failures);report(out,state)
    except BaseException as exc:
        record_failure(out,state,exc);raise


if __name__=='__main__':main()
