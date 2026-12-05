"""Calibrate retrieval budgets, freeze them, then benchmark held-out queries.

All development/evaluation code lives outside the lightweight SDK. A failed
quality/speed gate is reported, never replaced with a test-selected profile.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from dataclasses import asdict
import fcntl
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import numpy as np
import psycopg
import optimize_hybrid as opt
import compare_hybrid_throughput as bench
from hybrid_client import search,SearchOptions
from hybrid_client.budget import RetrievalBudget,configure_budget,search_budget
from sift_concurrency import settings,write_json,now
from standard_metrics import quality

MODES=('native100','native64','native_calibrated','current112','budget_selected')
METRICS=('ndcg@10','recall@10')
NATIVE_SQL='SELECT doc_id FROM vexdb_hybrid.docs ORDER BY embedding <=> %s::floatvector LIMIT 11'


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def split_queries(prepared):
    # Alternating a hash-sorted list gives exactly balanced, reproducible folds.
    ordered=sorted(prepared,key=lambda q:hashlib.sha256(('budget-v1:'+q[0]).encode()).hexdigest())
    return ordered[::2],ordered[1::2]


def actions():
    result=[{'kind':'native','ef_search':ef} for ef in (20,40,64,100)]
    for ef,k in ((20,20),(40,20),(40,40),(64,40),(64,60),(100,60),(100,100)):
        for norm,weights in (('window',(.1,.3)),('saturated_cosine',(.025,.05,.1))):
            for weight in weights:
                result.append({'kind':'hybrid',**asdict(RetrievalBudget(ef,k,weight,norm))})
    return result


def setup(c,action):
    c.execute('SET plan_cache_mode=force_generic_plan')
    c.execute("SELECT set_config('vexdb.ef_search',%s,false)",(str(action['ef_search']),))


def execute(c,action,q,ids,exclude):
    if action['kind']=='native':
        return [ids[d-1] for d, in c.execute(NATIVE_SQL,(q[2],),prepare=True).fetchall()
                if ids[d-1]!=q[0]][:10]
    budget=RetrievalBudget(**{k:v for k,v in action.items() if k!='kind'})
    return [ids[d-1] for d in search_budget(c,q[2],q[1],budget=budget,
                                          exclude_doc_id=exclude.get(q[0]))]


def calibrate(cfg,context,out,state):
    name,db,ids,prepared,labels,meta=context
    calibration,test=split_queries(prepared);exclude={d:i+1 for i,d in enumerate(ids)}
    candidates=actions();rows=[]
    order=np.random.default_rng(20261203).permutation(len(candidates))
    with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
        opt.configure(c)
        for index in order:
            action=candidates[int(index)];setup(c,action)
            for q in calibration[:4]:execute(c,action,q,ids,exclude)
            times=[];scores=[]
            for q in calibration:
                start=perf_counter();ranked=execute(c,action,q,ids,exclude)
                times.append((perf_counter()-start)*1000)
                assert len(ranked)==10 and len(set(ranked))==10 and q[0] not in ranked
                scores.append(quality(ranked,labels[q[0]]))
            rows.append({'action':action,'ndcg@10':float(np.mean([s[0] for s in scores])),
                'recall@10':float(np.mean([s[1] for s in scores])),
                'median_ms':float(np.median(times)),'p95_ms':float(np.percentile(times,95))})
            state['stage']=f'calibration:{name}:{len(rows)}/{len(candidates)}';save(out,state)
    reference=next(r for r in rows if r['action']=={'kind':'native','ef_search':100})
    default=next(r for r in rows if r['action']=={'kind':'native','ef_search':64})
    def eligible(r):
        return all(r[m]+1e-12>=max(reference[m],default[m]) for m in METRICS)
    qualifying=[r for r in rows if eligible(r)]
    # If neither native reference dominates both metrics, keep ef100 rather than
    # silently relaxing the threshold. This can fail on held-out queries too.
    native=[r for r in qualifying if r['action']['kind']=='native']
    best_native=min(native,key=lambda r:r['median_ms']) if native else reference
    best=min(qualifying,key=lambda r:r['median_ms']) if qualifying else reference
    # A hybrid must have measured calibration speed headroom; no quality oracle
    # is used at query time and no test qrels are consulted for selection.
    selected=best if best['median_ms']<=reference['median_ms']*.95 else reference
    result={'dataset':name,'database':db,'documents':len(ids),'metadata':meta,
        'calibration_qids':[q[0] for q in calibration],'evaluation_qids':[q[0] for q in test],
        'calibration_fingerprint':digest(calibration),'evaluation_fingerprint':digest(test),
        'corpus_id_fingerprint':digest(ids),'rows':rows,'selected':selected['action'],
        'native_calibrated':best_native['action'],'selection_consulted_test_qrels':False,
        'selection_rule':'both calibration quality metrics >= native100 and native64; fastest median; >=5% latency headroom vs native100 else native100',
        'calibration_qualifying_configurations':len(qualifying)}
    write_json(out/name/'calibration.json',result)
    return result


def aggregates(out,state):
    result=[]
    for name in state['profiles']:
        for clients in (1,16):
            for mode in MODES:
                runs=[r for r in state['runs'] if (r['dataset'],r['clients'],r['mode'])==(name,clients,mode)]
                if not runs:continue
                lat=[]
                for r in runs:
                    with np.load(out/name/f'{mode}-clients{clients}-repeat{r["repeat"]}.npz') as z:
                        lat.extend(z['latency_ms'].tolist())
                result.append({'dataset':name,'mode':mode,'clients':clients,'rounds':len(runs),
                    'qps':sum(r['requests'] for r in runs)/sum(r['wall_seconds'] for r in runs),
                    'p95_ms':float(np.percentile(lat,95)),
                    **{m:float(np.mean([r[m] for r in runs])) for m in METRICS}})
    return result


def save(out,state):
    write_json(out/'summary.json',state)


def report(out,state):
    rows=aggregates(out,state);state['aggregates']=rows;save(out,state)
    lines=['# ANN预算与小窗口混合：原生同轮对照','',
        f'状态：{state["status"]}；阶段：{state["stage"]}；更新：{now()}。','',
        '六个既有BEIR固定子集，加Quora100k规模组。不是完整BEIR：既有语料子集保留已知相关文档，不能外推完整库表现。BGE-base-en-v1.5、128 tokens、768维及上游原生图索引不变。',
        '所有方法只返回Top10 ID，1/16并发、3轮，每轮至少2048请求。native100为历史ef=100基线，native64为源码默认ef=64，native_calibrated为同样校准规则下的原生预算。current112为原1.12 ANN100/BM25前50/权重0.3 API。',
        '每个语料按qid哈希排序后交替分成校准/评估两半。只根据校准集选预算；所有配置在评测前冻结。budget_selected允许明确回退为纯向量；不声称回退路径是混合算法收益。项目之前已使用这些公开数据开发，因此本轮留出不能等同全新盲测。',
        '原生与新预算路径都使用generic plan；旧current112函数仍保留其内部custom plan。配置连接时设置ef，运行期间ef固定，不存在逐请求额外SET。计时包含SQL、传输、Top10取回及客户端映射，不含模型/分词、连接建立和预热。质量在同一留出查询上计算。',
        '小窗口全量BM25融合压缩ANN及补分工作量；无新模型、索引、C++修改。窗口归一化或余弦+饱和BM25均由校准选择。近似预算不保证逐查询相关性不降。', '',
        '| 数据集 | 并发 | 方法 | 完成轮数 | QPS | P95 ms | nDCG@10 | Recall@10 |',
        '|---|---:|---|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'| {r["dataset"]} | {r["clients"]} | {r["mode"]} | {r["rounds"]}/3 | {r["qps"]:.1f} | {r["p95_ms"]:.2f} | {r["ndcg@10"]:.5f} | {r["recall@10"]:.3%} |')
    lines+=['','以下只对完成三轮的组判定，不将未完成结果视为优势。','',
        '实质性能优势门槛：QPS至少提高5%、P95至少降低5%，同时两项质量观测值不低于基线；小于5%的波动不判为达标。','',
        '| 数据集 | 并发 | 相对native100 QPS | P95变化 | nDCG差值 | Recall差值 | 四项同时达标 | 超过native64 | 超过校准原生 |',
        '|---|---:|---:|---:|---:|---:|---|---|---|']
    gates=[]
    for name in state['profiles']:
        for clients in (1,16):
            group={r['mode']:r for r in rows if r['dataset']==name and r['clients']==clients and r['rounds']==3}
            if not all(m in group for m in ('native100','native64','native_calibrated','budget_selected')):continue
            ours=group['budget_selected'];ref=group['native100'];default=group['native64']
            def passes(b):
                return all(ours[m]+1e-12>=b[m] for m in METRICS) and ours['qps']>=b['qps']*1.05 and ours['p95_ms']<=b['p95_ms']*.95
            gates.append({'dataset':name,'clients':clients,'passed_vs_native100':passes(ref),
                'passed_vs_native64':passes(default),'passed_vs_calibrated_native':passes(group['native_calibrated']),
                'selected_kind':state['profiles'][name]['selected']['kind'],'qps_ratio':ours['qps']/ref['qps'],
                'p95_ratio':ours['p95_ms']/ref['p95_ms'],
                **{m+'_delta':ours[m]-ref[m] for m in METRICS}})
            g=gates[-1]
            lines.append(f'| {name} | {clients} | {g["qps_ratio"]:.3f}× | {g["p95_ratio"]-1:+.1%} | {g["ndcg@10_delta"]:+.5f} | {g["recall@10_delta"]:+.3%} | {"是" if passes(ref) else "否"} | {"是" if passes(default) else "否"} | {"是" if g["passed_vs_calibrated_native"] else "否"} |')
    state['gates']=gates
    # Do not count Quora twice in the cross-domain macro average.
    macro=[]
    for clients in (1,16):
        gs=[g for g in gates if g['clients']==clients and g['dataset']!='quora100k']
        if len(gs)==6:
            macro.append({'clients':clients,'datasets':6,
                'ndcg@10_delta':float(np.mean([g['ndcg@10_delta'] for g in gs])),
                'recall@10_delta':float(np.mean([g['recall@10_delta'] for g in gs])),
                'qps_ratio_geomean':float(np.exp(np.mean(np.log([g['qps_ratio'] for g in gs])))),
                'p95_ratio_geomean':float(np.exp(np.mean(np.log([g['p95_ratio'] for g in gs])))),
                'all_datasets_passed':all(g['passed_vs_native100'] for g in gs)})
    state['macro']=macro
    lines+=['','六领域宏平均及相对性能几何平均（Quora100k单列）：','```json',
            json.dumps(macro,ensure_ascii=False,indent=2),'```','',
            '质量差值是观测值，不代表统计显著。paired-quality.json报告逐查询配对bootstrap的95%区间，跨零不能宣称显著提升。吞吐只对同轮同环境比较；若检测到睡眠时钟异常，本轮中止为无效。',
            '默认正式API不自动切换。任何数据集未同时达标均如实保留，不在评估集上重新选参。SIFT仅向量不能评BM25；中文MIRACL不使用本轮英文模型混测。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n');save(out,state)


def paired_quality(out,state):
    results={};rng=np.random.default_rng(20261203)
    for name in state['profiles']:
        root=out/name
        def read(mode):
            return {r['qid']:r for r in (json.loads(line) for line in
                (root/f'{mode}-clients1-repeat0.jsonl').read_text().splitlines())}
        a=read('budget_selected');b=read('native100');qids=sorted(a)
        metrics={}
        for m in METRICS:
            diffs=np.array([a[q][m]-b[q][m] for q in qids]);samples=rng.choice(diffs,(3000,len(diffs))).mean(axis=1)
            metrics[m]={'mean_delta':float(diffs.mean()),'paired_bootstrap_95_ci':np.percentile(samples,[2.5,97.5]).tolist(),
                        'better_queries':int(sum(diffs>1e-12)),'worse_queries':int(sum(diffs < -1e-12)),
                        'equal_queries':int(sum(abs(diffs)<=1e-12))}
        results[name]={'evaluation_queries':len(qids),'metrics':metrics}
    write_json(out/'paired-quality.json',results)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Use a new output directory')
    state={'status':'waiting','stage':'waiting_for_runner_lock','started':now(),'profiles':{},'runs':[],
        'planned_runs':210,'embedding_profile':json.loads((ROOT/'embedding-profile.json').read_text()),
        'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__),ROOT/'hybrid_client/budget.py',ROOT/'hybrid_client/sql/budget.sql',
             ROOT/'diagnostics/compare_hybrid_throughput.py')}}
    (out/'runner.pid').write_text(str(os.getpid())+'\n');save(out,state)
    lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    state.update(status='running',stage='preparing');save(out,state);cfg=settings()
    try:
        contexts=[]
        for name in opt.BENCHMARKS:
            ids,prepared,labels,meta=opt.inputs(name)
            contexts.append((name,'vexdb_bound113_'+name.replace('-','_'),ids,prepared,labels,meta))
        scale=json.loads((ROOT/'diagnostics/results/readiness-20261202/scale100k/context.json').read_text())
        _,_,labels,meta=opt.load_dataset('quora',100000,300)
        contexts.append(('quora100k','vexdb_engineering113',scale['ids'],[tuple(q) for q in scale['prepared']],labels,meta))
        for context in contexts:
            name,db,ids,prepared,labels,meta=context;(out/name).mkdir(exist_ok=True)
            with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
                n=c.execute('SELECT count(*) FROM vexdb_hybrid.docs').fetchone()[0]
                if n!=len(ids):raise RuntimeError('Corpus mismatch')
                state.setdefault('inventory',{})[name]={'documents':n,'unique_queries':len(prepared),
                    'database_bytes':c.execute('SELECT pg_database_size(current_database())').fetchone()[0],
                    'server_version':c.execute('SELECT version()').fetchone()[0],
                    'extension_version':c.execute("SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'").fetchone()[0],
                    'index_sizes':c.execute("SELECT indexrelname,pg_relation_size(indexrelid) FROM pg_stat_user_indexes WHERE schemaname='vexdb_hybrid'").fetchall()}
            state['profiles'][name]=calibrate(cfg,context,out,state);save(out,state)
        frozen={name:{k:p[k] for k in ('selected','native_calibrated','calibration_fingerprint','evaluation_fingerprint','corpus_id_fingerprint')}
                for name,p in state['profiles'].items()}
        state['frozen_profile_sha256']=digest(frozen)
        write_json(out/'frozen-profiles.json',{'sha256':digest(frozen),'profiles':frozen,'frozen_at':now()})
        state['stage']='benchmarking';report(out,state)
        for name,db,ids,prepared,labels,meta in contexts:
            _,test=split_queries(prepared);profile=state['profiles'][name];exclude={d:i+1 for i,d in enumerate(ids)}
            mapped={'native100':{'kind':'native','ef_search':100},'native64':{'kind':'native','ef_search':64},
                    'native_calibrated':profile['native_calibrated'],'budget_selected':profile['selected']}
            def configure(c,mode):setup(c,mapped.get(mode,{'ef_search':100}))
            def call(c,mode,q,docids):
                if mode=='current112':
                    return [docids[h.doc_id-1] for h in search(c,q[2],q[1],options=SearchOptions(top_k=10),exclude_doc_id=exclude.get(q[0]))]
                return execute(c,mapped[mode],q,docids,exclude)
            for repeat in range(3):
                for clients in ((1,16) if repeat%2==0 else (16,1)):
                    offset=(repeat+(clients==16))%len(MODES)
                    for mode in MODES[offset:]+MODES[:offset]:
                        state['stage']=f'{name}:{mode}:{clients}:{repeat+1}';save(out,state)
                        r=bench.measure(cfg,db,mode,test,ids,labels,clients,repeat,out/name,2048,
                            call_fn=call,setup_fn=configure,returned_k=10)
                        r['dataset']=name;state['runs'].append(r);report(out,state)
        paired_quality(out,state)
        state.update(status='complete',stage='complete',finished=now());report(out,state)
    except BaseException as exc:
        state.update(status='failed',error=repr(exc));report(out,state);raise


if __name__=='__main__':main()
