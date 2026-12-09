"""Audit staged optimization evidence, without selecting on evaluation labels."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import numpy as np
import optimize_hybrid as opt
from budget_trial import split_queries
from preserved_trial import rank,branch
from standard_metrics import quality
from sift_concurrency import write_json


def paired(a,b,rng):
    diff=np.asarray(a)-np.asarray(b)
    samples=diff[rng.integers(0,len(diff),(5000,len(diff)))].mean(axis=1)
    return {'mean_delta':float(diff.mean()),'ci95':np.percentile(samples,[2.5,97.5]).tolist()}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path);args=parser.parse_args();out=args.output
    state=json.loads((out/'summary.json').read_text());assert state['status']=='complete',state['status']
    rng=np.random.default_rng(20261206);result={}
    lines=['# 工程优化审计','',
        '参数仅由校准集选定；以下是留出开发评估，不重新选参数。质量区间为逐查询配对bootstrap 5000次。',
        '性能为本机闭环单/16客户端，每方法三轮，不含embedding推理。候选池诊断、EXPLAIN和Top10计时分开。','',
        '| 数据集 | 方法 | nDCG@10 | Recall@10 |','|---|---|---:|---:|']
    for name,profile in state['profiles'].items():
        ids,qs,labels,_=opt.inputs(name);_,test=split_queries(qs)
        assert [q[0] for q in test]==profile['evaluation_qids']
        pools=json.loads((out/name/'evaluation-pools.json').read_text())['pools']
        mode,weight=profile['selected_key'].split(':w');weight=float(weight)
        rankings={
            'native100':[branch(r,3,6)[:10] for r in pools['exact_rrf100']],
            'exact_bm25':[branch(r,4,7)[:10] for r in pools['exact_rrf100']],
            'selected':[rank(r,weight) for r in pools[mode]],
            'rrf100_equal':[rank(r,.5) for r in pools['impact_rrf100']],
            'cross100_equal':[rank(r,.5) for r in pools['impact_cross100']],
        }
        timed=[r for run in state['runs'] if run['dataset']==name and run['mode']=='previous_fast' for r in json.loads((out/run['raw_file']).read_text())]
        old={r['qid']:r['ids'] for r in timed};assert set(old)=={q[0] for q in test}
        rankings['previous_fast']=[old[q[0]] for q in test]
        scores={key:np.asarray([quality([ids[d-1] for d in ranked],labels[q[0]]) for q,ranked in zip(test,rs,strict=True)]) for key,rs in rankings.items()}
        comparisons={baseline:{metric:paired(scores['selected'][:,i],scores[baseline][:,i],rng) for i,metric in enumerate(('ndcg@10','recall@10'))} for baseline in ('native100','exact_bm25','previous_fast')}
        means={key:score.mean(axis=0).tolist() for key,score in scores.items()}
        perf={}
        for clients in (1,16):
            perf[str(clients)]={}
            for mode_ in ('native100','previous_fast','impact_rrf100','impact_cross100','selected'):
                runs=[r for r in state['runs'] if (r['dataset'],r['clients'],r['mode'])==(name,clients,mode_)]
                assert len(runs)==3
                raw=[r for run in runs for r in json.loads((out/run['raw_file']).read_text())]
                assert len(raw)==sum(r['requests'] for r in runs)
                perf[str(clients)][mode_]={'qps':sum(r['requests'] for r in runs)/sum(r['wall_seconds'] for r in runs),
                    'p95_ms':float(np.percentile([r['latency_ms'] for r in raw],95))}
        pool_means={k:v['mean'] for k,v in json.loads((out/name/'pool-diagnostics.json').read_text()).items()}
        # Oracle Top10 separates missing candidates from fusion failures.
        oracle={}
        for config,rows_list in pools.items():
            ideal_rankings=[]
            for q,rows in zip(test,rows_list,strict=True):
                ideal_rankings.append(sorted((r[0] for r in rows),key=lambda d:(-labels[q[0]].get(ids[d-1],0),d))[:10])
            oracle[config]=np.mean([quality([ids[d-1] for d in ranked],labels[q[0]]) for q,ranked in zip(test,ideal_rankings,strict=True)],axis=0).tolist()
        gates={}
        for clients in ('1','16'):
            p=perf[clients];gates[clients]={}
            for baseline in ('native100','previous_fast'):
                quality_pass=all(np.array(means['selected'])>=np.array(means[baseline])-1e-12)
                latency_pass=p['selected']['p95_ms']<=p[baseline]['p95_ms']*.95
                qps_pass=p['selected']['qps']>=p[baseline]['qps']*1.05
                gates[clients][baseline]={'quality_pass':bool(quality_pass),'p95_minus5pct':bool(latency_pass),'qps_plus5pct':bool(qps_pass),
                    'all_pass':bool(quality_pass and latency_pass and qps_pass)}
        result[name]={'selected_options':profile['options'],'calibration_eligible':profile['eligible_count']>0,
            'quality':means,'paired_quality':comparisons,'pool_means':pool_means,'oracle_top10_quality':oracle,'performance':perf,'gates':gates,
            'deployment':'candidate only; no default switch' if any(g['native100']['all_pass'] for g in gates.values()) else 'keep existing default; no combined quality/speed win over native100'}
        for mode_,metrics_ in means.items():lines.append(f'| {name} | {mode_} | {metrics_[0]:.5f} | {metrics_[1]:.3%} |')
    lines+=['','选中配置相对原生向量的质量变化（百分点，95%配对区间）：','',
        '| 数据集 | nDCG变化 | Recall变化 |','|---|---:|---:|']
    for name,r in result.items():
        cells=[]
        for key in ('ndcg@10','recall@10'):
            v=r['paired_quality']['native100'][key];lo,hi=v['ci95'];cells.append(f'{100*v["mean_delta"]:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]')
        lines.append(f'| {name} | '+ ' | '.join(cells)+' |')
    lines+=['','三轮性能汇总：','','| 数据集 | 并发 | 方法 | QPS | P95 ms |','|---|---:|---|---:|---:|']
    for name,r in result.items():
        for clients,p in r['performance'].items():
            for mode_,v in p.items():lines.append(f'| {name} | {clients} | {mode_} | {v["qps"]:.1f} | {v["p95_ms"]:.2f} |')
    lines+=['','部署判定：每个域分别检查质量不降、QPS至少+5%、P95至少-5%；质量区间另外报告，观测达标不等同统计显著或生产就绪。','']
    for name,r in result.items():
        passed=[c for c,g in r['gates'].items() if g['native100']['all_pass']]
        lines.append(f'- {name}：'+('相对native100观测门槛通过，并发'+','.join(passed) if passed else '未同时达到质量与速度门槛，保留原默认路径')+'。')
    lines+=['','阶段诊断：CTE时间是包含子工作的执行节点耗时，不能相加。以下对每配置5个查询取节点时间×loops的均值，单位ms，仅定位瓶颈；原始计划含缓冲区读数。','',
        '| 数据集 | 方法 | 执行总时 | ANN节点 | 倒排候选节点 | 词法补分节点 | 全池补分节点 |','|---|---|---:|---:|---:|---:|']
    for name in result:
        data=json.loads((out/name/'stage-plans.json').read_text())['modes']
        for mode_,rows in data.items():
            def mean_node(key):
                return np.mean([sum((n['Actual Total Time'] or 0)*(n['Actual Loops'] or 0) for n in r['cte_nodes'] if n['Subplan Name']=='CTE '+key) for r in rows])
            lines.append(f'| {name} | {mode_} | {np.mean([r["execution_ms"] for r in rows]):.2f} | {mean_node("ann"):.2f} | {mean_node("impact_hits"):.2f} | {mean_node("lexical_scores"):.2f} | {mean_node("complete_bm"):.2f} |')
    write_json(out/'audited-results.json',result);(out/'audited-summary.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({n:{'quality':r['quality'],'gates':r['gates']} for n,r in result.items()},ensure_ascii=False))


if __name__=='__main__':main()
