"""Audit completed budget trials without selecting new test-set parameters."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
RESULTS=ROOT/'diagnostics/results'


def main():
    primary=RESULTS/'budget-trial-20261203'
    extra=RESULTS/'budget-all-tracks-20261203'
    a=json.loads((primary/'summary.json').read_text())
    b=json.loads((extra/'summary.json').read_text())
    assert a['status']==b['status']=='complete'
    assert (len(a['runs']),len(b['runs']),len(b['vector_runs']))==(210,60,36)
    profiles=a['profiles']|b['profiles']
    rows=a['aggregates']+b['text_aggregates']
    audits=[]
    for name,profile in profiles.items():
        root=primary if name in a['profiles'] else extra
        identical_to_calibrated=True
        for clients in (1,16):
            for repeat in range(3):
                def rankings(mode):
                    path=root/name/f'{mode}-clients{clients}-repeat{repeat}.jsonl'
                    return {r['qid']:r['ranked'] for r in map(json.loads,path.read_text().splitlines())}
                assert set(rankings('native100'))==set(profile['evaluation_qids'])
                identical_to_calibrated &= rankings('budget_selected')==rankings('native_calibrated')
        for clients in (1,16):
            group={r['mode']:r for r in rows if r['dataset']==name and r['clients']==clients}
            assert all(r['rounds']==3 for r in group.values()) and len(group)==5
            ours=group['budget_selected'];ref=group['native100']
            metrics={m:ours[m]-ref[m] for m in ('ndcg@10','recall@10')}
            audits.append({'dataset':name,'clients':clients,'selected':profile['selected'],
                'same_action_as_calibrated_native':profile['selected']==profile['native_calibrated'],
                'all_six_groups_same_rankings_as_calibrated_native':identical_to_calibrated,
                'quality_deltas':metrics,'qps_ratio':ours['qps']/ref['qps'],
                'p95_ratio':ours['p95_ms']/ref['p95_ms'],
                'observed_gate_vs_native100':min(metrics.values())>=-1e-12 and ours['qps']>=ref['qps']*1.05 and ours['p95_ms']<=ref['p95_ms']*.95,
                'hybrid_algorithm_gain_demonstrated':False})
    lines=['# 306组同轮结果核对','',
        '全部完成：英文210组、中文60组、纯向量36组。没有重选留出集参数，没有更改原始结果。',
        '结论：速度有提升，但尚不满足全部数据集两项质量不退、QPS提高、P95降低的目标。九个文本场景的冻结配置全部选择了原生向量预算回退，因此不能把收益归于BM25混合索引。',
        '预算组与校准原生组采用相同配置，九个文本场景六个并发/轮次组合的逐查询Top10均一致。二者的QPS/P95差异属于相同检索实现的测量差异，不能被原汇总表的性能门槛解释为新的算法收益。','',
        '下表16客户端，三轮合并；数值顺序为原生ef=100 → 冻结预算。文本质量仅使用qid哈希留出的评估半集。输入为既有固定语料子集，不是完整BEIR；计时不含embedding和分词。','',
        '| 数据集 | ef | nDCG@10 | Recall@10 | QPS | P95 ms | 四项观测达标 |',
        '|---|---:|---:|---:|---:|---:|---|']
    for name in profiles:
        group={r['mode']:r for r in rows if r['dataset']==name and r['clients']==16}
        ref=group['native100'];ours=group['budget_selected']
        audit=next(r for r in audits if r['dataset']==name and r['clients']==16)
        lines.append(f'| {name} | 100→{profiles[name]["selected"]["ef_search"]} | {ref["ndcg@10"]:.5f}→{ours["ndcg@10"]:.5f} | {ref["recall@10"]:.3%}→{ours["recall@10"]:.3%} | {ref["qps"]:.0f}→{ours["qps"]:.0f} | {ref["p95_ms"]:.2f}→{ours["p95_ms"]:.2f} | {"是" if audit["observed_gate_vs_native100"] else "否"} |')
    lines+=['','NFCorpus、Quora100k、MIRACL100k两项质量均下降；FiQA使用与基线相同的ef100，速度未达到实质改善门槛。ArguAna、SCIDOCS、TREC-COVID、Quora20k和MIRACL10k满足本轮观测门槛，但不是BM25算法优势或独立业务泛化保证。','',
        '英文六领域宏平均：','',
        '| 并发 | 原生nDCG@10 | 预算nDCG@10 | 原生Recall@10 | 预算Recall@10 | QPS比几何平均 | P95比几何平均 |',
        '|---:|---:|---:|---:|---:|---:|---:|']
    for clients in (1,16):
        ref=[r for r in a['aggregates'] if r['clients']==clients and r['mode']=='native100' and r['dataset']!='quora100k']
        ours=[r for r in a['aggregates'] if r['clients']==clients and r['mode']=='budget_selected' and r['dataset']!='quora100k']
        macro=next(r for r in a['macro'] if r['clients']==clients)
        lines.append(f'| {clients} | {np.mean([r["ndcg@10"] for r in ref]):.5f} | {np.mean([r["ndcg@10"] for r in ours]):.5f} | {np.mean([r["recall@10"] for r in ref]):.3%} | {np.mean([r["recall@10"] for r in ours]):.3%} | {macro["qps_ratio_geomean"]:.3f}× | {macro["p95_ratio_geomean"]:.3f}× |')
    lines+=['','正式1.12混合接口与原生的16并发对照：','',
        '| 数据集 | nDCG@10 原生→混合 | Recall@10 原生→混合 | QPS 原生→混合 | P95 ms 原生→混合 |',
        '|---|---:|---:|---:|---:|']
    for name in profiles:
        group={r['mode']:r for r in rows if r['dataset']==name and r['clients']==16};ref=group['native100'];ours=group['current112']
        lines.append(f'| {name} | {ref["ndcg@10"]:.5f}→{ours["ndcg@10"]:.5f} | {ref["recall@10"]:.3%}→{ours["recall@10"]:.3%} | {ref["qps"]:.0f}→{ours["qps"]:.0f} | {ref["p95_ms"]:.2f}→{ours["p95_ms"]:.2f} |')
    lines+=['','纯向量回归，16并发、三轮；原始1.2 → 本地1.12向量回退，ef均为100。没有文本相关性标注，nDCG不适用。','',
        '| 数据集 | Recall@10 两组相同 | QPS | P95 ms | Top10一致性 |','|---|---:|---:|---:|---|']
    for name in ('sift','dbpedia','catalog'):
        group={r['mode']:r for r in b['vector_aggregates'] if r['dataset']==name and r['clients']==16}
        ref=group['original12'];ours=group['extension112_vector_fallback']
        parity=json.loads((extra/name/'parity.json').read_text());assert all(r['identical_top10'] for r in parity)
        lines.append(f'| {name} | {ref["recall@10"]:.3%} | {ref["qps"]:.0f}→{ours["qps"]:.0f} | {ref["p95_ms"]:.2f}→{ours["p95_ms"]:.2f} | 6/6组一致 |')
    lines+=['','原生与扩展回退的向量算法和动态库相同，本轮三个向量场景的扩展组均更慢。这是实际观测，不能承诺扩展必然加速，也不能仅凭这轮差异归因于未修改的算法。',
        '后续应保留本轮作为失败/权衡证据；不得用评估集挑选更有利参数后仍称留出。若继续研究，需要在新的开发协议中改进执行结构，并重新冻结参数、重新做独立评估。默认配置不变。']
    (extra/'audited-results.md').write_text('\n'.join(lines)+'\n')
    (extra/'audit.json').write_text(json.dumps({'status':'passed','completed_runs':306,'text_profiles':audits,
        'goal_achieved':False,'hybrid_algorithm_gain_demonstrated':False,'raw_results_preserved':True},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'audit_passed':True,'completed_runs':306,'goal_achieved':False,'report':str(extra/'audited-results.md')},ensure_ascii=False))


if __name__=='__main__':main()
