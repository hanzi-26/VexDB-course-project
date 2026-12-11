"""Summarize actual access-cost trial evidence, including failed gates."""
import json,sys
from pathlib import Path
import numpy as np


def historical_baselines():
    source=Path(__file__).resolve().parent/'results/unified-retrieval-20261206'
    if not (source/'summary.json').exists():return [],[]
    old=json.loads((source/'summary.json').read_text());assert old['status']=='complete'
    rows=[]
    for a in old['aggregates']:
        if a['mode'] not in ('native64','embedding100','exact_bm25','original_hybrid'):continue
        rs=[r for r in old['runs'] if (r['dataset'],r['clients'],r['mode'])==(a['dataset'],a['clients'],a['mode'])]
        raw=[v for r in rs for v in json.loads((source/r['raw_file']).read_text())]
        rows.append({**a,**{f'p{p}_ms':float(np.percentile([r['latency_ms'] for r in raw],p)) for p in (50,95,99)}})
    lines=['','## 历史完整基线参考（2026-12-06，独立轮次）','',
        '下表按用户要求保留原生VexDB、纯embedding、纯BM25和原始混合的完整参考。使用六域同一留出查询与既有语料；每方法3轮、每轮每条查询一次，属于短测。P50/P99从该轮逐请求原始数据重新汇总，没有补造新计时。它与本轮的请求预算、运行时段不同，不能把跨轮QPS差值归因于本轮优化；只把本轮同场original作为速度增益基线。',
        '纯BM25是本项目精确B-tree postings实现；原生ef64与纯embedding ef100使用同一BGE缓存，仅ANN预算不同。不含分词和embedding推理。SciFact不在这一历史统一三路对照中。']
    for clients in (1,16):
        lines+=['',f'### {clients} 客户端','', '| 数据集 | 方法 | nDCG@10 | Recall@10 | QPS | P50 ms | P95 ms | P99 ms |','|---|---|---:|---:|---:|---:|---:|---:|']
        for r in rows:
            if r['clients']==clients:
                lines.append(f'| {r["dataset"]} | {r["label"]} | {r["ndcg@10"]:.5f} | {r["recall@10"]:.3%} | {r["qps"]:.1f} | {r["p50_ms"]:.2f} | {r["p95_ms"]:.2f} | {r["p99_ms"]:.2f} |')
    return rows,lines


def main():
    out=Path(sys.argv[1]).resolve()
    state=json.loads((out/'summary.json').read_text());frozen=json.loads((out/'frozen-policy.json').read_text())
    aggregates=[]
    for dataset in state['quality']:
        for clients in (1,16):
            methods={}
            for method in ('original','doc_batch','adaptive'):
                rs=[r for r in state['runs'] if (r['dataset'],r['clients'],r['path'])==(dataset,clients,method)]
                if len(rs)!=3:continue
                raw=[v for r in rs for v in json.loads((out/r['raw_file']).read_text())]
                methods[method]={'qps':sum(r['requests'] for r in rs)/sum(r['wall_seconds'] for r in rs),
                    'requests':len(raw),'round_qps':[r['qps'] for r in rs],
                    **{f'p{p}_ms':float(np.percentile([r['latency_ms'] for r in raw],p)) for p in (50,95,99)}}
            if len(methods)!=3:continue
            base=methods['original']
            for method,v in methods.items():
                v['qps_change_pct']=(v['qps']/base['qps']-1)*100
                v['p95_change_pct']=(v['p95_ms']/base['p95_ms']-1)*100
                v['performance_gate_pass']=v['qps']>=base['qps']*1.05 and v['p95_ms']<=base['p95_ms']*.95 and v['p99_ms']<=base['p99_ms']
            aggregates.append(dict(dataset=dataset,clients=clients,quality=state['quality'][dataset],methods=methods))
    cal_mode=state.get('calibration_session_plan_cache_mode',frozen.get('calibration_session_plan_cache_mode','force_custom_plan'))
    timing_mode=state.get('timing_session_plan_cache_mode','force_generic_plan')
    consistent=cal_mode==timing_mode
    history,history_lines=historical_baselines()
    result={'status':state['status'],'calibration_session_plan_cache_mode':cal_mode,'timing_session_plan_cache_mode':timing_mode,
        'calibration_protocol_consistent':consistent,'contexts':aggregates,'gates':{m:sum(r['methods'][m]['performance_gate_pass'] for r in aggregates) for m in ('doc_batch','adaptive')},
        'total_contexts':len(aggregates),'frozen_policy':frozen['policy'],'historical_baselines_separate_measurement':history,
        'high_round_variation':[dict(dataset=r['dataset'],clients=r['clients'],method=m,round_qps=v['round_qps'])
            for r in aggregates for m,v in r['methods'].items() if max(v['round_qps'])/min(v['round_qps'])>=1.25],
        'stable_release_approved':False}
    (out/'comparison.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    lines=['# 访问成本泛化实验（2026-12-11）','',
        f'执行状态：{state["status"]}。自适应方案通过 {result["gates"]["adaptive"]}/{len(aggregates)} 个性能场景；固定 doc_batch 通过 {result["gates"]["doc_batch"]}/{len(aggregates)} 个。',
        '性能门槛同时要求：QPS至少提高5%、P95至少降低5%、P99不变差。正确性检查通过不代表性能或稳定版准入通过。',
        f'外层会话计划缓存：校准{cal_mode}、压测{timing_mode}；协议一致={consistent}。服务端函数内部均固定force_custom_plan。'+('' if consistent else '该首轮协议缺陷保留为诊断证据，不用于路由准入；修正轮须重新校准、冻结和验证。'),'',
        '## 方法与实验边界','',
        '只更改BM25物理访问计划：原始point/forward，或按候选doc_id批量读取倒排记录。ANN100、BM25前50、ef100、融合权重0.3、归一化和同分顺序全部保持原1.12 balanced。',
        '规则不含数据集名称：已知查询词数量 × 阈值 >= 候选文档平均token长度时使用doc_batch，否则使用原始point/forward。统计来自同一SQL语句中的候选和词项CTE，无额外客户端RPC或过期元数据缓存；路由、规划、未选分支的开销均计入最终计时。',
        f'六个已有数据集各最多32条校准查询，只用计时、候选长度与词项统计拟合两个阈值：{frozen["policy"]}。候选阈值预设为{list(frozen["grid"])}，额外预留{frozen["overhead_guard_ms"]}ms路由成本；损失按域等权，对退化加倍惩罚。DF和语料平均长度仅用于诊断，未增加预测参数。',
        '策略与生成SQL在评估前保存并验证哈希，未用留出标签或留出耗时重新选择。六域留出集此前已多次使用；SciFact也已在上一轮测过，本轮是外部复核，不是盲测。没有据此声称解决所有未知业务的路由问题。','',
        '## 校准域迁移诊断','',
        '留一域拟合只在校准样本上估算迁移趋势，没有运行路由SQL，其收益不含实际路由成本，不能当作最终QPS。','',
        '| 留出域 | point阈值 | forward阈值 | 选择batch/校准条数 | 估计延迟比 |','|---|---:|---:|---:|---:|']
    for d,v in frozen['leave_one_domain_out'].items():
        lines.append(f'| {d} | {v["policy"]["point"]} | {v["policy"]["forward"]} | {v["selected_doc_batch"]}/{v["queries"]} | {v["predicted_latency_ratio_excluding_router"]:.3f} |')
    lines+=['','## 相同质量验证','', '| 数据集 | 唯一查询 | nDCG@10（原始/新方案） | Recall@10（原始/新方案） | 实际路由查询数 |','|---|---:|---:|---:|---|']
    for d,q in state['quality'].items():
        lines.append(f'| {d} | {q["verified_queries"]} | {q["ndcg@10"]:.5f} | {q["recall@10"]:.3%} | {q["routes"]} |')
    lines+=['','逐查询核对Top10 ID、顺序、候选计数与BM25评估标志相同，三项分数绝对误差<1e-10；计时中的返回ID也再次核对。质量按唯一查询计算，不按重复请求加权。','',
        '## 实测性能','',
        'PG18/Linux ARM64；jit=off、ef_search=100、max_parallel_workers_per_gather=0、enable_seqscan=off。单/16客户端为闭环总QPS，单条SQL内部并行关闭。每方法每场景3轮、每轮512请求，轮换顺序；汇总QPS=总完成请求/总wall，P50/P95/P99合并原始请求。包含SQL、本机传输与客户端映射，不含分词和embedding推理。属于短测，不能替代长稳测试；本轮使用新建SciFact索引，不能把跨轮绝对值直接作同场对比。','',
        '| 数据集 | 并发 | 方法 | QPS | P50 ms | P95 ms | P99 ms | QPS变化 | P95变化 | 门槛 |','|---|---:|---|---:|---:|---:|---:|---:|---:|---|']
    for r in aggregates:
        for method,v in r['methods'].items():
            gate='参考' if method=='original' else ('通过' if v['performance_gate_pass'] else '未通过')
            lines.append(f'| {r["dataset"]} | {r["clients"]} | {method} | {v["qps"]:.1f} | {v["p50_ms"]:.2f} | {v["p95_ms"]:.2f} | {v["p99_ms"]:.2f} | {v["qps_change_pct"]:+.1f}% | {v["p95_change_pct"]:+.1f}% | {gate} |')
    if result['high_round_variation']:
        lines+=['','以下场景轮间QPS最大/最小>=1.25，属于明显波动；汇总门槛只描述这3轮，不能视作稳定收益或统计显著性：','']
        for v in result['high_round_variation']:
            lines.append(f'- {v["dataset"]} / {v["clients"]}客户端 / {v["method"]}：'+', '.join(f'{q:.1f}' for q in v['round_qps'])+' QPS。')
    lines+=['','## 访问成本分布','', '| 数据集 | 已知查询词中位数 | 候选平均长度的中位数 | 长度/已知词中位数 | 平均DF的中位数 |','|---|---:|---:|---:|---:|']
    for d in state['quality']:
        fs=json.loads((out/d/'features.json').read_text())
        lines.append('| '+d+' | '+' | '.join(f'{np.median([r[k] for r in fs]):.2f}' for k in ('known_terms','candidate_mean_length','ratio','mean_df'))+' |')
    lines+=['','## 发布与基线','',
        '本轮为诊断代码和临时SQL函数，未改SDK、原始search或默认配置，未发布新wheel/tag。所有临时函数在finally移除，新建SciFact实验库删除；原始语料与原生索引未修复或替换。',
        '原生VexDB ef64、纯embedding ef100、纯BM25及原始/候选混合的完整历史对照仍见[六数据集统一对照](../unified-retrieval-20261206/summary.md)。该报告属于另一轮测量，不将其QPS并入本轮访问计划收益。当前实验新增的是原始混合、固定批量与通用路由的同场对照。',
        '无论本轮结果如何，Python运行时矩阵、远端CI和业务SLO等未完成项不会被自动改成通过；稳定版仍未批准。']
    lines+=history_lines
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'status':result['status'],'gates':result['gates'],'contexts':len(aggregates)},ensure_ascii=False))


if __name__=='__main__':main()
