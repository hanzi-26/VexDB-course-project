"""Report paired index-layout evidence without promoting it to release approval."""
import json,sys
from pathlib import Path
import numpy as np


def scan_nodes(value):
    if isinstance(value,dict):
        if 'Node Type' in value and ('Scan' in value['Node Type']):
            yield {k:value[k] for k in ('Node Type','Relation Name','Index Name','Actual Rows','Actual Loops','Heap Fetches','Shared Hit Blocks','Shared Read Blocks') if k in value}
        for v in value.values():yield from scan_nodes(v)
    elif isinstance(value,list):
        for v in value:yield from scan_nodes(v)


def main():
    out=Path(sys.argv[1]).resolve();state=json.loads((out/'summary.json').read_text());aggregates=[]
    for layout in ('plain','covering'):
        for clients in (1,16):
            methods={}
            for method in ('original','doc_batch','adaptive'):
                rs=[r for r in state['runs'] if (r['layout'],r['clients'],r['path'])==(layout,clients,method)]
                assert len(rs)==3
                raw=[v for r in rs for v in json.loads((out/r['raw_file']).read_text())]
                methods[method]={'qps':sum(r['requests'] for r in rs)/sum(r['wall_seconds'] for r in rs),
                    'requests':len(raw),'round_qps':[r['qps'] for r in rs],
                    **{f'p{p}_ms':float(np.percentile([r['latency_ms'] for r in raw],p)) for p in (50,95,99)}}
            for method,v in methods.items():
                base=methods['original'];v['qps_change_pct']=(v['qps']/base['qps']-1)*100;v['p95_change_pct']=(v['p95_ms']/base['p95_ms']-1)*100
                v['performance_gate_pass']=v['qps']>=base['qps']*1.05 and v['p95_ms']<=base['p95_ms']*.95 and v['p99_ms']<=base['p99_ms']
            aggregates.append(dict(layout=layout,clients=clients,methods=methods))
    scans={f'{layout}-{plan}':list(scan_nodes(json.loads((out/f'explain-{layout}-{plan}.json').read_text()))) for layout in ('plain','covering') for plan in ('point','doc_batch')}
    result={'status':state['status'],'contexts':aggregates,'layouts':state['layouts'],'quality':state['quality'],'scan_diagnostics':scans,
        'gates':{layout:{m:sum(r['methods'][m]['performance_gate_pass'] for r in aggregates if r['layout']==layout) for m in ('doc_batch','adaptive')} for layout in ('plain','covering')},
        'stable_release_approved':False,'tradeoffs_not_measured':['covering-index write amplification under sustained writes','postings visibility churn','unseen business workloads']}
    (out/'comparison.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    q=state['quality']['scifact'];lines=['# SciFact倒排索引布局控制实验（2026-12-11）','',
        '只在自有临时库内替换辅助索引，同一语料、向量、ANN图和查询保持不变。实验结束删除整个临时库，未替换原始实验库索引或发布SDK。SciFact已被观察过，结果用于定位原因，不是新盲测。','',
        '## 对照设计','',
        'plain为上游默认(doc_id)索引；covering为(doc_id,term) INCLUDE(tf)。两种布局均保留相同主键(term,doc_id)，原始混合与新路径共享同一布局，避免把新索引只给优化方法。',
        '布局顺序plain→covering→covering→plain→plain→covering；各布局3轮，每方法每轮512请求，1/16客户端，方法轮转；每阶段重建辅助索引并对postings执行VACUUM ANALYZE，使可见性状态可比。未对原生向量表执行VACUUM。',
        'adaptive继续使用前一实验冻结规则，没有根据本实验拟合；doc_batch和original直接执行既有函数。PG18/Linux ARM64，ef100、jit关闭、内部并行关闭、enable_seqscan=off；外层force_generic_plan，函数内部force_custom_plan。所有方法计入SQL、往返和结果映射，不含分词/embedding。闭环QPS不是开放到达负载下的SLO。','',
        '## 排名质量','',
        f'原始混合、doc_batch及adaptive在两种布局均验证{q["verified_queries"]}条查询的排名/分数等价；nDCG@10={q["ndcg@10"]:.5f}，Recall@10={q["recall@10"]:.3%}。辅助索引重建不改变语义质量。','',
        '## 同场性能','', '| 布局 | 并发 | 方法 | QPS | P50 ms | P95 ms | P99 ms | QPS变化 | P95变化 | 门槛 |','|---|---:|---|---:|---:|---:|---:|---:|---:|---|']
    for r in aggregates:
        for method,v in r['methods'].items():
            gate='参考' if method=='original' else ('通过' if v['performance_gate_pass'] else '未通过')
            lines.append(f'| {r["layout"]} | {r["clients"]} | {method} | {v["qps"]:.1f} | {v["p50_ms"]:.2f} | {v["p95_ms"]:.2f} | {v["p99_ms"]:.2f} | {v["qps_change_pct"]:+.1f}% | {v["p95_change_pct"]:+.1f}% | {gate} |')
    lines+=['','各轮QPS用于检查波动，不能只依据汇总门槛认定稳定收益：','', '| 布局 | 并发 | 方法 | 3轮QPS |','|---|---:|---|---|']
    for r in aggregates:
        for m,v in r['methods'].items():
            lines.append(f'| {r["layout"]} | {r["clients"]} | {m} | '+', '.join(f'{q:.1f}' for q in v['round_qps'])+' |')
    lines+=['','每个布局内以共享该布局的original为参考；门槛为QPS+5%、P95−5%、P99不变差。跨布局变化同时影响原始方法，不能把covering下的新方法与plain下的原始方法直接混作纯执行优化收益。','',
        '## 索引代价与执行证据','', '| 布局 | postings堆 MiB | 辅助索引 MiB | 可见页/总页 |','|---|---:|---:|---:|']
    for layout,v in state['layouts'].items():
        lines.append(f'| {layout} | {v["heap_bytes"]/2**20:.2f} | {v["secondary_index_bytes"]/2**20:.2f} | {v["visibility"][1]}/{v["visibility"][0]} |')
    lines+=['','诊断对固定同一查询单独执行EXPLAIN (ANALYZE,BUFFERS)，不作为QPS样本；重点检查postings扫描节点、回表数及缓冲命中。完整计划保存在对应explain JSON。','',
        '| 布局/计划 | postings扫描类型 | 索引 | Heap Fetches | Shared Hit Blocks |','|---|---|---|---:|---:|']
    for key,nodes in scans.items():
        for n in nodes:
            if n.get('Relation Name')=='postings':
                lines.append(f'| {key} | {n["Node Type"]} | {n.get("Index Name","—")} | {n.get("Heap Fetches","未报告")} | {n.get("Shared Hit Blocks","未报告")} |')
    lines+=['','## 结论边界','',
        '覆盖索引属于新的物理前提：如果批量访问要依赖它，就必须同时说明存储成本、部署检测和失效回退，不能把现有旧库上的表现推广到默认新库。此前六域Impact实验库的辅助索引是(doc_id,term) INCLUDE(tf,impact_doc_len)，与上游默认布局不同。',
        '本实验使用静态、VACUUM后的postings；持续写入会改变可见性并增加索引维护成本。本轮没有测量覆盖索引的写放大和长期P95，因此不能据此批准生产默认启用或稳定版。',
        '访问规则跨域结果见[成本路由实验](../access-cost-20261211-v2/summary.md)。完整原生VexDB/embedding/BM25历史基线见[统一对照](../unified-retrieval-20261206/summary.md)，不把历史QPS拼接进本轮收益。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'status':state['status'],'contexts':aggregates},ensure_ascii=False))


if __name__=='__main__':main()
