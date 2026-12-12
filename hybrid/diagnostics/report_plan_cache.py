"""Aggregate staged plan-cache diagnostics, retaining tail regressions."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent


def main():
 out=Path(sys.argv[1]).resolve();out.mkdir(exist_ok=True)
 names=('plan-cache-20261212-v1','plan-cache-20261212-followup','plan-cache-20261212-scifact');rows=[];quality={};total=0
 for name in names:
  folder=ROOT/'diagnostics/results'/name;s=json.loads((folder/'summary.json').read_text());assert s['status']=='complete'
  quality.update(s['quality'])
  for d in s['quality']:
   for clients in (1,16):
    methods={}
    for path in ('original','cached'):
     rs=[r for r in s['runs'] if (r['dataset'],r['clients'],r['path'])==(d,clients,path)];assert len(rs)==3
     raw=[x['latency_ms'] for r in rs for x in json.loads((folder/r['raw_file']).read_text())];total+=len(raw)
     methods[path]={'qps':sum(r['requests'] for r in rs)/sum(r['wall_seconds'] for r in rs),'round_qps':[r['qps'] for r in rs],**{f'p{q}_ms':float(np.percentile(raw,q)) for q in (50,95,99)}}
    a,b=methods['original'],methods['cached'];passed=b['qps']>=a['qps']*1.05 and b['p95_ms']<=a['p95_ms']*.95 and b['p99_ms']<=a['p99_ms']
    rows.append(dict(dataset=d,clients=clients,methods=methods,passed=passed,qps_change_pct=(b['qps']/a['qps']-1)*100,p95_change_pct=(b['p95_ms']/a['p95_ms']-1)*100))
 result={'quality':quality,'rows':rows,'performance_pass_contexts':sum(r['passed'] for r in rows),'contexts':len(rows),'requests':total,'stable_release_approved':False}
 (out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
 lines=['# 原始混合的计划复用实验（2026-12-12）','',f'共{total:,}次计时请求，{sum(v["verified_queries"] for v in quality.values())}条唯一评估查询；新路径通过{result["performance_pass_contexts"]}/{len(rows)}个性能场景。所有负例保留，不能据此全局启用。','',
 '## 改动与边界','', '从各实验库的pg_get_functiondef读取实际原始search，克隆为临时函数，只将内部force_custom_plan改为force_generic_plan。参数校验、ANN100、BM25前50、权重0.3、排序/归一化及invoker属性保持原样，不改模型或索引。外层原始/克隆调用使用相同会话配置；计时包含SQL、传输和客户端结果映射，不含分词和embedding推理。',
 '先测NFCorpus与ArguAna，再按相同配置扩展其余四个域，最后在新建SciFact普通索引库复核。均为已观察过的开发/公开数据，不是新盲测。原始/克隆函数有相同预热，三轮512请求、轮换顺序、单/16客户端闭环总QPS，单SQL内部并行关闭。SciFact为自有逻辑重建库；六域保留既有物理索引，不能混作索引布局消融。',
 '本次仅对无category过滤、默认预算/权重的检索做性能及逐分数等价测试。该临时函数未加入SDK、未得到全部RLS/过滤/参数边界回归认证；不能把此前发布包的730项CI检查说成新计划复用功能的验收。规划模式也可能改变物理执行计划，未分离测量纯规划CPU耗时。','',
 '## 相同质量','', '| 数据集 | 查询数 | nDCG@10 | Recall@10 |','|---|---:|---:|---:|']
 for d,q in quality.items():lines.append(f'| {d} | {q["verified_queries"]} | {q["ndcg@10"]:.5f} | {q["recall@10"]:.3%} |')
 lines+=['', '逐查询核对原始/新路径ID顺序、候选计数、BM25标记和三项分数（误差<1e-10），计时返回ID再次核对。质量保持不表示相关性相对原始混合提升。','', '## 同场性能','', '| 数据集 | 并发 | 路径 | QPS | P50 ms | P95 ms | P99 ms | QPS变化 | P95变化 | 门槛 |','|---|---:|---|---:|---:|---:|---:|---:|---:|---|']
 for r in rows:
  for m,v in r['methods'].items():
   gate='参考' if m=='original' else ('通过' if r['passed'] else '未通过')
   lines.append(f'| {r["dataset"]} | {r["clients"]} | {m} | {v["qps"]:.1f} | {v["p50_ms"]:.2f} | {v["p95_ms"]:.2f} | {v["p99_ms"]:.2f} | '+('— | —' if m=='original' else f'{r["qps_change_pct"]:+.1f}% | {r["p95_change_pct"]:+.1f}%')+f' | {gate} |')
 lines+=['','门槛同时要求QPS至少提高5%、P95至少降低5%、P99不变差。QPS汇总为总请求/总wall，延迟合并原始请求；短测轮间波动存在，不能声称统计显著或长期SLO。','', '| 数据集 | 并发 | 原始3轮QPS | 新路径3轮QPS |','|---|---:|---|---|']
 for r in rows:lines.append(f'| {r["dataset"]} | {r["clients"]} | '+', '.join(f'{x:.1f}' for x in r['methods']['original']['round_qps'])+' | '+', '.join(f'{x:.1f}' for x in r['methods']['cached']['round_qps'])+' |')
 lines+=['','## 判定','', '计划复用提供了新的条件性执行优化候选，不依赖本轮新增覆盖索引；仍有尾延迟负例，原始默认策略保持不变。全部临时函数在finally删除，新建SciFact库删除。下一步须先补过滤/RLS/边界参数与持续写入，再考虑受限部署。现有RC包及默认行为不变，不打新tag。','', '原生VexDB/纯embedding/纯BM25历史参考保留在此前统一对照；本轮只报告同场原始混合与计划复用的增益，不拼接跨轮QPS。']
 (out/'summary.md').write_text('\n'.join(lines)+'\n');print(json.dumps({k:result[k] for k in ('performance_pass_contexts','contexts','requests')}))


if __name__=='__main__':main()
