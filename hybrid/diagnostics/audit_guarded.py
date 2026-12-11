"""Summarize conservative physical-routing admission, including failures."""
import argparse,json,sys,csv,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
from guarded_trial import aggregate
from sift_concurrency import write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);args=p.parse_args();out=args.output
    s=json.loads((out/'summary.json').read_text());assert s['status']=='complete' and len(s['runs'])==108 and len(s['calibration_runs'])==72
    for f,h in s['source_sha256'].items():assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h
    old=json.loads((ROOT/'diagnostics/results/original-exact-20261209-v2/summary.json').read_text())
    rows=[];unique=0
    for name,profiles in s['profiles'].items():
        ref=json.loads((out/name/'verified-rankings.json').read_text());unique+=len(ref)
        prior=json.loads((ROOT/'diagnostics/results/original-exact-20261209-v2'/name/'equivalence.json').read_text())
        assert ref=={r['qid']:r['ids'] for r in prior}, 'Original quality reference changed'
        for clients in (1,16):
            profile=profiles[str(clients)];assert not set(profile['calibration_qids'])&set(profile['evaluation_qids'])
            metrics={}
            for path in ('original','routed','guarded'):
                runs=[r for r in s['runs'] if (r['dataset'],r['clients'],r['path'])==(name,clients,path)];assert len(runs)==3
                for run in runs:
                    raw=json.loads((out/run['raw_file']).read_text());assert len(raw)==512
                    assert all(r['ids']==ref[r['qid']] for r in raw)
                    assert {r['qid'] for r in raw}==set(ref)
                metrics[path]=aggregate(out,runs)
            a,b=metrics['original'],metrics['guarded']
            rows.append({'dataset':name,'clients':clients,'backend':profile['backend'],'ndcg@10':old['quality'][name]['ndcg@10'],'recall@10':old['quality'][name]['recall@10'],
                'qps_original':a['qps'],'qps_guarded':b['qps'],'qps_ratio':b['qps']/a['qps'],
                'p50_original':a['p50_ms'],'p50_guarded':b['p50_ms'],'p95_original':a['p95_ms'],'p95_guarded':b['p95_ms'],
                'p99_original':a['p99_ms'],'p99_guarded':b['p99_ms'],
                'observed_pass':profile['backend']=='routed' and b['qps']>=a['qps']*1.05 and b['p95_ms']<=a['p95_ms']*.95 and b['p99_ms']<=a['p99_ms'],
                'metrics':metrics})
    audit={'status':'passed','verified_queries':unique,'calibration_requests':72*512,'evaluation_requests':108*512,'results':rows}
    write_json(out/'audit.json',audit)
    flat=[{k:v for k,v in r.items() if k!='metrics'} for r in rows]
    with (out/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    compact={name:{c:{k:p[k] for k in ('version','options','backend','access_policy')} for c,p in profiles.items()} for name,profiles in s['profiles'].items()}
    write_json(out/'calibration-profiles.json',{'version':1,'profiles':compact})
    approved=json.loads(json.dumps(compact))
    for row in rows:
        if not row['observed_pass']:approved[row['dataset']][str(row['clients'])]['backend']='original'
    write_json(out/'deployment-profiles.json',{'version':1,'profiles':approved,'note':'Development-validation release candidates; only admitted-and-validated routes remain. Rejected routes use original API. No fresh blind-test or runtime performance guarantee.'})
    lines=['# 提升竞争力：质量保持、并发校准与尾延迟准入','',
        '本轮贡献是对原有等价执行优化增加面向并发的准入与回退机制。候选、评分公式、模型和原始排序保持不变；不宣称新检索算法或已超过同学/竞品。',
        '## 方法与消融','',
        '在旧物理访问策略已经冻结的基础上，分别对1/16客户端运行无标签校准。每域使用哈希校准半集前64条（不足时取全部）；原始与固定优化路径各三轮，每轮512请求。',
        '同时要求校准QPS>=原始1.05倍、P95<=原始0.95倍、P99不升、至少两轮QPS提高，才选择优化路径；否则调用原始search。所有域完成校准后才运行本轮留出测试。',
        '三条消融路径original、routed、guarded同轮旋转测试。guarded在版本/选项不匹配、分类过滤和未校准词数分桶时回退原API；数据库错误直接抛出，不静默重试或伪造成功。',
        '原方案只按串行中位耗时选计划；本轮把吞吐、尾延迟与并发作为部署准入条件。基础技术均已有，定位为项目级工程集成与验证贡献。',
        '## 验证与结果','',
        f'全部{unique}条留出开发查询的原始与门控结果逐项核对，排名一致、分数误差<1e-10；{108*512}次计时请求核对返回ID。质量指标沿用已核验的原始混合。校准和留出qid不相交，但这些公开开发数据之前已多轮使用，不能称新业务盲测。',
        '全部计时为闭环并发检索、含SQL/往返、不含分词与embedding推理。通过校准门槛不能保证留出或生产性能不退化；相同后端的重复计时差异视为测量波动，不记作算法收益。','',
        '| 数据集 | 并发 | 冻结后端 | nDCG@10 | Recall@10 | 原QPS | 门控QPS | 原P50→门控 | 原P95→门控 | 原P99→门控 | 留出观测门槛 |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        lines.append(f'| {r["dataset"]} | {r["clients"]} | {r["backend"]} | {r["ndcg@10"]:.5f} | {r["recall@10"]:.3%} | {r["qps_original"]:.1f} | {r["qps_guarded"]:.1f} | {r["p50_original"]:.2f}→{r["p50_guarded"]:.2f} | {r["p95_original"]:.2f}→{r["p95_guarded"]:.2f} | {r["p99_original"]:.2f}→{r["p99_guarded"]:.2f} | {"原接口回退" if r["backend"]=="original" else "通过" if r["observed_pass"] else "未通过"} |')
    lines+=['','## 验收后的推荐配置','',
        '上表是冻结校准策略的留出结果，不是最终推荐配置的重测结果。deployment-profiles.json另按本轮开发验收拒绝未通过路线，回退原API；calibration-profiles.json保留全部原冻结决策。该验收决定没有用于重新训练访问策略，也没有把回退后的重复测量算成性能提升。生产启用仍需独立业务测试。','',
        '## 汇报与竞争性比较','',
        '汇报主线：在保证原始检索结果的条件下，建立可校准、可解释、可回退的物理访问优化，而非只报告单次最高QPS。展示原始、固定优化、门控优化三条曲线，以及所有负例。',
        '比较其他同学时需统一语料/qrels、查询、模型、硬件、返回K、候选/ef预算、并发和推理计时范围。当前没有对方同口径结果，不能判断已领先。',
        '部署前需独立业务查询和开放到达负载验证，统计排队、错误、拒绝和吞吐；持续关注P99，不以降低完成率换延迟。该实验不改变正式默认接口，不构成正式发布验收。','',
        '## 使用','',
        '```python','from hybrid_client.guarded import search_guarded',
        '# profile来自相同数据/硬件及并发档位的冻结文件。',
        'hits = search_guarded(conn, vector, tokens, profile=profile)','```',
        '配置缺失时回到原始search。运行试验：`python guarded_trial.py --output <新目录>`；审计：`python audit_guarded.py <结果目录>`。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'status':'passed','verified_queries':unique,'results':flat},ensure_ascii=False))


if __name__=='__main__':main()
