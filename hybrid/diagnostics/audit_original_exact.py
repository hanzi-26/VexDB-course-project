"""Report ranking-preserving gains, ablation and buffer-level execution plans."""
import argparse,json,hashlib,sys,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import psycopg
import optimize_hybrid as opt
from sift_concurrency import settings,write_json
from preserved_trial import configure
from hybrid_client.original_exact import STATEMENTS


def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);args=p.parse_args();out=args.output
    s=json.loads((out/'summary.json').read_text());assert s['status']=='complete' and len(s['runs'])==108
    for f,h in s['source_sha256'].items():assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h,f
    seen={};requests=0
    for run in s['runs']:
        raw=json.loads((out/run['raw_file']).read_text());assert len(raw)==512;requests+=len(raw)
        assert {r['qid'] for r in raw}==set(s['profiles'][run['dataset']]['evaluation_qids'])
        for r in raw:
            key=(run['dataset'],r['qid'])
            if key in seen:assert seen[key]==r['ids']
            seen[key]=r['ids']
    comparisons=[]
    for name in s['profiles']:
        for clients in (1,16):
            rows={r['path']:r for r in s['aggregates'] if r['dataset']==name and r['clients']==clients}
            a,b=rows['original'],rows['selected']
            comparisons.append({'dataset':name,'clients':clients,'ndcg@10':a['ndcg@10'],'recall@10':a['recall@10'],
                'qps_original':a['qps'],'qps_selected':b['qps'],'qps_ratio':b['qps']/a['qps'],
                'p95_original_ms':a['p95_ms'],'p95_selected_ms':b['p95_ms'],'p95_ratio':b['p95_ms']/a['p95_ms'],
                'observed_gate':b['qps']>=a['qps']*1.05 and b['p95_ms']<=a['p95_ms']*.95})
    # Diagnostics occur AFTER throughput; never sum inclusive CTE times.
    for name,p in s['profiles'].items():
        ids,qs,_,_=opt.inputs(name);byid={q[0]:q for q in qs};excluded={d:i+1 for i,d in enumerate(ids)}
        q=byid[p['calibration_qids'][0]]
        params=dict(vector=q[2],terms=q[1],fetch=101,ann=100,depth=50,weight=.3,exclude=excluded.get(q[0]),category=None,top_k=10,path='diagnostic')
        plans={}
        with psycopg.connect(**settings(),dbname='vexdb_impact_'+name.replace('-','_')+'_20261203',autocommit=True) as c:
            configure(c)
            for path,sql in STATEMENTS.items():plans[path]=c.execute('EXPLAIN (ANALYZE,BUFFERS,FORMAT JSON) '+sql,params).fetchone()[0]
            indexes=c.execute("SELECT indexname,indexdef FROM pg_indexes WHERE schemaname='vexdb_hybrid' AND tablename='postings'").fetchall()
        write_json(out/name/'plans.json',{'plans':plans,'postings_indexes':indexes,'note':'Existing indexes shared by original and optimized; no index installed in this trial. Instrumented times are not throughput samples.'})
    validation=json.loads((ROOT/'diagnostics/results/original-exact-validation-20261209.json').read_text());assert validation['status']=='passed'
    audit={'status':'passed','groups':108,'requests':requests,'unique_verified_queries':len(seen),'validation':validation,'comparisons':comparisons}
    write_json(out/'audit.json',audit)
    write_json(out/'runtime-policies.json',{'options':s['options'],'profiles':{
        name:{'policy':profile['policy'],'observed_pass_clients':[r['clients'] for r in comparisons if r['dataset']==name and r['observed_gate']],
              'default_switch':False}
        for name,profile in s['profiles'].items()}})
    with (out/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(comparisons[0]));w.writeheader();w.writerows(comparisons)
    lines=['# VexDB 原始混合的排名保持执行优化：汇报稿','',
        '## 问题与结果边界','',
        '此前独立词法召回与RRF改造改变了候选和排名，整体质量不如原始混合。本轮固定原1.12 balanced的ANN100、BM25窗口50、权重0.3、归一化及同分顺序，仅优化物理执行。',
        '贡献定位：面向固定候选窗口的补分执行调度与结果等价验证。属于项目级工程机制；覆盖索引、批处理、LATERAL和校准选计划均为已有技术，不宣称首次提出或新检索算法。','',
        '## 机制与消融','',
        '1. 保留point和forward计划作为参照；去掉非forward路径不需要的tokens读取。',
        '2. doc_batch按候选文档读取其倒排项，再匹配查询词；term_batch按查询词批量匹配固定候选ID。两者只计算原窗口内的完整BM25，按相同term顺序求和。',
        '3. 按去重词数<8、8–23、>=24分桶，只用校准查询的物理执行计时选择计划，冻结后应用到留出查询。策略不修改候选数量、融合权重或模型。',
        '4. 消融为original原函数、direct_auto原point/forward选择但直接SQL、selected冻结物理调度，分离函数边界/计划缓存变化与访问计划选择的收益。','',
        '## 正确性与工程保障','',
        f'{len(seen)} 个留出开发查询的四种访问路径全部与原函数核对：ID/顺序完全一致，BM25/向量/融合分数误差<1e-10，补分标志和候选数一致。{requests} 次计时返回结果继续核对原始ID。',
        f'专用夹具 {validation["cases"]} 组用例覆盖空/OOV/重复/长词、权重与预算边界、分类过滤、自身排除和非所有者RLS；夹具改动事务回滚。',
        '不更换模型，不安装新索引，不变更原函数或正式默认配置；使用测试库已有索引，原函数同样可以使用。新接口显式调用，可直接回退原search。共享锁避免并行基准；源码快照、哈希、冻结配置、原始请求和EXPLAIN均保留。','',
        '## 三轮同口径结果','',
        '六个已有BEIR子集；每方法每轮512请求、单/16客户端、旋转顺序。质量按唯一查询计算，QPS按总请求/总wall，P95合并原始耗时。无分词及embedding推理。已有开发数据多次使用，不能称新业务盲测。','',
        '| 数据集 | 并发 | nDCG@10（前后相同） | Recall@10（前后相同） | 原QPS | 优化QPS | QPS倍数 | 原P95 ms | 优化P95 ms | 观测门槛 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in comparisons:
        lines.append(f'| {r["dataset"]} | {r["clients"]} | {r["ndcg@10"]:.5f} | {r["recall@10"]:.3%} | {r["qps_original"]:.1f} | {r["qps_selected"]:.1f} | {r["qps_ratio"]:.2f} | {r["p95_original_ms"]:.2f} | {r["p95_selected_ms"]:.2f} | {"通过" if r["observed_gate"] else "未通过"} |')
    lines+=['','门槛：质量不降、QPS至少+5%、P95至少-5%。未通过的域/并发不应切换默认。三轮是开发性能证据，不代表长稳生产收益或统计显著性结论。','',
        '## 可汇报结论','',
        '本轮把优化目标从改变检索策略转为保持排名的执行改进，用分方向候选约束访问与无标签校准选择物理计划，并通过等价验证防止用准确率换速度。是否部署按各域/并发的实测门槛判断，保留全部负例。',
        '进一步需独立业务查询、长稳读写、冷缓存、其他PG/CPU平台，以及额外索引占用与动态更新成本验证。现有代码未进入上游完整CI，不能据此宣称正式发行就绪。','',
        '## 使用与复现','',
        '```python','from hybrid_client.original_exact import search_original_profile',
        '# policy从本报告frozen-profiles.json对应数据集读取；options保持原SearchOptions。',
        'hits = search_original_profile(conn, vector, tokens, policy=policy)','```',
        '```bash','benchmarks/.venv/bin/python diagnostics/original_exact_trial.py --output <新目录>',
        'benchmarks/.venv/bin/python tests/original_exact_api.py',
        'benchmarks/.venv/bin/python diagnostics/audit_original_exact.py <结果目录>','```','',
        '## 已有技术依据与创新界限','',
        '多列索引、覆盖索引和LATERAL是PostgreSQL现有能力。本工作贡献在VexDB原混合补分场景的组织、调度和可复现工程验证，不能把这些基础能力单独包装为算法首创。',
        '[PostgreSQL 18覆盖索引](https://www.postgresql.org/docs/18/indexes-index-only-scans.html)、[LATERAL表表达式](https://www.postgresql.org/docs/18/queries-table-expressions.html)、[EXPLAIN](https://www.postgresql.org/docs/18/sql-explain.html)。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'status':'passed','groups':108,'requests':requests,'comparisons':comparisons},ensure_ascii=False))


if __name__=='__main__':main()
