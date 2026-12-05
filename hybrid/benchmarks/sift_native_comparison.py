"""Same-host original VexDB-Lite 1.2 versus local SQL extension 1.11.

Both retain the identical official native library and cloned SIFT graph.
This is a pure-vector regression comparison, not a hybrid retrieval benchmark.
"""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import traceback

import h5py
import numpy as np
import psycopg

from sift_concurrency import ROOT, DATA, settings, command, event, measure, now, write_json

VARIANTS = {"original12": ("vexdb_bench_sift_12", "1.2"),
            "ours111": ("vexdb_bench_sift_111", "1.11")}


def inspect(config, database, version):
    with psycopg.connect(**config, dbname=database, autocommit=True) as c:
        actual = c.execute("SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'").fetchone()[0]
        count = c.execute("SELECT count(*), min(id), max(id) FROM vectors").fetchone()
        index = c.execute("SELECT pg_get_indexdef('vectors_graph'::regclass)").fetchone()[0]
        if actual != version or count != (1000000, 0, 999999):
            raise ValueError((database, actual, count))
        if not all(s in index for s in ("vexdb_graph", "floatvector_l2_ops", "m='16'", "ef_construction='128'")):
            raise ValueError(index)
        schema = c.execute("SELECT to_regnamespace('vexdb_hybrid')::text").fetchone()[0]
        if version == "1.2" and schema is not None:
            raise ValueError("Original baseline contains hybrid schema")
        with h5py.File(DATA) as f:
            for i in (0,17,999999):
                stored = json.loads(c.execute("SELECT embedding::text FROM vectors WHERE id=%s", (i,)).fetchone()[0])
                if not np.array_equal(stored, f['train'][i]):
                    raise ValueError("SIFT vector or ID mapping mismatch")
        return {"database": database, "version": actual, "index": index,
                "hybrid_schema": schema, "server": c.execute("SELECT version()").fetchone()[0],
                "relation_sizes": dict(c.execute("SELECT relname,pg_table_size(oid) FROM pg_class WHERE relname IN ('vectors','vectors_graph')").fetchall()),
                "settings": dict(c.execute("SELECT name,setting FROM pg_settings WHERE name IN ('shared_buffers','effective_cache_size','work_mem','shared_preload_libraries')").fetchall())}


def summarize(out, result):
    aggregates = []
    for ef in (50,100,200):
        for clients in (1,16):
            for variant in VARIANTS:
                runs = [r for r in result['runs'] if (r['ef_search'],r['clients'],r['variant']) == (ef,clients,variant)]
                if not runs:
                    continue
                times = []
                for r in runs:
                    with np.load(out/variant/f"ef{ef}-clients{clients}-repeat{r['repeat']}.npz") as f:
                        times.append(f['latency_ms'])
                aggregates.append({"variant": variant, "ef_search": ef, "clients": clients,
                    "repeats": len(runs), "qps": sum(r['queries'] for r in runs)/sum(r['wall_seconds'] for r in runs),
                    "qps_range": [min(r['qps'] for r in runs),max(r['qps'] for r in runs)],
                    "recall@10": float(np.mean([r['recall@10'] for r in runs])),
                    "p95_ms": float(np.percentile(np.concatenate(times),95))})
    parity = []
    for r in result['runs']:
        if r['variant'] != 'ours111':
            continue
        filename = f"ef{r['ef_search']}-clients{r['clients']}-repeat{r['repeat']}.npz"
        original = out/'original12'/filename
        if original.exists():
            with np.load(original) as a, np.load(out/'ours111'/filename) as b:
                same = bool(np.array_equal(a['predictions'], b['predictions']))
            parity.append({"ef_search": r['ef_search'], "clients": r['clients'], "repeat": r['repeat'], "identical_top10": same})
    result.update(aggregates=aggregates, paired_prediction_checks=parity)
    write_json(out/'summary.json',result)
    lines = ['# 原始VexDB-Lite与本地扩展：同机SIFT-1M对照', '',
        '完整100万条128维基向量、1万条查询，L2精确Top10真值；m=16、ef_construction=128；ef_search=50/100/200，1/16个客户端，每组3轮。共36组、36万计时请求。', '',
        '原始组：已安装的官方原生库和1.2 SQL接口，数据库没有vexdb_hybrid schema。本地扩展组：同一原生库，加入本项目1.11 SQL扩展。不是最新上游源码重编译对照，也不是官方商业版fulltext对照。', '',
        '两组在同一PostgreSQL进程内、使用既有同源图索引的物理副本。每个ef/并发配置内交替测两组，并按轮次反转先后顺序，串行执行避免组间抢资源。共享同一客户端代码、预备语句、预生成参数及查询顺序。每组总预热512次，16个线程平分同一批1万条查询，每线程一个持久连接。', '',
        'QPS为三轮总完成数除以总墙钟时间；P95合并三轮全部请求计算。计时含SQL、localhost Docker转发和取回10个ID，不含连接、预热、参数生成和Recall计算。未停止其他用户服务。', '',
        '| ef_search | 并发连接 | 组别 | 已完成轮数 | QPS | Recall@10 | P95 ms |',
        '|---:|---:|---|---:|---:|---:|---:|']
    for a in aggregates:
        label = '原始1.2' if a['variant']=='original12' else '本地1.11'
        lines.append(f"| {a['ef_search']} | {a['clients']} | {label} | {a['repeats']} | {a['qps']:.1f} | {a['recall@10']:.3%} | {a['p95_ms']:.2f} |")
    lines += ['', '## 同机差异', '', '| ef_search | 并发连接 | 本地/原始 QPS | 本地/原始 P95 |', '|---:|---:|---:|---:|']
    for ef in (50,100,200):
        for clients in (1,16):
            pair = {a['variant']:a for a in aggregates if (a['ef_search'],a['clients'])==(ef,clients)}
            if len(pair)==2:
                a,b=pair['original12'],pair['ours111']
                lines.append(f"| {ef} | {clients} | {b['qps']/a['qps']:.3f} | {b['p95_ms']/a['p95_ms']:.3f} |")
    lines += ['', f"状态：{result['status']}；更新：{now()}。", '',
        f"逐查询Top10对照：已核对{len(parity)}组，完全一致{sum(p['identical_top10'] for p in parity)}组。", '',
        '两版原生库相同，纯向量路径没有设计性算法改动。吞吐差异需要结合轮间波动分析，不能仅凭某一组小幅差异宣称加速或回退。本实验不执行BM25，无法证明混合检索的效果或额外耗时。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'baselines/runner.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'summary.json').exists():
        raise FileExistsError('Use a fresh output folder')
    import os
    (out/'runner.pid').write_text(str(os.getpid())+'\n')
    event(out,stage='preparing')
    config=settings()
    lib='/usr/lib/postgresql/18/lib/vexdb_lite.so'
    hashes={name:command('docker','exec',name,'sha256sum',lib).split()[0] for name in ('vexdb-pg18','vexdb-hybrid-pg18')}
    if len(set(hashes.values()))!=1:
        raise ValueError('Native library differs from original installation')
    variants={v:inspect(config,db,version) for v,(db,version) in VARIANTS.items()}
    if variants['original12']['relation_sizes']!=variants['ours111']['relation_sizes']:
        raise ValueError('Graph/table sizes differ')
    with h5py.File(DATA) as f:
        assert f['train'].shape==(1000000,128)
        queries=[json.dumps(v.tolist(),separators=(',',':')) for v in f['test'][:]]
        truth=f['neighbors'][:,:10]
    assert len(queries)==10000 and truth.shape==(10000,10)
    with DATA.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    for v in VARIANTS:
        (out/v).mkdir(exist_ok=True)
    result={'status':'running','started':now(),'native_library_sha256':hashes,'dataset_sha256':digest,
        'variants':variants,'host':command('sysctl','-n','machdep.cpu.brand_string','hw.ncpu','hw.memsize').splitlines(),
        'docker':command('docker','info','--format','{{json .NCPU}} {{json .MemTotal}} {{json .Architecture}}'),
        'starting_load':command('docker','stats','--no-stream','--format','{{.Name}} {{.CPUPerc}} {{.MemUsage}}'),
        'protocol':{'repeats':3,'clients':[1,16],'ef_search':[50,100,200],
            'warmup_total':512,'timing':'same sift_concurrency.measure; persistent prepared SQL; retrieval only',
            'comparison':'installed original native library+1.2 SQL versus same library+local1.11 SQL; no BM25',
            'order':'ef100 first; alternate AB/BA by repeat, ef and concurrency'},'runs':[]}
    summarize(out,result)
    try:
        for repeat in range(3):
            for ef_i,ef in enumerate((100,50,200)):
                for clients in ((1,16) if repeat%2==0 else (16,1)):
                    order=list(VARIANTS)
                    if (repeat+ef_i+(clients==16))%2:
                        order.reverse()
                    for variant in order:
                        event(out,stage='measuring',variant=variant,ef_search=ef,clients=clients,repeat=repeat)
                        run=measure(config,VARIANTS[variant][0],queries,truth,ef,clients,repeat,out/variant)
                        run['variant']=variant;result['runs'].append(run)
                        summarize(out,result)
                        event(out,stage='run_complete',**{k:v for k,v in run.items() if k!='plan'})
        result.update(status='complete',finished=now());summarize(out,result)
        event(out,stage='complete',runs=len(result['runs']))
    except BaseException as exc:
        result.update(status='failed',error=str(exc));summarize(out,result)
        event(out,stage='failed',error=str(exc));raise


if __name__=='__main__':
    main()
