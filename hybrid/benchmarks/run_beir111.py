"""Run all downloaded BEIR suites serially with 1.11 and same-round baselines."""

from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

import psycopg
from psycopg import sql
from types import SimpleNamespace

from beir_benchmark import BENCHMARKS
from evaluate import HERE,ROOT,connection_args

OUT=HERE/"results/beir111-same-round"
OUT.mkdir(parents=True,exist_ok=True)
(OUT/"logs").mkdir(exist_ok=True)
LOCK=OUT/".running"
LOCK.mkdir()
settings=connection_args(SimpleNamespace(host="127.0.0.1",port=15433,user="postgres",env_file=ROOT/".vexdb-pg18.env"))


def record(name,state):
    with (OUT/"status.tsv").open("a") as f:
        f.write(f"{datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()}\t{name}\t{state}\n")


def summary():
    lines=["# 1.11与baseline同轮BEIR对照","",
           "六组已下载BEIR子集，nDCG使用线性增益。查询按固定哈希对半拆分，参数在训练侧选择或冻结既有配置。",
           "每条留出查询测3轮，方法调用顺序轮换。表中查询数为独立查询数，P95来自3轮SQL请求。",
           "候选上限、embedding、语料和ef_search固定。同一语料的baseline与1.11均在相同只读快照执行。","",
           "| 数据集 | 留出查询 | 方法 | nDCG@10 | Recall@10 | P95 ms |",
           "|---|---:|---|---:|---:|---:|"]
    runs=[]
    for name in BENCHMARKS:
        path=OUT/name/"summary.json"
        if not path.exists():
            lines.append(f"| {name} | | 待完成 | | | |")
            continue
        s=json.loads(path.read_text())
        runs.append(s)
        for m,values in s["methods"].items():
            lines.append(f"| {name} | {s['unique_test_queries']} | {m} | {values['ndcg@10']:.4f} | {values['recall@10']:.2%} | {values['p95_ms']:.2f} |")
    if len(runs)==len(BENCHMARKS):
        import numpy as np
        from statistics import mean
        lines+=["","六组汇总的质量指标按数据集等权平均，P95按所有请求原始耗时计算。","",
                "| 方法 | nDCG@10 | Recall@10 | P95 ms |","|---|---:|---:|---:|"]
        timings={m:[] for m in runs[0]["methods"]}
        for s in runs:
            for line in (OUT/s["dataset"]/"queries.jsonl").read_text().splitlines():
                row=json.loads(line)
                for m in timings:
                    timings[m].append(row["methods"][m]["ms"])
        for m,times in timings.items():
            n=mean(s["methods"][m]["ndcg@10"] for s in runs)
            r=mean(s["methods"][m]["recall@10"] for s in runs)
            lines.append(f"| {m} | {n:.4f} | {r:.2%} | {np.percentile(times,95):.2f} |")
    (OUT/"summary.md.tmp").write_text("\n".join(lines)+"\n")
    (OUT/"summary.md.tmp").replace(OUT/"summary.md")


failed=False
try:
    summary()
    for name in BENCHMARKS:
        if (OUT/name/"summary.json").exists():
            record(name,"reused")
            continue
        record(name,"running")
        try:
            base=json.loads((HERE/"results/local-1.8/beir-local"/name/"summary.json").read_text())
            target="vexdb_run111_"+name.replace("-","_")
            with psycopg.connect(**settings,dbname="postgres",autocommit=True) as conn:
                if not conn.execute("SELECT 1 FROM pg_database WHERE datname=%s",(target,)).fetchone():
                    conn.execute(sql.SQL("CREATE DATABASE {} WITH TEMPLATE {} STRATEGY FILE_COPY").format(
                        sql.Identifier(target),sql.Identifier(base["database"])))
            with (OUT/"logs"/f"{name}.log").open("a") as log:
                result=subprocess.run([
                    sys.executable,str(HERE/"evaluate_bounded.py"),"--datasets",name,
                    "--output",str(OUT),"--version","1.11","--database-prefix","vexdb_run111_",
                    "--frozen-profiles",str(HERE/"results/bounded19-final/frozen-profiles.json"),
                    "--include-forward","--include-routing","--repeats","3",
                ],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"Evaluation exited with {result.returncode}; see logs/{name}.log")
            record(name,"done")
        except Exception as exc:
            record(name,"failed "+str(exc))
            failed=True
        summary()
    record("all","incomplete" if failed else "done")
finally:
    LOCK.rmdir()
