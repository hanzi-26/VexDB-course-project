"""SIFT-1M graph-index recall and closed-loop 1/16-client throughput.

Each configuration searches all 10,000 queries, distributed among persistent
connections. Recall is calculated after timing against the supplied exact L2
neighbors. This measures vector indexing, not BM25 or semantic relevance.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from threading import Barrier
from time import perf_counter
import traceback
from zoneinfo import ZoneInfo

import h5py
import numpy as np
import psycopg
from psycopg import sql

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "benchmarks/sift-1m/sift-128-euclidean.hdf5"
QUERY = "SELECT id FROM vectors ORDER BY embedding <-> %s::floatvector LIMIT 10"
OFFICIAL = {
    "source": "https://github.com/VexDB-THU/VexDB-Lite#7-benchmark-results",
    "hardware": "Intel Core Ultra 7-265K, 20c/20t, 16GB DDR5, x86_64 Linux",
    "50": {"recall@10": .9597, "qps_1": 994.7, "qps_16": 12084.6},
    "100": {"recall@10": .9862, "qps_1": 618.5, "qps_16": 7883.1},
    "200": {"recall@10": .9958, "qps_1": 421.3, "qps_16": 5038.0},
}


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def settings():
    password = os.environ.get("PGPASSWORD")
    if not password:
        for line in (ROOT / ".vexdb-pg18.env").read_text().splitlines():
            if line.startswith("POSTGRES_PASSWORD="):
                password = line.split("=", 1)[1].strip().strip("\"'")
                break
    return dict(host="127.0.0.1", port=15433, user="postgres",
                password=password, connect_timeout=15)


def event(out, **values):
    row = {"time": now(), **values}
    with (out / "status.jsonl").open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False), flush=True)


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def prepare_database(config, source, target):
    # Physical copy preserves the vector pages stored in the VM fork.
    with psycopg.connect(**config, dbname="postgres", autocommit=True) as c:
        if not c.execute("SELECT 1 FROM pg_database WHERE datname=%s", (target,)).fetchone():
            c.execute(sql.SQL("CREATE DATABASE {} WITH TEMPLATE {} STRATEGY FILE_COPY").format(
                sql.Identifier(target), sql.Identifier(source)))
    with psycopg.connect(**config, dbname=target, autocommit=True) as c:
        version = c.execute("SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'").fetchone()[0]
        if version != "1.11":
            c.execute("ALTER EXTENSION vexdb_lite UPDATE TO '1.11'")
        count = c.execute("SELECT count(*), min(id), max(id) FROM vectors").fetchone()
        if count != (1000000, 0, 999999):
            raise ValueError(f"Unexpected SIFT rows/ID bounds: {count}")
        index = c.execute("SELECT pg_get_indexdef('vectors_graph'::regclass)").fetchone()[0]
        if not all(s in index for s in ("vexdb_graph", "floatvector_l2_ops", "m='16'", "ef_construction='128'")):
            raise ValueError(f"Unexpected graph definition: {index}")
        c.execute("ANALYZE vectors")
        return {
            "database": target, "physical_clone_of": source, "extension": "1.11",
            "server": c.execute("SELECT version()").fetchone()[0],
            "index_definition": index,
            "database_bytes": c.execute("SELECT pg_database_size(current_database())").fetchone()[0],
            "table_bytes_all_forks": c.execute("SELECT pg_table_size('vectors')").fetchone()[0],
            "graph_bytes_all_forks": c.execute("SELECT pg_table_size('vectors_graph')").fetchone()[0],
            "original_graph_build_seconds": c.execute("SELECT build_seconds FROM vector_bench_info").fetchone()[0],
            "server_settings": dict(c.execute("SELECT name,setting FROM pg_settings WHERE name IN "
                "('shared_buffers','max_connections','work_mem','effective_cache_size','shared_preload_libraries')").fetchall()),
        }


def configure(c, ef):
    for statement in ("SET jit=off", "SET max_parallel_workers_per_gather=0",
                      "SET enable_seqscan=off", "SET statement_timeout='30s'",
                      "SET default_transaction_read_only=on"):
        c.execute(statement)
    c.execute("SELECT set_config('vexdb.ef_search', %s, false)", (str(ef),))


def measure(config, database, queries, truth, ef, clients, repeat, out):
    permutation = np.random.default_rng(20261129 + repeat).permutation(len(queries))
    clocks = {}
    gate = Barrier(clients, action=lambda: clocks.update(start=perf_counter()))

    def worker(number):
        try:
            with psycopg.connect(**config, dbname=database, autocommit=True,
                    application_name=f"sift_bench_{clients}_{number}") as c:
                configure(c, ef)
                if number == 0:
                    plan = [r[0] for r in c.execute("EXPLAIN (COSTS OFF) " + QUERY, (queries[0],))]
                    if not any("Index Scan using vectors_graph" in line for line in plan):
                        raise RuntimeError(f"Graph index not used: {plan}")
                    clocks["plan"] = plan
                # Fixed total warmup: 512 queries, evenly split among clients.
                for i in permutation[:512][number::clients]:
                    c.execute(QUERY, (queries[i],), prepare=True).fetchall()
                gate.wait(timeout=120)
                rows, latencies, ids = [], [], []
                for i in permutation[number::clients]:
                    start = perf_counter()
                    result = c.execute(QUERY, (queries[i],), prepare=True).fetchall()
                    latencies.append((perf_counter() - start) * 1000)
                    rows.append([r[0] for r in result])
                    ids.append(int(i))
                end = perf_counter()
                return ids, rows, latencies, end
        except BaseException:
            gate.abort()
            raise

    with ThreadPoolExecutor(max_workers=clients) as pool:
        futures = [pool.submit(worker, i) for i in range(clients)]
        parts = [f.result() for f in futures]
    duration = max(p[3] for p in parts) - clocks["start"]
    all_ids = [i for p in parts for i in p[0]]
    if sorted(all_ids) != list(range(len(queries))):
        raise RuntimeError("Queries were lost or duplicated")
    predictions = np.empty((len(queries), 10), dtype=np.int64)
    timings = np.empty(len(queries), dtype=np.float64)
    for ids, rows, latencies, _ in parts:
        predictions[ids] = np.asarray(rows, dtype=np.int64)
        timings[ids] = latencies
    if not np.all([len(set(row)) == 10 for row in predictions]):
        raise RuntimeError("Query returned duplicate document IDs")
    hits = np.asarray([len(set(p) & set(t)) for p, t in zip(predictions, truth, strict=True)])
    np.savez_compressed(out / f"ef{ef}-clients{clients}-repeat{repeat}.npz",
                        predictions=predictions, latency_ms=timings, hits=hits)
    return {"ef_search": ef, "clients": clients, "repeat": repeat,
            "queries": len(queries), "wall_seconds": duration,
            "qps": len(queries) / duration, "recall@10": float(hits.sum() / (10 * len(queries))),
            "p50_ms": float(np.percentile(timings, 50)),
            "p95_ms": float(np.percentile(timings, 95)),
            "p99_ms": float(np.percentile(timings, 99)), "plan": clocks["plan"]}


def summarize(out, result):
    aggregates = []
    for ef in (50, 100, 200):
        for clients in (1, 16):
            group = [r for r in result["runs"] if r["ef_search"] == ef and r["clients"] == clients]
            if not group:
                continue
            times = np.concatenate([np.load(out / f"ef{ef}-clients{clients}-repeat{r['repeat']}.npz")["latency_ms"] for r in group])
            aggregates.append({"ef_search": ef, "clients": clients, "repeats": len(group),
                "qps": sum(r["queries"] for r in group) / sum(r["wall_seconds"] for r in group),
                "qps_min": min(r["qps"] for r in group), "qps_max": max(r["qps"] for r in group),
                "recall@10": float(np.mean([r["recall@10"] for r in group])),
                "p95_ms": float(np.percentile(times, 95))})
    result["aggregates"] = aggregates
    write_json(out / "summary.json", result)
    lines = ["# SIFT-1M 向量索引：单客户端与16客户端同轮基准", "",
        "完整100万条128维基向量、1万条查询，精确L2近邻作为真值；m=16，ef_construction=128。每个配置每轮执行全部1万条查询，16客户端平分查询，不把16条连接数误作16个物理核心。", "",
        "每客户端一个Python线程及持久PostgreSQL连接；预热总量512；预生成向量SQL参数；服务端预备语句；单条SQL禁用并行扫描。计时包含SQL、localhost Docker端口往返与取回10个ID，不含连接建立、预热、向量字符串生成、Recall计算。QPS=总完成数/并发墙钟时间，P95由全部请求合并计算。", "",
        "本轮复用既有SIFT图索引的物理副本，升级本地SQL扩展到1.11，没有重建图，也没有修改原数据库。测试为纯向量，不衡量BM25混合检索。", "",
        "本机Apple M3 Pro，12核、36GiB内存；Docker Linux ARM64虚拟机12 vCPU、约19.5GiB内存。官方为20核x86机器；版本、硬件和客户端协议均可能不同，QPS不能据此作优劣结论。未停止用户其他服务，后台负载会影响结果。", "",
        "| ef_search | 并发客户端 | 完成轮数 | 本机Recall@10 | 本机QPS | 本机P95 ms | 官方Recall@10 | 官方QPS |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in aggregates:
        official = OFFICIAL[str(r["ef_search"])]
        lines.append(f"| {r['ef_search']} | {r['clients']} | {r['repeats']} | {r['recall@10']:.3%} | {r['qps']:.1f} | {r['p95_ms']:.2f} | {official['recall@10']:.2%} | {official['qps_'+str(r['clients'])]:.1f} |")
    lines += ["", "官方参考来源：[VexDB-Lite README](" + OFFICIAL["source"] + ")；官方未在该表给出P95。", "",
        "Recall口径：本报告为检索结果与精确L2 Top10交集大小除以10；BEIR为检索结果中的相关文档数除以全部标注相关文档数。SIFT无原始文本，不能用于证明BM25或语义模型质量。", "",
        f"状态：{result['status']}；更新时间：{now()}。原始逐查询ID、命中数和延迟保存于每轮.npz；环境信息见summary.json。"]
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "baselines/runner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out / "summary.json").exists():
        raise FileExistsError("Choose a fresh output directory")
    (out / "runner.pid").write_text(str(os.getpid()) + "\n")
    event(out, stage="preparing")
    config = settings()
    with h5py.File(DATA) as f:
        vectors = f["test"][:]
        truth = f["neighbors"][:, :10]
        shape = f["train"].shape
    if shape != (1000000, 128) or vectors.shape != (10000, 128) or truth.min() < 0 or truth.max() >= shape[0]:
        raise ValueError("Not the complete SIFT-1M dataset")
    queries = [json.dumps(v.tolist(), separators=(",", ":")) for v in vectors]
    metadata = prepare_database(config, "vexdb_bench_sift_18", "vexdb_bench_sift_111")
    # Spot-check persisted raw vectors and the 0-based ID convention.
    with h5py.File(DATA) as f, psycopg.connect(**config, dbname=metadata["database"]) as c:
        for i in (0, 17, 999999):
            stored = json.loads(c.execute("SELECT embedding::text FROM vectors WHERE id=%s", (i,)).fetchone()[0])
            if not np.array_equal(stored, f["train"][i]):
                raise ValueError(f"Stored vector mismatch at id={i}")
    file_hash = hashlib.file_digest(DATA.open("rb"), "sha256").hexdigest()
    result = {"status": "running", "started": now(), "dataset": "SIFT-1M",
        "dataset_sha256": file_hash, "dimensions": 128, "documents": 1000000,
        "queries_per_run": 10000, "repeats": args.repeats, "database": metadata,
        "host": command("sysctl", "-n", "machdep.cpu.brand_string", "hw.ncpu", "hw.memsize").splitlines(),
        "docker": command("docker", "info", "--format", "{{json .NCPU}} {{json .MemTotal}} {{json .Architecture}}"),
        "container_limits": command("docker", "inspect", "--format", "{{json .HostConfig.NanoCpus}} {{json .HostConfig.Memory}} {{json .HostConfig.CpusetCpus}} {{.Image}}", "vexdb-hybrid-pg18"),
        "starting_container_load": command("docker", "stats", "--no-stream", "--format", "{{.Name}} {{.CPUPerc}} {{.MemUsage}}"),
        "python": platform.python_version(), "psycopg": psycopg.__version__,
        "protocol": {"metric": "L2", "m": 16, "ef_construction": 128,
            "ef_search": [50,100,200], "clients": [1,16], "warmup_total_per_run": 512,
            "query_seed": 20261129, "prepared_statements": True,
            "server_parallel_workers_per_query": 0, "read_only": True,
            "qps": "completed queries / concurrent wall seconds; no metric computation",
            "run_order": "Each repeat runs all ef values; concurrency order alternates by repeat and ef.",
            "scope": "existing local native vector graph; no BM25; not latest upstream rebuild"},
        "official_reference": OFFICIAL, "runs": []}
    summarize(out, result)
    try:
        for repeat in range(args.repeats):
            for ef_i, ef in enumerate((50,100,200)):
                for clients in ((1,16) if (repeat + ef_i) % 2 == 0 else (16,1)):
                    event(out, stage="measuring", repeat=repeat, ef_search=ef, clients=clients)
                    run = measure(config, metadata["database"], queries, truth, ef, clients, repeat, out)
                    result["runs"].append(run)
                    summarize(out, result)
                    event(out, stage="run_complete", **{k:v for k,v in run.items() if k != "plan"})
        result.update(status="complete", finished=now())
        summarize(out, result)
        event(out, stage="complete", configurations=6, runs=len(result["runs"]))
    except BaseException as exc:
        result.update(status="failed", error=str(exc))
        summarize(out, result)
        event(out, stage="failed", error=str(exc))
        raise


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
