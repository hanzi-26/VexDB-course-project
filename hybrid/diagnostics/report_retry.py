"""Recalculate the PG report from query logs. Stop on schedule or counter drift."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

KEYS = ("qps", "p50", "p95", "p99")
NAMES = {
    "native64": "原生向量 ef64",
    "dense": "纯向量 ef100",
    "bm25": "纯 BM25",
    "original": "原始混合",
    "cached": "RC1",
    "off": "RC2",
    "observe": "RC2 计数",
    "reuse": "RC2 复用",
}


def change(t, base="off"):
    return {k: 100 * (t["reuse"][k] / t[base][k] - 1) for k in KEYS}


def gate(d):
    return d["qps"] >= 5 and d["p95"] <= -5 and d["p99"] <= 0


def percentiles(times):
    return dict(zip(KEYS[1:], np.percentile(times, [50, 95, 99]).tolist()))


def audit(folder):
    data = json.loads((folder / "summary.json").read_text())
    total = 0
    for ds, row in data.items():
        quality = json.loads((folder / ds / "quality.json").read_text())
        retry = {x["qid"]: x["info"]["off"]["rounds"] > 1 for x in quality}
        assert (
            len(retry) == row["queries"] == len(quality) and sum(retry.values()) == row["retries"]
        )
        assert sum(x["info"]["observe"]["distance_calls"] for x in quality) == row["calls"]
        assert sum(x["info"]["reuse"]["reused"] for x in quality) == row["saved"]
        row["retry_calls"] = sum(x["info"]["observe"]["retry_calls"] for x in quality)
        row["slot_bytes"] = max(x["info"]["reuse"]["slot_bytes"] for x in quality)
        for m in NAMES:
            for k in ("recall", "ndcg"):
                assert np.isclose(
                    row["quality"][m][k], np.mean([x["quality"][m][k] for x in quality])
                )
            if m in ("original", "cached", "observe", "reuse"):
                assert row["quality"][m] == row["quality"]["off"]
        row["checks"] = {}
        for clients, t in row["timings"].items():
            schedule = {}
            per_round = []
            groups = {"retry": {}, "single": {}}
            for mode, expected in t.items():
                logs = sorted(
                    (folder / ds).glob(f"{clients}-*-{mode}.json"),
                    key=lambda p: int(p.stem.split("-")[1]),
                )
                times = []
                elapsed = 0.0
                for repeat, log in enumerate(logs):
                    s, raw = json.loads(log.read_text())
                    assert len(raw) == s["requests"]
                    assert len(set(x[0] for x in raw)) == int(clients)
                    tasks = [(x[0], x[1]) for x in raw]
                    assert tasks == schedule.setdefault(repeat, tasks)
                    times.extend(raw)
                    total += len(raw)
                    elapsed += s["wall"]
                    if repeat == len(per_round):
                        per_round.append({})
                    per_round[repeat][mode] = {k: s[k] for k in KEYS}
                values = dict(qps=len(times) / elapsed, **percentiles([x[3] for x in times]))
                assert all(np.isclose(values[k], expected[k]) for k in KEYS)
                if mode in ("off", "reuse"):
                    for name, g in groups.items():
                        ms = [x[3] for x in times if retry[x[1]] == (name == "retry")]
                        if ms:
                            g[mode] = dict(n=len(ms), **percentiles(ms))
            deltas = [change(x) for x in per_round]
            row["checks"][clients] = dict(
                vs_rc2=change(t),
                vs_original=change(t, "original") if "original" in t else None,
                passed=gate(change(t)),
                round_pass=sum(map(gate, deltas)),
                rounds=deltas,
                groups=groups,
            )
    return dict(requests=total, datasets=data)


def tables(report):
    data = report["datasets"]
    clients = list(next(iter(data.values()))["timings"])

    def sumkey(k):
        return sum(row[k] for row in data.values())

    lines = [
        f"共 {sumkey('queries'):,} 条唯一查询，{sumkey('retries'):,} 条触发重试。按唯一查询统计，复用 {sumkey('saved'):,} / {sumkey('calls'):,} 次计距，节省 {sumkey('saved') / sumkey('calls'):.2%}，重试轮命中率 {sumkey('saved') / sumkey('retry_calls'):.2%}。共核对 {report['requests']:,} 次计时请求。",
        "",
        "| 数据集 | 重试 / 查询 | 节省计距 | 槽空间 KiB | 原生向量 ef64 | 纯向量 ef100 | 纯 BM25 | 五种混合路径 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds, x in data.items():
        q = x["quality"]
        values = " | ".join(
            f"{q[m]['recall']:.3%} / {q[m]['ndcg']:.5f}"
            for m in ("native64", "dense", "bm25", "reuse")
        )
        lines.append(
            f"| {ds} | {x['retries']} / {x['queries']} | {x['saved'] / x['calls']:.2%} | {x['slot_bytes'] // 1024} | {values} |"
        )
    for c in clients:
        lines += [
            "",
            f"## {c} 客户端相对 RC2 的变化",
            "",
            "| 数据集 | QPS | P50 | P95 | P99 | 合并达标 | 逐轮达标 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        rows = [r["checks"][c] for r in data.values()]
        for name, row in zip(data, rows, strict=True):
            values = " | ".join(f"{row['vs_rc2'][k]:+.2f}%" for k in KEYS)
            lines.append(
                f"| {name} | {values} | {'是' if row['passed'] else '否'} | {row['round_pass']}/{len(row['rounds'])} |"
            )
        for base in ("vs_rc2", "vs_original"):
            if rows[0][base]:
                values = " | ".join(f"{median(x[base][k] for x in rows):+.2f}%" for k in KEYS)
                lines.append(
                    f"| 相对{' RC2 ' if base == 'vs_rc2' else '原始混合'}中位数 | {values} | {sum(gate(x[base]) for x in rows)}/{len(rows)} | — |"
                )
    lines += [
        "",
        "## 同场绝对值",
        "",
        "| 数据集 | 客户端 | 路径 | QPS | P50 ms | P95 ms | P99 ms |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for ds, row in data.items():
        for c, methods in row["timings"].items():
            for m, name in NAMES.items():
                if m in methods:
                    values = " | ".join(f"{methods[m][k]:.2f}" for k in KEYS)
                    lines.append(f"| {ds} | {c} | {name} | {values} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    if not __debug__:
        ap.error("Enable assertions")
    report = audit(args.folder)
    (args.folder / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.folder / "tables.md").write_text(tables(report))
