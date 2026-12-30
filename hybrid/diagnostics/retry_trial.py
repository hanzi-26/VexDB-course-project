"""Same-index, fixed-count PG comparison. Only dedicated retry_* fixtures."""

import argparse
from collections import namedtuple
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path

import retry_fixture as fixture
import balanced_trial as trial
import numpy as np
import psycopg
from standard_metrics import quality

Hit = namedtuple("Hit", ["doc_id"])
MODES = ("off", "observe", "reuse")
BASELINES = ("native64", "dense", "bm25", "original", "cached")


def setup(c, mode, locked=True, readonly=True):
    trial.configure(c)
    c.execute("BEGIN READ ONLY" if readonly else "BEGIN READ WRITE")
    if mode == "native64":
        c.execute("SET LOCAL vexdb.ef_search=64")
    if mode not in MODES:
        mode = "off"
    if locked:
        c.execute("LOCK TABLE vexdb_hybrid.docs IN SHARE MODE NOWAIT")
    c.execute("SELECT set_config('vexdb.retry_distances',%s,true)", (mode,))


def run(c, method, q):
    if method in MODES:
        return trial.call(c, "balanced", q)
    if method in ("original", "cached"):
        return trial.call(c, method, q)
    _, terms, vector, exclude = q
    if method in ("dense", "native64"):
        rows = c.execute(
            "SELECT doc_id FROM vexdb_hybrid.docs ORDER BY embedding <=> %s::floatvector LIMIT 11",
            (vector,),
            prepare=True,
        ).fetchall()
    elif method == "bm25":
        rows = c.execute(
            "SELECT doc_id FROM vexdb_hybrid.bm25_search(%s::text[],11)", (terms,), prepare=True
        ).fetchall()
    else:
        raise ValueError(method)
    return [Hit(i) for (i,) in rows if i != exclude][:10]


def telemetry(c):
    return json.loads(c.execute("SELECT public.vexdb_last_search_info()").fetchone()[0])


def verify(cfg, queries, ids, labels):
    records = []
    ref = {m: {} for m in BASELINES + MODES}
    with ExitStack() as stack:

        def session(mode, **kw):
            c = stack.enter_context(psycopg.connect(**cfg, autocommit=True))
            setup(c, mode, **kw)
            return c

        conns = {m: session(m) for m in MODES}
        native = session("native64")
        fallback = [session("reuse", locked=False), session("reuse", readonly=False)]
        for k, q in enumerate(queries):
            qid = q[0]
            results = {}
            info = {}
            for m, c in conns.items():
                results[m] = run(c, m, q)
                info[m] = telemetry(c)
            base = conns["off"]
            for m in BASELINES:
                results[m] = run(native if m == "native64" else base, m, q)
            assert (
                results["original"]
                == results["cached"]
                == results["off"]
                == results["observe"]
                == results["reuse"]
            ), qid
            if k < 5:
                for c in fallback:
                    assert run(c, "reuse", q) == results["off"]
                    assert telemetry(c)["slot_bytes"] == 0
            a, b = info["observe"], info["reuse"]
            assert info["off"]["slot_bytes"] == 0 and info["off"]["route"] == "graph"
            assert a["distance_counted"] and b["distance_counted"] and a["initial_calls"] > 0, info
            assert 0 < a["slot_bytes"] <= 262144 and a["reused"] == 0
            assert all(
                a[x] == b[x]
                for x in (
                    "rounds",
                    "graph_ef",
                    "slot_bytes",
                    "initial_calls",
                    "retry_calls",
                    "retry_matches",
                )
            )
            assert a["rounds"] == info["off"]["rounds"] and b["reused"] == a["retry_matches"]
            assert (
                a["distance_calls"]
                == a["initial_calls"] + a["retry_calls"]
                == b["distance_calls"] + b["reused"]
            )
            metrics = {}
            for m, hits in results.items():
                ref[m][qid] = tuple(h.doc_id for h in hits)
                ndcg, recall = quality([ids[h.doc_id - 1] for h in hits], labels[qid])
                metrics[m] = dict(ndcg=ndcg, recall=recall)
            records.append(dict(qid=qid, info=info, quality=metrics))
    return ref, records


def benchmark(ds, args):
    ids, qs, labels = fixture.inputs(ds)
    exclude = {d: i + 1 for i, d in enumerate(ids)}
    queries = [(*q, exclude.get(q[0])) for q in qs]
    cfg = fixture.config(ds)
    if args.followup:
        # Revalidate the two measured arms against each other and the prior
        # per-query scores. Avoid retiming unrelated full-corpus BM25 here.
        records = json.loads((args.followup / ds / "quality.json").read_text())
        assert [r["qid"] for r in records] == [q[0] for q in queries]
        ref = {"off": {}, "reuse": {}}
        with ExitStack() as stack:
            conns = {}
            for mode in ref:
                conn = stack.enter_context(psycopg.connect(**cfg, autocommit=True))
                setup(conn, mode)
                conns[mode] = conn
            for rec, q in zip(records, queries, strict=True):
                before = run(conns["off"], "off", q)
                after = run(conns["reuse"], "reuse", q)
                assert before == after
                assert telemetry(conns["reuse"]) == rec["info"]["reuse"]
                n, r = quality([ids[h.doc_id - 1] for h in before], labels[q[0]])
                assert rec["quality"]["off"] == dict(ndcg=n, recall=r)
                for m in ref:
                    ref[m][q[0]] = tuple(h.doc_id for h in before)
    else:
        ref, records = verify(cfg, queries, ids, labels)
    out = args.out / ds
    out.mkdir()
    (out / "quality.json").write_text(json.dumps(records))
    total = sum(r["info"]["observe"]["distance_calls"] for r in records)
    saved = sum(r["info"]["reuse"]["reused"] for r in records)
    summary = dict(
        queries=len(qs),
        calls=total,
        saved=saved,
        retries=sum(r["info"]["off"]["rounds"] > 1 for r in records),
        quality={
            m: {
                k: float(np.mean([r["quality"][m][k] for r in records])) for k in ("ndcg", "recall")
            }
            for m in records[0]["quality"]
        },
        timings={},
    )
    print(ds, "verified", len(qs), "saved", saved, "of", total, flush=True)
    methods = MODES + BASELINES if args.baselines else MODES
    if args.followup:
        methods = ("off", "reuse")
    for clients in args.clients:
        samples = {m: [] for m in methods}
        for repeat in range(args.repeats):
            start = repeat % len(methods)
            for m in methods[start:] + methods[:start]:
                stats, raw = trial.measure(
                    cfg,
                    queries,
                    ref[m],
                    clients,
                    m,
                    repeat,
                    0,
                    args.requests,
                    "retry_trial",
                    setup=partial(setup, mode=m),
                    execute=run,
                )
                samples[m].append((stats, raw))
                (out / f"{clients}-{repeat}-{m}.json").write_text(json.dumps([stats, raw]))
        summary["timings"][clients] = {
            m: dict(
                qps=sum(s["requests"] for s, _ in runs) / sum(s["wall"] for s, _ in runs),
                **trial.percentiles([x for _, raw in runs for x in raw]),
            )
            for m, runs in samples.items()
        }
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--datasets", nargs="+", default=fixture.DATASETS, choices=fixture.DATASETS)
    p.add_argument("--clients", nargs="*", type=int, default=[1, 16])
    p.add_argument("--requests", type=int, default=320)
    p.add_argument("--repeats", type=int, default=3)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--baselines", action="store_true")
    modes.add_argument(
        "--followup", type=Path, help="Same-index off/reuse follow-up on a completed trial"
    )
    args = p.parse_args()
    if not __debug__ or args.repeats < 1 or any(not 1 <= n <= args.requests for n in args.clients):
        p.error("Enable assertions and check workload size")
    args.out.mkdir(parents=True, exist_ok=False)
    report = {}
    for ds in args.datasets:
        report[ds] = benchmark(ds, args)
        (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
