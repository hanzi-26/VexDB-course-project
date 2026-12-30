"""Reproduce VexDB Python example fusion semantics on Lite, and test SIFT."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from time import perf_counter as now

import retry_trial as t
import h5py
import numpy as np
import psycopg
from sift_concurrency import DATA, write_json
from standard_metrics import quality


def fuse(b, v, rrf):
    scores = {}
    if rrf:
        for rows in (b, v):
            for rank, (i, _) in enumerate(rows, 1):
                scores[i] = scores.get(i, 0.0) + 1 / (60 + rank)
    else:
        if b:
            low = min(s for _, s in b)
            span = max(s for _, s in b) - low or 1.0
            for i, s in b:
                scores[i] = 0.6 * ((s - low) / span)
        for i, s in v:
            scores[i] = scores.get(i, 0.0) + 0.4 * s
    return tuple(sorted(scores, key=scores.get, reverse=True)[:10])


def hybrid(c, q, mode):
    if mode not in ("linear", "rrf"):
        return tuple(h.doc_id for h in t.run(c, mode, q))
    _, terms, vec, ex = q
    b = c.execute(
        "SELECT * FROM vexdb_hybrid.bm25_search(%s::text[],21)", (terms,), prepare=True
    ).fetchall()
    v = c.execute(
        "SELECT doc_id,1-(embedding <=> %s::floatvector) FROM vexdb_hybrid.docs WHERE 1-(embedding <=> %s::floatvector)>0.3 ORDER BY embedding <=> %s::floatvector LIMIT 21",
        (vec, vec, vec),
        prepare=True,
    ).fetchall()

    def clean(rows):
        return [(i, s) for i, s in rows if i != ex][:20]

    return fuse(clean(b), clean(v), mode == "rrf")


def prepare(c, mode, ef):
    if not ef:
        t.setup(c, mode)
    else:
        t.trial.configure(c)
        c.execute("BEGIN READ ONLY")
        c.execute("LOCK TABLE vectors IN SHARE MODE NOWAIT")
        c.execute(
            "SELECT set_config('vexdb.ef_search',%s,true),set_config('vexdb.retry_distances',%s,true)",
            (str(ef), mode),
        )


def measure(cfg, qs, n, mode, fn, ef, repeat, requests, *, setup=prepare, warmup=None):
    order = np.random.default_rng(2612 + repeat).permutation(len(qs)).tolist()
    schedule = (order * (requests // len(qs) + 1))[:requests]
    clock = []
    barrier = Barrier(n, action=lambda: clock.append(now()))

    def work(w):
        try:
            with psycopg.connect(**cfg, autocommit=True) as c:
                setup(c, mode, ef)
                for j in range(warmup if warmup is not None else (8 if ef else 2)):
                    fn(c, qs[order[(w + j * n) % len(order)]], mode)
                rows = []
                barrier.wait(timeout=180)
                for i in schedule[w::n]:
                    start = now()
                    ids = fn(c, qs[i], mode)
                    end = now()
                    rows.append((i, (end - start) * 1000, ids))
                return end, rows
        except BaseException:
            barrier.abort()
            raise

    with ThreadPoolExecutor(n) as pool:
        parts = list(pool.map(work, range(n)))
    wall = max(x for x, _ in parts) - clock[0]
    rows = [x for _, batch in parts for x in batch]
    return wall, rows


def compare(out, name, cfg, qs, methods, fn, metric, ef=0, repeats=1, clients=(1, 16)):
    report = {}
    refs = {}
    for n in clients:
        runs = {m: [] for m in methods}
        for rep in range(repeats):
            for mode in methods[:: 1 if (rep + (n == 16)) % 2 == 0 else -1]:
                wall, rows = measure(cfg, qs, n, mode, fn, ef, rep, max(64, len(qs)))
                for i, ms, ids in rows:
                    key = (
                        i,
                        "shared"
                        if ef or mode in ("original", "off", "reuse")
                        else mode,
                    )
                    assert refs.setdefault(key, ids) == ids, (name, mode, i)
                runs[mode].append((wall, rows))
                (out / f"{name}-{mode}-{n}-{rep}.json").write_text(
                    json.dumps([wall, rows])
                )
                print(name, n, rep, mode, round(len(rows) / wall, 1), flush=True)
        report[n] = {}
        for mode, runs_m in runs.items():
            times = [ms for _, rows in runs_m for _, ms, _ in rows]
            hits = {i: ids for _, rows in runs_m for i, _, ids in rows}
            assert len(hits) == len(qs)
            report[n][mode] = dict(
                requests=len(times),
                qps=len(times) / sum(w for w, _ in runs_m),
                **dict(
                    zip(
                        ("p50", "p95", "p99"),
                        np.percentile(times, [50, 95, 99]).tolist(),
                    )
                ),
                **metric(hits),
            )
    return report


def beir(ds, out):
    ids, qs, labels = t.fixture.inputs(ds)
    lookup = {d: i + 1 for i, d in enumerate(ids)}
    qs = [(*q, lookup.get(q[0])) for q in qs]

    def metric(hits):
        values = [
            quality([ids[j - 1] for j in found], labels[qs[i][0]])
            for i, found in sorted(hits.items())
        ]
        return dict(zip(("ndcg", "recall"), np.mean(values, axis=0).tolist()))

    return compare(
        out,
        ds,
        t.fixture.config(ds),
        qs,
        ["linear", "rrf", "original", "off", "reuse"],
        hybrid,
        metric,
    )


def sift(out, followup=False):
    cfg = dict(t.fixture.config("fiqa"), dbname="retry_sift")
    with h5py.File(DATA) as h:
        qs = [json.dumps(x.tolist()) for x in h["test"]]
        truth = h["neighbors"][:, :10]
    assert len(qs) == 10000

    def metric(hits):
        return dict(
            recall=sum(
                len(set(found[:10]) & set(truth[i])) for i, found in hits.items()
            )
            / 100000
        )

    result = {}
    for ef, k in [(100, 101), (100, 10), (50, 10), (200, 10)]:
        name = f"sift-{ef}-{k}"

        def search(c, q, m):
            return tuple(
                i
                for (i,) in c.execute(
                    f"SELECT id FROM vectors ORDER BY embedding <-> %s::floatvector LIMIT {k}",
                    (q,),
                    prepare=True,
                )
            )

        counters = []
        with psycopg.connect(**cfg, autocommit=True) as c:
            prepare(c, "reuse", ef)
            assert c.execute("select count(*) from vectors").fetchone()[0] == 1000000
            for q in qs[:256]:
                assert len(search(c, q, "reuse")) == k
                info = t.telemetry(c)
                assert info["slot_bytes"] > 0
                counters.append(info)
        result[name] = dict(
            probes=len(counters),
            retries=sum(x["rounds"] > 1 for x in counters),
            saved=sum(x["reused"] for x in counters),
            calls=sum(x["initial_calls"] + x["retry_calls"] for x in counters),
            timings=compare(
                out,
                name,
                cfg,
                qs,
                ["off", "reuse"],
                search,
                metric,
                ef,
                repeats=4 if followup else 1,
                clients=(16,) if followup else (1, 16),
            ),
        )
        write_json(out / "sift.json", result)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True, parents=True)
    if sys.argv[2] == "beir":
        results = {}
        for ds in t.fixture.DATASETS:
            results[ds] = beir(ds, out)
            write_json(out / "beir.json", results)
    elif sys.argv[2] == "sift16":
        sift(out, True)
    elif sys.argv[2] == "sift":
        sift(out)
