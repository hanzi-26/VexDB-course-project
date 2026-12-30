"""Compare forced off, unconditional reuse and budget-aware reuse on the same indexes."""

import json
import sys
from pathlib import Path
from itertools import permutations
import official_compare as b
import retry_trial as t
import numpy as np
import psycopg
import h5py

MODES = ("off", "reuse", "auto")


def bench(out, key, cfg, qs, fn, setup, metric, requests, clients=16, rounds=6):
    refs = {}
    runs = {m: [] for m in MODES}
    for rep, order in enumerate(list(permutations(MODES))[:rounds]):
        for m in order:
            wall, rows = b.measure(
                cfg, qs, clients, m, fn, 0, rep, requests, setup=setup, warmup=16
            )
            for i, ms, ids in rows:
                assert refs.setdefault(i, ids) == ids, (key, m, i)
            (out / f"{key}-{clients}-{rep}-{m}.json").write_text(
                json.dumps([wall, rows])
            )
            runs[m].append((wall, [x[1] for x in rows]))
        print(key, clients, rep, flush=True)
    assert len(refs) == len(qs)

    def summary(parts):
        times = [v for _, a in parts for v in a]
        return dict(
            qps=len(times) / sum(w for w, _ in parts),
            requests=len(times),
            **dict(
                zip(("p50", "p95", "p99"), np.percentile(times, [50, 95, 99]).tolist())
            ),
        )

    return dict(
        quality=metric(refs),
        timing={m: summary(v) for m, v in runs.items()},
        rounds={m: [summary([r]) for r in v] for m, v in runs.items()},
    )


def sift(out):
    cfg = dict(t.fixture.config("fiqa"), dbname="retry_sift")
    with h5py.File(b.DATA) as h:
        qs = [json.dumps(x.tolist()) for x in h["test"]]
        truth = h["neighbors"][:, :10]
    assert len(qs) == 10000

    def metric(refs):
        return dict(
            recall=sum(len(set(v[:10]) & set(truth[i])) for i, v in refs.items())
            / 100000
        )

    data = {}
    for ef, k in [(100, 10), (100, 101), (50, 10), (200, 10)]:
        key = f"sift-{ef}-{k}"

        def setup(c, m, _):
            b.prepare(c, m, ef)
            if k == 101:
                c.execute("SET LOCAL vexdb.retry_budget=101")

        def search(c, q, m):
            return tuple(
                i
                for (i,) in c.execute(
                    f"SELECT id FROM vectors ORDER BY embedding <-> %s::floatvector LIMIT {k}",
                    (q,),
                    prepare=True,
                )
            )

        with psycopg.connect(**cfg, autocommit=True) as c:
            setup(c, "auto", 0)
            info = []
            for q in qs[:256]:
                assert len(search(c, q, "auto")) == k
                x = t.telemetry(c)
                assert (x["slot_bytes"] > 0) == (k > ef)
                info.append(x)
        row = bench(out, key, cfg, qs, search, setup, metric, len(qs))
        row.update(
            probes=len(info),
            allocated=sum(x["slot_bytes"] > 0 for x in info),
            retries=sum(x["rounds"] > 1 for x in info),
            saved=sum(x["reused"] for x in info),
        )
        data[key] = row
        b.write_json(out / "sift.json", data)


def hybrid(out):
    data = {}
    for ds in t.fixture.DATASETS:
        cfg = t.fixture.config(ds)
        ids, qs, labels = t.fixture.inputs(ds)
        exclude = {d: i + 1 for i, d in enumerate(ids)}
        qs = [(*q, exclude.get(q[0])) for q in qs]

        def setup(c, m, _):
            t.setup(c, "off")
            c.execute("SELECT set_config('vexdb.retry_distances',%s,true)", (m,))

        def search(c, q, m):
            return tuple(h.doc_id for h in t.trial.call(c, "balanced", q))

        def metric(refs):
            return dict(
                zip(
                    ("ndcg", "recall"),
                    np.mean(
                        [
                            t.quality([ids[j - 1] for j in v], labels[qs[i][0]])
                            for i, v in refs.items()
                        ],
                        axis=0,
                    ).tolist(),
                )
            )

        info = []
        with psycopg.connect(**cfg, autocommit=True) as c:
            setup(c, "auto", 0)
            for q in qs:
                values = []
                for m in MODES:
                    c.execute(
                        "SELECT set_config('vexdb.retry_distances',%s,true)", (m,)
                    )
                    values.append(t.trial.call(c, "balanced", q))
                    x = t.telemetry(c)
                    if m == "reuse":
                        forced = x
                    if m == "auto":
                        assert x == forced and x["slot_bytes"] > 0, x
                        info.append(x)
                assert values[0] == values[1] == values[2]
                assert c.execute("SHOW vexdb.retry_budget").fetchone() == ("0",)
                t.run(c, "dense", q)
                assert t.telemetry(c)["slot_bytes"] == 0
            c.execute("SET LOCAL vexdb.ef_search=101")
            search(c, qs[0], "auto")
            assert t.telemetry(c)["slot_bytes"] == 0
        row = bench(out, ds, cfg, qs, search, setup, metric, 2048)
        row.update(
            queries=len(qs),
            retries=sum(x["rounds"] > 1 for x in info),
            saved=sum(x["reused"] for x in info),
        )
        data[ds] = row
        b.write_json(out / "hybrid.json", data)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for target in sys.argv[2:]:
        {"sift": sift, "hybrid": hybrid}[target](out)
