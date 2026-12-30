"""Audit all rank logs and compute paired query bootstrap intervals."""

import json
from pathlib import Path
import sys
import numpy as np
import retry_fixture as f
from standard_metrics import quality


def read(path):
    return json.loads(path.read_text())


def arm(out, name, m, n, r):
    wall, rows = read(out / f"{name}-{m}-{n}-{r}.json")
    hits = {}
    for i, ms, ids in rows:
        assert len(set(ids)) == len(ids) and hits.setdefault(i, ids) == ids and ms > 0
    return hits, len(rows) / wall, np.percentile([x[1] for x in rows], 95)


def audit(out):
    b = read(out / "beir.json")
    rng = np.random.default_rng(202612)
    ci = {}
    for ds in f.DATASETS:
        ids, qs, labels = f.inputs(ds)
        vals = {}
        samples = rng.integers(0, len(qs), size=(5000, len(qs)))
        for m in ("linear", "rrf", "original", "off", "reuse"):
            ref = None
            for n in (1, 16):
                hits, qps, p95 = arm(out, ds, m, n, 0)
                assert ref is None or ref == hits
                ref = hits
                x = b[ds][str(n)][m]
                vals[m] = np.array(
                    [
                        quality([ids[j - 1] for j in hits[i]], labels[q[0]])
                        for i, q in enumerate(qs)
                    ]
                )
                assert np.allclose(
                    [x["ndcg"], x["recall"], x["qps"], x["p95"]],
                    [*vals[m].mean(axis=0), qps, p95],
                )
        ci[ds] = {}
        for m in ("linear", "rrf"):
            diff = vals["reuse"] - vals[m]
            ci[ds][m] = dict(
                zip(
                    ("ndcg", "recall"),
                    np.percentile(
                        diff[samples].mean(axis=1), [2.5, 97.5], axis=0
                    ).T.tolist(),
                )
            )
    repeat = read(out / "repeat/sift.json")
    first = read(out / "sift.json")
    for name, x in repeat.items():
        x["rounds"] = []
        for r in range(4):
            delta = {}
            for mode in ("off", "reuse"):
                hits, q, p = arm(out / "repeat", name, mode, 16, r)
                if mode == "off":
                    baseline = hits, q, p
                else:
                    assert baseline[0] == hits and len(hits) == 10000
                    delta = dict(qps=q / baseline[1] - 1, p95=p / baseline[2] - 1)
            x["rounds"].append(delta)
        assert (
            x["timings"]["16"]["reuse"]["recall"]
            == first[name]["timings"]["1"]["off"]["recall"]
        )
    return dict(beir=b, paired95=ci, sift=first, sift16=repeat)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    out = Path(sys.argv[1])
    (out / "audit.json").write_text(json.dumps(audit(out), indent=2) + "\n")
