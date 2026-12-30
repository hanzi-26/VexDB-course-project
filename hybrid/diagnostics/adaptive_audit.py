"""Independently validate schedules, ranks, quantiles and quality against prior evidence."""

import json
from pathlib import Path
from statistics import median
import sys
import numpy as np


def audit(folder, previous):
    prior = json.loads(previous.read_text())
    result = {}
    for kind in ("sift", "hybrid"):
        result[kind] = cases = json.loads((folder / (kind + ".json")).read_text())
        for key, row in cases.items():
            old = (
                prior["sift16"][key]["timings"]["16"]["off"]
                if kind == "sift"
                else prior["beir"][key]["16"]["off"]
            )
            assert all(
                np.isclose(v, old[k], rtol=0, atol=1e-12)
                for k, v in row["quality"].items()
            )
            reference = {}
            schedules = {}
            for mode, values in row["timing"].items():
                wall = 0
                times = []
                for r in range(6):
                    elapsed, rows = json.loads(
                        (folder / f"{key}-16-{r}-{mode}.json").read_text()
                    )
                    indices = [x[0] for x in rows]
                    assert schedules.setdefault(r, indices) == indices
                    assert len(set(indices)) == row.get("queries", 10000)
                    for i, ms, ids in rows:
                        assert reference.setdefault(i, ids) == ids and ms > 0
                        times.append(ms)
                    wall += elapsed
                assert len(times) == values["requests"]
                assert np.allclose(
                    [values[k] for k in ("qps", "p50", "p95", "p99")],
                    [len(times) / wall, *np.percentile(times, [50, 95, 99])],
                )
            for base in ("off", "reuse"):
                row["vs_" + base] = {
                    k: 100 * (row["timing"]["auto"][k] / row["timing"][base][k] - 1)
                    for k in ("qps", "p50", "p95", "p99")
                }
            if kind == "sift":
                assert row["allocated"] == (256 if key.endswith("-101") else 0)
    assert len(result["sift"]) == 4 and len(result["hybrid"]) == 7
    for base in ("off", "reuse"):
        result["median_vs_" + base] = {
            k: median(r["vs_" + base][k] for r in result["hybrid"].values())
            for k in ("qps", "p50", "p95", "p99")
        }
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    d = Path(sys.argv[1])
    result = audit(d, Path(sys.argv[2]))
    (d / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["median_vs_off"], result["median_vs_reuse"])
