"""Tune fusion on one query partition and measure on its held-out complement."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np

from evaluate import quality

WEIGHTS = (0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9)
DEPTHS = (10, 20, 50)
RRF_K = (10, 30, 60)
CURRENT = ("rrf", 0.2, 50, 10)


def top10(ids, qid):
    return [doc for doc in ids if doc != qid][:10]


def split(rows):
    order = sorted(rows, key=lambda r: sha256(("fusion18:" + r["qid"]).encode()).digest())
    middle = len(order)//2
    return order[:middle], order[middle:]


def rank(row, method, weight, depth, k):
    scores = {}
    for candidates, factor in ((row["text"][:depth], weight), (row["vector"], 1-weight)):
        if not candidates:
            continue
        low, high = candidates[-1][1], candidates[0][1]
        for i, (doc, raw) in enumerate(candidates, 1):
            contribution = factor / (k+i) if method == "rrf" else factor * (
                (raw-low)/(high-low) if high > low else 1.0
            )
            scores[doc] = scores.get(doc, 0.0) + contribution
    return top10(sorted(scores, key=lambda doc: (-scores[doc], doc)), row["qid"])


def evaluate(train, test):
    trials = [(m, w, d, k) for m in ("rrf", "linear")
              for w, d, k in product(WEIGHTS, DEPTHS, RRF_K if m == "rrf" else (0,))]

    def vector(row):
        return top10((d for d, _ in row["vector"]), row["qid"])

    def gap(row):
        scores = [score for doc, score in row["vector"] if doc != row["qid"]]
        return scores[0] - scores[4] if len(scores) >= 5 else float("inf")

    def assess(rows, ranking):
        return [quality(ranking(r), r["qrels"], 10) for r in rows]

    training_scores = {c: mean(q[0] for q in assess(train, lambda r: rank(r, *c))) for c in trials}
    selected = {m: max((c for c in trials if c[0] == m), key=training_scores.get) for m in ("rrf", "linear")}
    best = max(selected.values(), key=training_scores.get)
    train_vector = assess(train, vector)
    train_hybrid = assess(train, lambda r: rank(r, *best))
    thresholds = sorted({gap(r) for r in train})
    eligible = [t for t in thresholds if sum(gap(r) <= t for r in train) <= 0.30*len(train)]
    threshold = max(
        [float("-inf"), *eligible],
        key=lambda t: sum(h[0]-v[0] for r, v, h in zip(train, train_vector, train_hybrid) if gap(r) <= t),
    )
    test_vector = assess(test, vector)
    rng = np.random.default_rng(20261123)

    def report(outcomes):
        delta = np.array([h[0]-v[0] for v, h in zip(test_vector, outcomes, strict=True)])
        boot = delta[rng.integers(0, len(delta), (2500, len(delta)))].mean(axis=1)
        return {"ndcg@10": mean(q[0] for q in outcomes), "recall@10": mean(q[1] for q in outcomes),
                "ndcg_delta_ci95": np.percentile(boot, [2.5, 97.5]).tolist()}

    gated = lambda r: rank(r, *best) if gap(r) <= threshold else vector(r)
    return {
        "train_queries": len(train), "test_queries": len(test), "selected": selected,
        "vector": report(test_vector),
        "current_rrf": report(assess(test, lambda r: rank(r, *CURRENT))),
        **{method: report(assess(test, lambda r: rank(r, *c))) for method, c in selected.items()},
        "gated": {**report(assess(test, gated)), "fusion": best,
                  "margin_threshold": threshold if np.isfinite(threshold) else None,
                  "routed_to_hybrid": sum(gap(r) <= threshold for r in test)},
    }


def diagnostic(rows):
    def positives(row, key):
        labels = row["qrels"]
        return {doc for doc, _ in row[key] if doc != row["qid"] and labels.get(doc, 0) > 0}

    recalls = []
    oracle = []
    extra = 0
    for r in rows:
        v, b = (positives(r, k) for k in ("vector", "text"))
        denom = sum(rel > 0 for rel in r["qrels"].values())
        recalls.append((len(v)/denom, len(b)/denom, len(v | b)/denom))
        extra += bool(b-v)
        ideal = sorted(v | b, key=lambda d: (-r["qrels"][d], d))[:10]
        oracle.append(quality(ideal, r["qrels"], 10))
    v, b, union = map(mean, zip(*recalls))
    return {"queries": len(rows), "vector_recall": v, "bm25_recall": b, "union_recall": union,
            "queries_with_new_bm25_positives": extra, "oracle_ndcg@10": mean(x[0] for x in oracle),
            "current_rrf_ranking_mismatches": sum(rank(r, *CURRENT) != r["expected_rrf"] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = {}
    for p in args.candidates:
        rows = list(map(json.loads, p.read_text().splitlines()))
        result[p.stem] = {"candidates": diagnostic(rows), **evaluate(*split(rows))}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
