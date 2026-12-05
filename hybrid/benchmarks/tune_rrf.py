"""Fit weighted RRF on train, and evaluate one frozen configuration on dev."""

import argparse
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np

from evaluate import HERE, ROOT, load_inputs, quality, sha256

TEXT_WEIGHTS = (0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)
TEXT_DEPTHS = (3, 5, 10, 20, 50)
RRF_CONSTANTS = (10, 30, 60)


def read_candidates(path, required_split):
    with path.open() as file:
        metadata = json.loads(next(file))
        rows = [json.loads(line) for line in file]
    if metadata["split"] != required_split:
        raise ValueError(f"Expected {required_split} candidates")
    docs, _, qrels, hashes = load_inputs(ROOT / "benchmarks/miracl-zh", metadata["subset"], required_split)
    if hashes != metadata["dataset_sha256"]:
        raise ValueError("Candidate file does not match the benchmark data")
    doc_order = {doc["docid"]: i for i, doc in enumerate(docs)}
    return metadata, rows, qrels, doc_order


def weighted_ranking(row, depth, weight, rrf_k, top_k, doc_order):
    scores = {doc: (1 - weight) / (rrf_k + rank) for rank, doc in enumerate(row["vector"], 1)}
    for rank, doc in enumerate(row["text"][:depth], 1):
        scores[doc] = scores.get(doc, 0) + weight / (rrf_k + rank)
    return sorted(scores, key=lambda doc: (-scores[doc], doc_order[doc]))[:top_k]


def evaluate(rows, qrels, order, meta, config=None):
    k = meta["top_k"]
    outcomes = []
    for row in rows:
        ranked = row["vector_top_k"] if config is None else weighted_ranking(
            row, config["k_text"], config["text_weight"], config["rrf_k"], k, order
        )
        outcomes.append(quality(ranked, qrels[row["qid"]], k))
    return outcomes


def aggregate(results):
    return {"ndcg": mean(row[0] for row in results), "recall": mean(row[1] for row in results)}


def fit(path):
    meta, rows, qrels, order = read_candidates(path, "train")
    trials = []
    for depth, weight, constant in product(TEXT_DEPTHS, TEXT_WEIGHTS, RRF_CONSTANTS):
        if depth > meta["k_text"]:
            continue
        config = {"k_text": depth, "text_weight": weight, "rrf_k": constant}
        trials.append({"config": config, **aggregate(evaluate(rows, qrels, order, meta, config))})
    trials.sort(key=lambda row: (-row["ndcg"], row["config"]["k_text"], row["config"]["text_weight"]))
    pure_vector = aggregate(evaluate(rows, qrels, order, meta))
    return {
        "selected": trials[0], "vector": pure_vector, "queries": len(rows),
        "train_candidates_sha256": sha256(path), "training": meta,
        "trials": trials,
    }


def check(path, fit_result):
    meta, rows, qrels, order = read_candidates(path, "dev")
    train = fit_result["training"]
    for key in ("subset", "k_text", "k_vec", "top_k", "ef_search"):
        if train[key] != meta[key]:
            raise ValueError(f"Evaluation differs from training on {key}")
    config = fit_result["selected"]["config"]
    vector = evaluate(rows, qrels, order, meta)
    equal_rrf = evaluate(rows, qrels, order, meta, {
        "k_text": meta["k_text"], "text_weight": 0.5, "rrf_k": 60,
    })
    weighted = evaluate(rows, qrels, order, meta, config)
    delta = np.array([w[0] - v[0] for w, v in zip(weighted, vector, strict=True)])
    rng = np.random.default_rng(20261121)
    boot = delta[rng.integers(0, len(delta), size=(4000, len(delta)))].mean(axis=1)
    return {
        "config": config, "queries": len(rows), "top_k": meta["top_k"],
        "vector": aggregate(vector), "equal_rrf": aggregate(equal_rrf),
        "weighted_rrf": aggregate(weighted),
        "delta_vs_vector": {
            "ndcg": float(delta.mean()),
            "bootstrap_ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
            "improved": int((delta > 1e-12).sum()), "regressed": int((delta < -1e-12).sum()),
        },
        "dev_candidates_sha256": sha256(path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "check"))
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fitted", type=Path, default=HERE / "results/rrf-tuning/fit.json")
    args = parser.parse_args()
    result = fit(args.candidates) if args.stage == "fit" else check(
        args.candidates, json.loads(args.fitted.read_text())
    )
    with args.output.open("x") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("trials", "training")}, indent=2))


if __name__ == "__main__":
    main()
