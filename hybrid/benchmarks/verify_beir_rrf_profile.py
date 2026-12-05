"""Verify a tuned RRF profile through the shipped 1.8 SQL entry point."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

import numpy as np
import psycopg

from beir_benchmark import SEED, SQL, load_dataset, tokenize
from evaluate import HERE, ROOT, connection_args, digest, quality, vector_literal
from replay_beir_fusion import rank, split, top10

WEIGHTED = """
SELECT doc_id
FROM vexdb_hybrid.hybrid_search_weighted(%s, %s::floatvector, %s, 11, %s, 50, %s)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.host, args.port, args.user, args.env_file = "127.0.0.1", 15433, "postgres", ROOT / ".vexdb-pg18.env"
    dataset = args.candidates.stem
    _, test = split(list(map(json.loads, args.candidates.read_text().splitlines())))
    profile = json.loads(args.profile.read_text())[dataset]["selected"]["rrf"]
    _, weight, depth, constant = profile
    baseline = json.loads((HERE / "results/local-1.8/beir-local" / dataset / "summary.json").read_text())
    docs, queries, qrels, meta = load_dataset(dataset, 20000, 300)
    key = digest([meta["archive_sha256"], 20000, 300, SEED, baseline["model"]])
    vectors = np.load(HERE / ".cache" / f"beir-queries-{key}.npy", mmap_mode="r")
    source = {qid: (query, v) for (qid, query), v in zip(queries, vectors, strict=True)}
    workload = [(r, tokenize(source[r["qid"]][0]), vector_literal(source[r["qid"]][1])) for r in test]
    metrics = {m: [] for m in ("vector", "current_rrf", "tuned_rrf")}
    warmup = 20
    with psycopg.connect(**connection_args(args), dbname=baseline["database"]) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        conn.execute("SET LOCAL vexdb.ef_search=100")
        conn.execute("SET LOCAL statement_timeout=60000")
        version = conn.execute("SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'").fetchone()[0]
        if version != "1.8":
            raise ValueError(f"Expected 1.8, found {version}")
        for i, (row, tokens, vector) in enumerate(workload[:warmup] + workload):
            qid = row["qid"]
            calls = {
                "vector": (SQL["vector"], (vector, 11)),
                "current_rrf": (SQL["weighted_rrf"], (tokens, vector, 11)),
                "tuned_rrf": (WEIGHTED, (tokens, vector, weight, depth, constant)),
            }
            order = tuple(calls)
            offset = i % len(order)
            for method in order[offset:] + order[:offset]:
                query, params = calls[method]
                start = perf_counter_ns()
                hits = conn.execute(query, params, prepare=False).fetchall()
                ms = (perf_counter_ns()-start)/1e6
                if i >= warmup:
                    ranked = top10((docs[hit[0]-1]["docid"] for hit in hits), qid)
                    if method == "tuned_rrf" and ranked != rank(row, *profile):
                        raise RuntimeError(f"SQL and replay disagree for query {qid}")
                    metrics[method].append((*quality(ranked, qrels[qid], 10), ms))
    result = {
        "dataset": dataset, "queries": len(test), "extension": version, "profile": profile,
        "methods": {m: {"ndcg@10": mean(r[0] for r in vals), "recall@10": mean(r[1] for r in vals),
                        "p95_ms": float(np.percentile([r[2] for r in vals], 95))}
                    for m, vals in metrics.items()},
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
