"""Check the installed weighted RRF against the frozen ranking and time live SQL."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

import numpy as np
import psycopg

from evaluate import HERE, ROOT, HYBRID, VECTOR, connection_args, digest, load_inputs, quality, tokens, vector_literal
from tune_rrf import read_candidates, weighted_ranking

WEIGHTED = """
SELECT * FROM vexdb_hybrid.hybrid_search_weighted(%s, %s::floatvector, %s, %s, %s, %s, %s)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--port", type=int, default=15433)
    args = parser.parse_args()
    args.host, args.user, args.env_file = "127.0.0.1", "postgres", ROOT / ".vexdb-pg18.env"
    result_dir = HERE / "results/rrf-tuning"
    baseline = json.loads((HERE / "results/miracl-10k-dev/summary.json").read_text())
    frozen = json.loads((result_dir / "dev-summary.json").read_text())
    config = frozen["config"]
    meta, candidates, qrels, order = read_candidates(result_dir / "dev.jsonl", "dev")
    docs, queries, _, hashes = load_inputs(ROOT / "benchmarks/miracl-zh", meta["subset"], "dev")
    key = digest([hashes["topics.miracl-v1.0-zh-dev.tsv"], baseline["model"]])
    vectors = np.load(HERE / ".cache" / f"queries-{key}.npy", mmap_mode="r")
    lookup = {qid: (tokens(text), vector_literal(v))
              for (qid, text), v in zip(queries, vectors, strict=True)}
    modes = ("vector", "equal_rrf", "weighted_rrf")
    results = {mode: [] for mode in modes}
    k = meta["top_k"]
    mismatch_queries = []
    scored_queries = []
    with psycopg.connect(**connection_args(args), dbname=baseline["database"]) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        conn.execute("SELECT set_config('vexdb.ef_search', %s, true)", (str(meta["ef_search"]),))
        extension = conn.execute("SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'").fetchone()[0]
        if extension not in ("1.4", "1.5", "1.6", "1.7", "1.8", "1.9", "1.10", "1.11"):
            raise RuntimeError(f"Expected weighted RRF extension 1.4 through 1.11, found {extension}")
        warmup = 20
        for i, row in enumerate(candidates[:warmup] + candidates):
            qid = row["qid"]
            words, vector = lookup[qid]
            calls = {
                "vector": (VECTOR, (vector, k)),
                "equal_rrf": (HYBRID, (words, vector, k, meta["k_text"], meta["k_vec"], "rrf")),
                "weighted_rrf": (
                    WEIGHTED, (words, vector, config["text_weight"], k,
                               config["k_text"], meta["k_vec"], config["rrf_k"]),
                ),
            }
            offset = i % len(modes)
            ranks = {}
            for mode in modes[offset:] + modes[:offset]:
                statement, params = calls[mode]
                start = perf_counter_ns()
                rows = conn.execute(statement, params, prepare=False).fetchall()
                elapsed = (perf_counter_ns() - start) / 1e6
                if i >= warmup:
                    ranking = [docs[id - 1]["docid"] for id, *_ in rows]
                    ndcg, recall = quality(ranking, qrels[qid], k)
                    results[mode].append((ndcg, recall, elapsed))
                    ranks[mode] = ranking
            if i >= warmup:
                expected = weighted_ranking(
                    row, config["k_text"], config["text_weight"], config["rrf_k"], k, order
                )
                if ranks["weighted_rrf"] != expected:
                    mismatch_queries.append(qid)
                scored_queries.append({"qid": qid, "ranked": ranks})

    summary = {
        "extension": extension, "config": config, "queries": len(candidates),
        "warmup_queries": warmup, "mismatch_queries": mismatch_queries,
        "methods": {
            mode: {
                f"ndcg@{k}": mean(v[0] for v in values),
                f"recall@{k}": mean(v[1] for v in values),
                "p50_ms": float(np.percentile([v[2] for v in values], 50)),
                "p95_ms": float(np.percentile([v[2] for v in values], 95)),
            } for mode, values in results.items()
        },
    }
    args.output.mkdir()
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "queries.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scored_queries))
    print(json.dumps(summary, indent=2))
    if mismatch_queries:
        raise SystemExit("Live weighted rankings differ from the frozen offline reference")


if __name__ == "__main__":
    main()
