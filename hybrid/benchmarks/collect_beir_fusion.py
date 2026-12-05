"""Capture the two actual VexDB candidate lists, scores and labels for BEIR replay."""

import argparse
import json
from pathlib import Path

import numpy as np
import psycopg

from beir_benchmark import BENCHMARKS, SEED, load_dataset, tokenize
from evaluate import HERE, ROOT, connection_args, digest, vector_literal

QUERY = """
SELECT doc_id, bm25_score, vector_distance, text_rank, vector_rank
FROM vexdb_hybrid.hybrid_search(%s, %s::floatvector, 100, 50, 50, 'rrf')
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=BENCHMARKS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.host, args.port, args.user, args.env_file = "127.0.0.1", 15433, "postgres", ROOT / ".vexdb-pg18.env"
    settings = connection_args(args)
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        source = HERE / "results/local-1.8/beir-local" / name
        baseline = json.loads((source / "summary.json").read_text())
        docs, queries, labels, meta = load_dataset(name, 20000, 300)
        for key in ("archive_sha256", "queries", "documents"):
            if baseline[key] != meta[key]:
                raise ValueError(f"Benchmark input changed: {key}")
        key = digest([meta["archive_sha256"], 20000, 300, SEED, baseline["model"]])
        vectors = np.load(HERE / ".cache" / f"beir-queries-{key}.npy", mmap_mode="r")
        target = args.output / f"{name}.jsonl"
        partial = target.with_suffix(".part")
        expected = {row["qid"]: row["methods"]["weighted_rrf"]["ranked"] for row in
                    map(json.loads, (source / "queries.jsonl").read_text().splitlines())}
        with psycopg.connect(**settings, dbname=baseline["database"]) as conn, partial.open("w") as f:
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            conn.execute("SET LOCAL vexdb.ef_search=100")
            conn.execute("SET LOCAL statement_timeout=60000")
            version = conn.execute("SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'").fetchone()[0]
            if version != "1.8":
                raise ValueError(f"Expected 1.8, found {version}")
            for i, ((qid, query), vector) in enumerate(zip(queries, vectors, strict=True), 1):
                hits = conn.execute(QUERY, (tokenize(query), vector_literal(vector)), prepare=False).fetchall()
                text = sorted((hit for hit in hits if hit[3] is not None), key=lambda h: h[3])
                dense = sorted((hit for hit in hits if hit[4] is not None), key=lambda h: h[4])
                f.write(json.dumps({
                    "qid": qid, "qrels": labels[qid], "expected_rrf": expected[qid],
                    "text": [[docs[h[0]-1]["docid"], h[1]] for h in text],
                    "vector": [[docs[h[0]-1]["docid"], 1.0-h[2]] for h in dense],
                }) + "\n")
                if i % 50 == 0 or i == len(queries):
                    print(f"{name}: {i}/{len(queries)}", flush=True)
        partial.replace(target)


if __name__ == "__main__":
    main()
