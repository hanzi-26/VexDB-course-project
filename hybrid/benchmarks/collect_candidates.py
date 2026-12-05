"""Capture candidate lists from the installed extension for offline tuning."""

import argparse
import json
from pathlib import Path

import psycopg

from embeddings import QUERY_PREFIX, Encoder, load_or_encode
from evaluate import HERE, ROOT, HYBRID, VECTOR, connection_args, digest, load_inputs, tokens, vector_literal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("train", "dev"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline", type=Path, default=HERE / "results/miracl-10k-dev/summary.json")
    parser.add_argument("--port", type=int, default=15433)
    args = parser.parse_args()
    args.host, args.user, args.env_file = "127.0.0.1", "postgres", ROOT / ".vexdb-pg18.env"
    baseline = json.loads(args.baseline.read_text())
    dataset = ROOT / "benchmarks/miracl-zh"
    docs, queries, qrels, hashes = load_inputs(dataset, baseline["subset"], args.split)
    corpus_name = f'subset-{baseline["subset"]}.jsonl.gz'
    if hashes[corpus_name] != baseline["dataset_sha256"][corpus_name]:
        raise ValueError("Corpus differs from the baseline import")

    config = baseline["model"]
    topics_hash = hashes[f"topics.miracl-v1.0-zh-{args.split}.tsv"]
    cache = HERE / ".cache"
    encoder = Encoder(cache / "model", config["intra_op_threads"])
    vectors = load_or_encode(
        cache / f"queries-{digest([topics_hash, config])}.npy",
        [QUERY_PREFIX + text for _, text in queries],
        encoder, config["batch_size"], "Queries",
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".part")
    if args.output.exists():
        raise FileExistsError(args.output)
    with psycopg.connect(**connection_args(args), dbname=baseline["database"]) as conn, partial.open("w") as report:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        conn.execute("SELECT set_config('vexdb.ef_search', %s, true)", (str(baseline["ef_search"]),))
        n_text, n_vec = baseline["k_text"], baseline["k_vec"]
        report.write(json.dumps({
            "split": args.split, "subset": baseline["subset"], "dataset_sha256": hashes,
            "k_text": n_text, "k_vec": n_vec, "top_k": baseline["top_k"],
            "ef_search": baseline["ef_search"],
        }) + "\n")
        for i, ((qid, query), vector) in enumerate(zip(queries, vectors, strict=True), 1):
            if not any(rel > 0 for rel in qrels[qid].values()):
                continue
            literal = vector_literal(vector)
            rows = conn.execute(
                HYBRID, (tokens(query), literal, n_text + n_vec, n_text, n_vec, "rrf"),
                prepare=False,
            ).fetchall()
            vector10 = conn.execute(VECTOR, (literal, baseline["top_k"]), prepare=False).fetchall()

            def ranks(column):
                return [docs[row[0] - 1]["docid"] for row in sorted(
                    (row for row in rows if row[column] is not None), key=lambda row: row[column]
                )]

            report.write(json.dumps({
                "qid": qid, "text": ranks(3), "vector": ranks(4),
                "vector_top_k": [docs[row[0] - 1]["docid"] for row in vector10],
            }) + "\n")
            if i % 100 == 0 or i == len(queries):
                print(f"{args.split}: {i}/{len(queries)}", flush=True)
    partial.rename(args.output)


if __name__ == "__main__":
    main()
