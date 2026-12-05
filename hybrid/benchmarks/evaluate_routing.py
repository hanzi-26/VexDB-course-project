"""Evaluate identifier routing with MIRACL queries and a controlled keyword suite."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

import numpy as np
import psycopg

from embeddings import Encoder, QUERY_PREFIX, load_or_encode, sha256
from evaluate import HERE, ROOT, connection_args, digest, load_inputs, quality, tokens, vector_literal

ROUTED = """
SELECT doc_id, route FROM vexdb_hybrid.routed_search(%s, %s, %s::floatvector, %s)
"""
VECTOR = """
SELECT doc_id, 'vector'::text FROM vexdb_hybrid.docs
ORDER BY embedding <=> %s::floatvector LIMIT %s
"""
WEIGHTED = """
SELECT doc_id, 'always_weighted'::text
FROM vexdb_hybrid.hybrid_search_weighted(%s, %s::floatvector, %s, %s, %s, %s, %s)
"""
MODES = ("vector", "always_weighted", "routed")


def summarize(rows):
    return {
        "queries": len(rows),
        "routes": dict(Counter(row["route"] for row in rows)),
        "methods": {
            mode: {
                "ndcg@10": mean(row["methods"][mode]["ndcg"] for row in rows),
                "recall@10": mean(row["methods"][mode]["recall"] for row in rows),
                "mrr@10": mean(row["methods"][mode]["rr"] for row in rows),
                "p95_ms": float(np.percentile([row["methods"][mode]["ms"] for row in rows], 95)),
            }
            for mode in MODES
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=15433)
    parser.add_argument("--subset", choices=("10k", "100k"), default="10k")
    parser.add_argument("--database", help="use a dedicated copy of the imported corpus")
    parser.add_argument("--include-bounded", action="store_true", help="compare 1.9 two-stage methods")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    global MODES
    if args.include_bounded:
        MODES = MODES + ("window_rrf", "bounded_rrf")
    if args.output.exists():
        parser.error("choose a new --output directory")
    args.host, args.user, args.env_file = "127.0.0.1", "postgres", ROOT / ".vexdb-pg18.env"

    baseline = json.loads((HERE / f"results/miracl-{args.subset}-dev/summary.json").read_text())
    config = json.loads((HERE / "results/rrf-tuning/dev-summary.json").read_text())["config"]
    docs, topics, qrels, hashes = load_inputs(ROOT / "benchmarks/miracl-zh", args.subset, "dev")
    fixture = HERE / "fixtures/identifier_cases.json"
    cases = json.loads(fixture.read_text())
    model = baseline["model"]
    cache = HERE / ".cache"
    query_hash = hashes["topics.miracl-v1.0-zh-dev.tsv"]
    miracl_vectors = np.load(cache / f"queries-{digest([query_hash, model])}.npy", mmap_mode="r")
    fixture_topics = [
        (f'{case["id"]}-{number}', question, case)
        for case in cases for number, question in enumerate(case["queries"], 1)
    ]
    encoder = Encoder(cache / "model", model["intra_op_threads"])
    fixture_key = digest([sha256(fixture), model])
    fixture_doc_vectors = load_or_encode(
        cache / f"routing-docs-{fixture_key}.npy", [case["body"] for case in cases],
        encoder, model["batch_size"], "Keyword documents",
    )
    fixture_query_vectors = load_or_encode(
        cache / f"routing-queries-{fixture_key}.npy",
        [QUERY_PREFIX + question for _, question, _ in fixture_topics],
        encoder, model["batch_size"], "Keyword queries",
    )
    doc_ids = [doc["docid"] for doc in docs] + [f'fixture:{case["id"]}' for case in cases]
    workload = [
        (qid, text, vector_literal(vector), "miracl_dev", qrels[qid])
        for (qid, text), vector in zip(topics, miracl_vectors, strict=True)
    ] + [
        (qid, text, vector_literal(vector), case["type"], {f'fixture:{case["id"]}': 1})
        for (qid, text, case), vector in zip(fixture_topics, fixture_query_vectors, strict=True)
    ]
    # Seeded shuffle interleaves the two populations and fixes the workload order.
    indices = np.random.default_rng(20261121).permutation(len(workload))
    workload = [workload[i] for i in indices]
    prepared = [(qid, query, tokens(query), vector, group, judged)
                for qid, query, vector, group, judged in workload]
    measurements = []
    database = args.database or baseline["database"]
    with psycopg.connect(**connection_args(args), dbname=database, autocommit=True) as conn:
        with conn.transaction(force_rollback=True):
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            conn.execute("SET LOCAL statement_timeout=15000")
            conn.execute("SELECT set_config('vexdb.ef_search', %s, true)", (str(baseline["ef_search"]),))
            extension = conn.execute("SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'").fetchone()[0]
            if extension not in ("1.5", "1.6", "1.7", "1.8", "1.9", "1.10", "1.11"):
                raise RuntimeError(f"Routing benchmark expects extension 1.5 through 1.11, found {extension}")
            if args.include_bounded and extension not in ("1.9", "1.10", "1.11"):
                raise RuntimeError("Bounded comparison requires extension 1.9 through 1.11")
            count, first_id, last_id = conn.execute(
                "SELECT count(*), min(doc_id), max(doc_id) FROM vexdb_hybrid.docs"
            ).fetchone()
            if (count, first_id, last_id) != (len(docs), 1, len(docs)):
                raise RuntimeError("Benchmark database does not have the expected document ID range")
            with conn.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO vexdb_hybrid.docs(doc_id, content, tokens, embedding) VALUES (%s,%s,%s,%s)",
                    [(i, case["body"], tokens(case["body"]), vector_literal(vector))
                     for i, (case, vector) in enumerate(zip(cases, fixture_doc_vectors, strict=True), len(docs) + 1)],
                )
            plan = conn.execute(
                "EXPLAIN (COSTS OFF) SELECT * FROM vexdb_hybrid.identifier_bm25("
                "vexdb_hybrid.identifier_terms(%s), %s, 20, NULL)",
                (fixture_topics[0][1], tokens(fixture_topics[0][1])),
            ).fetchall()
            k = 10
            warmups = prepared[:20]
            for i, (qid, query, terms, vector, group, judged) in enumerate(warmups + prepared):
                timed = i >= len(warmups)
                calls = {
                    "vector": (VECTOR, (vector, k)),
                    "always_weighted": (WEIGHTED, (
                        terms, vector, config["text_weight"], k, config["k_text"],
                        baseline["k_vec"], config["rrf_k"],
                    )),
                    "routed": (ROUTED, (query, terms, vector, k)),
                }
                if args.include_bounded:
                    for mode, budget in (("window_rrf", 0), ("bounded_rrf", 512)):
                        calls[mode] = (
                            "SELECT doc_id, %s::text FROM vexdb_hybrid.bounded_search("
                            "%s, %s::floatvector, %s, 100, %s, 0.2, 'rrf')",
                            (mode, terms, vector, k, budget),
                        )
                row = {"query_id": qid, "query": query, "group": group, "methods": {}}
                offset = i % len(MODES)
                for mode in MODES[offset:] + MODES[:offset]:
                    stmt, params = calls[mode]
                    start = perf_counter_ns()
                    fetched = conn.execute(stmt, params, prepare=False).fetchall()
                    elapsed = (perf_counter_ns() - start) / 1e6
                    if timed:
                        ranked = [doc_ids[hit[0] - 1] for hit in fetched]
                        ndcg, recall = quality(ranked, judged, k)
                        rr = next((1 / rank for rank, docid in enumerate(ranked, 1)
                                   if judged.get(docid, 0) > 0), 0)
                        row["methods"][mode] = dict(ndcg=ndcg, recall=recall, rr=rr, ms=elapsed, ranked=ranked)
                        if mode == "routed":
                            row["route"] = fetched[0][1] if fetched else "empty"
                if timed:
                    measurements.append(row)
                if timed and len(measurements) % 100 == 0:
                    print(f"Evaluated {len(measurements)}/{len(prepared)}", flush=True)

    miracl = [row for row in measurements if row["group"] == "miracl_dev"]
    keywords = [row for row in measurements if row["group"] != "miracl_dev"]
    if not all(row["route"] == "identifier_hybrid" for row in keywords):
        raise RuntimeError("An expected keyword query did not use the hybrid route")
    ordinary_mismatches = [
        row["query_id"] for row in miracl if row["route"].startswith("vector")
        and row["methods"]["routed"]["ranked"] != row["methods"]["vector"]["ranked"]
    ]
    groups = {
        "mixed": summarize(measurements), "miracl_dev": summarize(miracl),
        "keywords": summarize(keywords),
        "vector_route_only": summarize([row for row in miracl if row["route"].startswith("vector")]),
        **{group: summarize([row for row in keywords if row["group"] == group])
           for group in ("error", "model", "version")},
    }
    summary = {
        "extension": extension, "database": database, "miracl_docs": len(docs), "fixture_docs": len(cases),
        "metric_gain": "linear",
        "fixture_sha256": sha256(fixture), "ef_search": baseline["ef_search"],
        "always_weighted_config": config, "groups": groups,
        "ordinary_ranking_mismatches": ordinary_mismatches,
    }
    args.output.mkdir(parents=True)
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (args.output / "queries.jsonl").write_text("".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in measurements
    ))
    (args.output / "keyword-plan.txt").write_text("\n".join(row[0] for row in plan) + "\n")
    print(json.dumps({key: groups[key] for key in ("mixed", "miracl_dev", "keywords")}, indent=2))


if __name__ == "__main__":
    main()
