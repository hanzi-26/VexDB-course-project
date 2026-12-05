import argparse
from collections import defaultdict
import gzip
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from statistics import mean
from time import perf_counter_ns
import unicodedata

import jieba
import numpy as np
import psycopg
from psycopg import sql

from embeddings import (
    DIMENSIONS, MAX_LENGTH, MODEL, QUERY_PREFIX, REVISION, WEIGHTS_SHA256,
    Encoder, download_model, load_or_encode, sha256,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODES = ("bm25", "vector", "linear", "rrf")
BM25 = "SELECT doc_id, bm25_score FROM vexdb_hybrid.bm25_search(%s, %s)"
VECTOR = """
SELECT doc_id, embedding <=> %s::floatvector AS distance
FROM vexdb_hybrid.docs ORDER BY distance LIMIT %s
"""
HYBRID = """
SELECT * FROM vexdb_hybrid.hybrid_search(%s, %s::floatvector, %s, %s, %s, %s)
"""


def tokens(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return [
        token for token in jieba.cut(normalized, HMM=False)
        if any(char.isalnum() for char in token)
    ]


def load_inputs(data, subset, split):
    corpus = data / f"subset-{subset}.jsonl.gz"
    topics = data / "topics" / f"topics.miracl-v1.0-zh-{split}.tsv"
    judgments = data / "qrels" / f"qrels.miracl-v1.0-zh-{split}.tsv"
    with gzip.open(corpus, "rt", encoding="utf-8") as file:
        docs = [json.loads(line) for line in file]
    queries = [line.split("\t", 1) for line in topics.read_text().splitlines()]
    qrels = defaultdict(dict)
    for line in judgments.read_text().splitlines():
        qid, _, docid, relevance = line.split()
        qrels[qid][docid] = int(relevance)
    docs_by_id = {doc["docid"] for doc in docs}
    positives = {
        docid for qid, _ in queries for docid, rel in qrels[qid].items() if rel > 0
    }
    if len(docs_by_id) != len(docs) or not positives <= docs_by_id:
        raise ValueError("Duplicate document IDs or missing judged positives in the corpus")
    return docs, queries, qrels, {p.name: sha256(p) for p in (corpus, topics, judgments)}


def text_for_doc(doc):
    return f'{doc["title"]}\n{doc["text"]}'


def vector_literal(vector):
    return json.dumps(vector.tolist(), separators=(",", ":"))


def digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def connection_args(args):
    password = os.environ.get("PGPASSWORD")
    if not password and args.env_file.exists():
        for line in args.env_file.read_text().splitlines():
            if line.startswith("POSTGRES_PASSWORD="):
                password = line.split("=", 1)[1].strip().strip("'\"")
                break
    settings = dict(host=args.host, port=args.port, user=args.user, connect_timeout=10)
    if password:
        settings["password"] = password
    return settings


def setup_database(settings, database):
    with psycopg.connect(**settings, dbname="postgres", autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(hashtext(%s))", (database,))
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (database,)).fetchone():
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))


def import_documents(conn, docs, vectors, fingerprint, tokenize=tokens):
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('miracl-benchmark-import'))")
        conn.execute("CREATE EXTENSION IF NOT EXISTS vexdb_lite")
        extension_version = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'"
        ).fetchone()[0]
        if extension_version not in ("1.3", "1.4", "1.5", "1.6", "1.7", "1.8", "1.9", "1.10", "1.11"):
            raise RuntimeError(f"Expected the local hybrid extension, found {extension_version}")
        if conn.execute("SELECT to_regclass('public.miracl_import')").fetchone()[0]:
            cached = conn.execute("SELECT fingerprint, documents FROM public.miracl_import").fetchone()
            rows = conn.execute("SELECT count(*) FROM vexdb_hybrid.docs").fetchone()[0]
            if cached != (fingerprint, len(docs)) or rows != len(docs):
                raise RuntimeError("Corpus differs from cached import; choose a new --database")
            print(f"Reused {rows} imported documents", flush=True)
            return

        conn.execute("SELECT vexdb_hybrid.init_corpus(%s)", (vectors.shape[1],))
        conn.execute("DROP INDEX vexdb_hybrid.docs_embedding_idx")
        with conn.cursor() as cur, cur.copy(
            "COPY vexdb_hybrid.docs (doc_id, content, tokens, embedding) FROM STDIN"
        ) as copy:
            for doc_id, (doc, vector) in enumerate(zip(docs, vectors, strict=True), 1):
                content = text_for_doc(doc)
                copy.write_row((doc_id, content, tokenize(content), vector_literal(vector)))

        conn.execute("""
            CREATE INDEX docs_embedding_idx ON vexdb_hybrid.docs
            USING vexdb_graph (embedding floatvector_cosine_ops)
            WITH (m=16, ef_construction=128)
        """)
        conn.execute("ANALYZE vexdb_hybrid.docs")
        conn.execute("ANALYZE vexdb_hybrid.postings")
        conn.execute("CREATE TABLE public.miracl_import (fingerprint text, documents integer)")
        conn.execute("INSERT INTO public.miracl_import VALUES (%s, %s)", (fingerprint, len(docs)))
    print(f"Imported {len(docs)} documents and built the vector graph", flush=True)


def quality(ranked, judged, k):
    def dcg(relevances):
        return sum(max(rel, 0) / math.log2(rank + 2) for rank, rel in enumerate(relevances))

    ideal = dcg(sorted(judged.values(), reverse=True)[:k])
    if not ideal:
        raise ValueError("Query has no positively judged documents")
    hits = [judged.get(docid, 0) for docid in ranked[:k]]
    return dcg(hits) / ideal, sum(rel > 0 for rel in hits) / sum(rel > 0 for rel in judged.values())


def fetch_modes(conn, terms, vector, args, timed, offset):
    calls = {
        "bm25": (BM25, (terms, args.top_k)),
        "vector": (VECTOR, (vector, args.top_k)),
        "linear": (HYBRID, (terms, vector, args.top_k, args.k_text, args.k_vec, "linear")),
        "rrf": (HYBRID, (terms, vector, args.top_k, args.k_text, args.k_vec, "rrf")),
    }
    per_mode = {}
    for mode in MODES[offset:] + MODES[:offset]:
        statement, params = calls[mode]
        start = perf_counter_ns()
        rows = conn.execute(statement, params, prepare=False).fetchall()
        elapsed = (perf_counter_ns() - start) / 1e6
        per_mode[mode] = (rows, elapsed if timed else None)
    return per_mode


def candidate_map(rows):
    return (
        {row[3]: row[0] for row in rows if row[3] is not None},
        {row[4]: row[0] for row in rows if row[4] is not None},
    )


def benchmark(conn, docs, queries, qrels, query_vectors, args, output):
    items = [(qid, text, tokens(text), vector_literal(vec))
             for (qid, text), vec in zip(queries, query_vectors, strict=True) if qrels[qid]]
    latencies = defaultdict(list)
    scores = defaultdict(list)
    mismatches = 0
    with conn.transaction(), (output / "queries.jsonl").open("w", encoding="utf-8") as report:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        conn.execute("SELECT set_config('vexdb.ef_search', %s, true)", (str(args.ef_search),))
        vector_plan = conn.execute(
            "EXPLAIN (COSTS OFF) " + VECTOR, (items[0][3], args.top_k)
        ).fetchall()
        (output / "vector-plan.txt").write_text("\n".join(row[0] for row in vector_plan) + "\n")
        for i, (_, _, terms, vector) in enumerate(items[:args.warmup]):
            fetch_modes(conn, terms, vector, args, False, i % 4)

        for i, (qid, text, terms, vector) in enumerate(items):
            calls = fetch_modes(conn, terms, vector, args, True, i % 4)
            result = {"query_id": qid, "query": text, "methods": {}}
            for mode, (rows, elapsed) in calls.items():
                ranked = [docs[row[0] - 1]["docid"] for row in rows]
                ndcg, recall = quality(ranked, qrels[qid], args.top_k)
                scores[mode].append((ndcg, recall))
                latencies[mode].append(elapsed)
                entry = dict(ndcg=ndcg, recall=recall, latency_ms=elapsed, ranked=ranked)
                if mode in ("linear", "rrf"):
                    names = ("bm25_score", "vector_distance", "text_rank", "vector_rank",
                             "text_contribution", "vector_contribution", "hybrid_score")
                    entry["details"] = [dict(zip(names, row[1:], strict=True)) for row in rows]
                result["methods"][mode] = entry
            if i % 50 == 0 or i + 1 == len(items):
                print(f"Evaluated {i + 1}/{len(items)} queries", flush=True)
            report.write(json.dumps(result, ensure_ascii=False) + "\n")

        # Audit after latency collection and outside its timer. Both plans use
        # the same snapshot and candidate sizes, with no final result truncation.
        for _, _, terms, vector in items:
            full_size = args.k_text + args.k_vec
            inventories = [
                candidate_map(conn.execute(
                    HYBRID, (terms, vector, full_size, args.k_text, args.k_vec, mode),
                    prepare=False,
                ).fetchall()) for mode in ("linear", "rrf")
            ]
            mismatches += inventories[0] != inventories[1]

    metrics = {
        mode: {
            f"ndcg@{args.top_k}": mean(row[0] for row in scores[mode]),
            f"recall@{args.top_k}": mean(row[1] for row in scores[mode]),
            "p50_ms": float(np.percentile(latencies[mode], 50)),
            "p95_ms": float(np.percentile(latencies[mode], 95)),
        } for mode in MODES
    }
    return metrics, len(items), mismatches


def main():
    parser = argparse.ArgumentParser(description="Run four retrieval baselines on local MIRACL Chinese")
    parser.add_argument("--subset", choices=("10k", "100k"), default="10k")
    parser.add_argument("--split", choices=("train", "dev"), default="dev")
    parser.add_argument("--data", type=Path, default=ROOT / "benchmarks" / "miracl-zh")
    parser.add_argument("--cache", type=Path, default=HERE / ".cache")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-source", default="https://huggingface.co")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".vexdb-pg18.env")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=15433)
    parser.add_argument("--user", default="postgres")
    parser.add_argument("--database", help="dedicated benchmark database; defaults to vexdb_miracl_<subset>")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--k-text", type=int, default=50)
    parser.add_argument("--k-vec", type=int, default=50)
    parser.add_argument("--ef-search", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.top_k, args.k_text, args.k_vec, args.ef_search, args.batch_size, args.threads) < 1 or args.warmup < 0:
        parser.error("candidate widths, ef_search, batch size and threads must be positive; warmup may be zero")
    if args.output.exists():
        parser.error("choose a new --output directory")
    database = args.database or f"vexdb_miracl_{args.subset}"
    settings = connection_args(args)
    docs, queries, qrels, hashes = load_inputs(args.data, args.subset, args.split)

    model_dir = args.cache / "model"
    download_model(model_dir, args.model_source)
    config = {
        "repo": MODEL, "revision": REVISION, "weights_sha256": WEIGHTS_SHA256,
        "tokenizer_sha256": sha256(model_dir / "tokenizer.json"), "max_tokens": MAX_LENGTH,
        "query_prefix": QUERY_PREFIX, "dimensions": DIMENSIONS,
        "pooling": "normalized CLS", "runtime": "ONNX Runtime CPU int8",
        "batch_size": args.batch_size, "intra_op_threads": args.threads,
        "onnxruntime_version": version("onnxruntime"), "tokenizers_version": version("tokenizers"),
    }
    encoder = Encoder(model_dir, args.threads)
    corpus_hash = hashes[f"subset-{args.subset}.jsonl.gz"]
    doc_key = digest([corpus_hash, config, "title\ntext"])
    query_key = digest([hashes[f"topics.miracl-v1.0-zh-{args.split}.tsv"], config])
    doc_vecs = load_or_encode(args.cache / f"docs-{doc_key}.npy",
                              [text_for_doc(doc) for doc in docs], encoder, args.batch_size, "Documents")
    query_vecs = load_or_encode(args.cache / f"queries-{query_key}.npy",
                                [QUERY_PREFIX + text for _, text in queries], encoder, args.batch_size, "Queries")
    setup_database(settings, database)
    with psycopg.connect(**settings, dbname=database, autocommit=True) as conn:
        fingerprint = digest([doc_key, jieba.__version__, "nfkc-casefold-no-hmm-v1"])
        import_documents(conn, docs, doc_vecs, fingerprint)
        args.output.mkdir(parents=True)
        metrics, count, mismatches = benchmark(conn, docs, queries, qrels, query_vecs, args, args.output)
        postgres = conn.execute("SHOW server_version").fetchone()[0]
        extension = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vexdb_lite'").fetchone()[0]

    summary = {
        "subset": args.subset, "split": args.split, "documents": len(docs), "queries": count,
        "dataset_sha256": hashes, "model": config,
        "postgres": postgres, "extension": extension, "database": database,
        "top_k": args.top_k, "k_text": args.k_text, "k_vec": args.k_vec, "ef_search": args.ef_search,
        "warmup_queries": min(args.warmup, count), "candidate_audit_mismatches": mismatches,
        "metric_gain": "linear",
        "metrics": metrics,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    if mismatches:
        raise SystemExit(f"{mismatches} queries had different candidate lists; inspect before comparing fusion")


if __name__ == "__main__":
    main()
