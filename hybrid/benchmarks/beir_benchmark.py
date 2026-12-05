"""Evaluate the six local BEIR archives on PostgreSQL using a fixed English model."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from importlib.metadata import version
import json
from pathlib import Path
import random
import re
from statistics import mean
from time import perf_counter_ns
import unicodedata
from zipfile import ZipFile

import numpy as np
import psycopg
from nltk.stem import SnowballStemmer

from embeddings import sha256
from evaluate import (HERE, ROOT, connection_args, digest, import_documents, quality,
                      setup_database, text_for_doc, vector_literal)

BENCHMARKS = ("nfcorpus", "arguana", "fiqa", "scidocs", "trec-covid", "quora")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_PATH = Path.home() / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots" / REVISION
MAX_LENGTH = 128
BATCH_SIZE = 96
SEED = 20261121
STEM = lru_cache(maxsize=100000)(SnowballStemmer("english").stem)

SQL = {
    "bm25": "SELECT doc_id, 'bm25'::text FROM vexdb_hybrid.bm25_search(%s, %s)",
    "vector": "SELECT doc_id, 'vector'::text FROM vexdb_hybrid.docs ORDER BY embedding <=> %s::floatvector LIMIT %s",
    "weighted_rrf": "SELECT doc_id, 'weighted_rrf'::text FROM vexdb_hybrid.hybrid_search_weighted(%s, %s::floatvector, 0.2, %s, 50, 50, 10)",
    "routed": "SELECT doc_id, route FROM vexdb_hybrid.routed_search(%s, %s, %s::floatvector, %s)",
}


def tokenize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return [STEM(word) for word in re.findall(r"[a-z0-9]+", text)]


def load_dataset(name, doc_limit, query_limit):
    rng = random.Random(SEED)
    qrels = defaultdict(dict)
    archive = ROOT / "benchmarks/beir" / f"{name}.zip"
    with ZipFile(archive) as zip_file:
        with zip_file.open(f"{name}/qrels/test.tsv") as lines:
            next(lines)
            for line in lines:
                qid, docid, score = line.decode().split()
                if qid != docid:
                    qrels[qid][docid] = int(score)
        selected = sorted(qid for qid, labels in qrels.items() if any(score > 0 for score in labels.values()))
        original_queries = len(selected)
        if query_limit and len(selected) > query_limit:
            selected = rng.sample(selected, query_limit)
        selected = set(selected)
        positives = {docid for qid in selected for docid, score in qrels[qid].items() if score > 0}
        with zip_file.open(f"{name}/queries.jsonl") as lines:
            queries = [(obj["_id"], obj["text"]) for obj in map(json.loads, lines) if obj["_id"] in selected]
        kept, reservoir = [], []
        max_negatives = max(doc_limit - len(positives), 0) if doc_limit else None
        corpus_rows = negatives_seen = 0
        with zip_file.open(f"{name}/corpus.jsonl") as lines:
            for row in lines:
                obj = json.loads(row)
                corpus_rows += 1
                doc = {"docid": obj["_id"], "title": obj["title"], "text": obj["text"]}
                if obj["_id"] in positives or max_negatives is None:
                    kept.append(doc)
                else:
                    negatives_seen += 1
                    if len(reservoir) < max_negatives:
                        reservoir.append(doc)
                    elif max_negatives:
                        slot = rng.randrange(negatives_seen)
                        if slot < max_negatives:
                            reservoir[slot] = doc
    docs = sorted(kept + reservoir, key=lambda doc: doc["docid"])
    if len(queries) != len(selected):
        raise ValueError(f"Missing query text for {name}")
    missing = positives - {doc["docid"] for doc in docs}
    if missing:
        for qid in selected:
            for docid in missing & qrels[qid].keys():
                del qrels[qid][docid]
        queries = [
            (qid, text) for qid, text in queries
            if any(score > 0 for score in qrels[qid].values())
        ]
    metadata = {"archive_sha256": sha256(archive), "seed": SEED, "original_docs": corpus_rows,
                "original_test_queries": original_queries, "documents": len(docs),
                "queries": len(queries), "positive_docs_retained": len(positives - missing),
                "missing_positive_ids": sorted(missing),
                "queries_without_available_positives": len(selected) - len(queries)}
    return docs, queries, qrels, metadata


class EnglishEncoder:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = AutoModel.from_pretrained(MODEL_PATH, local_files_only=True).eval().to(self.device)
        if self.device == "mps":
            self.model.half()
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)

    def encode(self, texts, path, label):
        if path.exists():
            values = np.load(path, mmap_mode="r")
            if values.shape != (len(texts), 384):
                raise ValueError(f"Cached vectors have the wrong shape for {label}")
            return values
        partial = path.with_suffix(".part")
        vectors = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(texts), 384))
        with self.torch.inference_mode():
            for offset in range(0, len(texts), BATCH_SIZE):
                batch = self.tokenizer(texts[offset:offset+BATCH_SIZE], padding=True, truncation=True,
                                       max_length=MAX_LENGTH, return_tensors="pt").to(self.device)
                encoded = self.model(**batch).last_hidden_state.float()
                mask = batch["attention_mask"].unsqueeze(-1)
                values = (encoded * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                vectors[offset:offset+len(values)] = self.torch.nn.functional.normalize(values, dim=1).cpu().numpy()
                if offset % (BATCH_SIZE * 30) == 0 or offset + len(values) == len(texts):
                    print(f"{label}: vectors {offset+len(values)}/{len(texts)}", flush=True)
        vectors.flush()
        del vectors
        partial.replace(path)
        return np.load(path, mmap_mode="r")


def measure(conn, docs, queries, qrels, vectors, timeout_ms=15000):
    prepared = [(qid, query, tokenize(query), vector_literal(v))
                for (qid, query), v in zip(queries, vectors, strict=True)]
    modes = tuple(SQL)
    scores = defaultdict(list)
    route_counts = Counter()
    output = []
    with conn.transaction():
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        conn.execute("SET LOCAL vexdb.ef_search=100")
        conn.execute("SELECT set_config('statement_timeout', %s, true)", (str(timeout_ms),))
        warmup = min(20, len(prepared))
        for i, (qid, query, terms, vector) in enumerate(prepared[:warmup] + prepared):
            calls = {
                "bm25": (terms, 11), "vector": (vector, 11),
                "weighted_rrf": (terms, vector, 11), "routed": (query, terms, vector, 11),
            }
            offset = i % len(modes)
            row = {"qid": qid, "query": query, "methods": {}}
            for mode in modes[offset:] + modes[:offset]:
                started = perf_counter_ns()
                try:
                    found = conn.execute(SQL[mode], calls[mode], prepare=False).fetchall()
                except psycopg.errors.QueryCanceled as exc:
                    raise RuntimeError(f"Query {qid} timed out in {mode}: {query!r}") from exc
                elapsed = (perf_counter_ns() - started) / 1e6
                if i >= warmup:
                    ids = [docs[docid-1]["docid"] for docid, _ in found if docs[docid-1]["docid"] != qid][:10]
                    ndcg, recall = quality(ids, qrels[qid], 10)
                    scores[mode].append((ndcg, recall, elapsed))
                    row["methods"][mode] = {"ranked": ids, "ndcg@10": ndcg, "recall@10": recall,
                                            "latency_ms": elapsed}
                    if mode == "routed":
                        row["route"] = found[0][1] if found else "empty"
                        route_counts[row["route"]] += 1
            if i >= warmup:
                output.append(row)
    return {
        "routes": dict(route_counts), "warmup_queries": warmup,
        "metrics": {mode: {
            "ndcg@10": mean(r[0] for r in values),
            "recall@10": mean(r[1] for r in values),
            "p95_ms": float(np.percentile([r[2] for r in values], 95)),
        } for mode, values in scores.items()},
    }, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=BENCHMARKS, default=BENCHMARKS)
    parser.add_argument("--docs", type=int, default=20000, help="corpus cap except judged positives; 0 uses the full corpus")
    parser.add_argument("--queries", type=int, default=300, help="test query cap; 0 uses all")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--database", help="override the database for a single dataset")
    parser.add_argument("--timeout-ms", type=int, default=15000, help="maximum time per SQL statement")
    args = parser.parse_args()
    args.host, args.port, args.user, args.env_file = "127.0.0.1", 15433, "postgres", ROOT / ".vexdb-pg18.env"
    if args.database and len(args.datasets) != 1:
        parser.error("--database requires one dataset")
    if min(args.docs, args.queries) < 0:
        parser.error("sample limits must be nonnegative")
    if args.timeout_ms <= 0:
        parser.error("--timeout-ms must be positive")
    settings = connection_args(args)
    encoder = EnglishEncoder()
    cache = HERE / ".cache"
    model = {"name": MODEL, "revision": REVISION, "max_length": MAX_LENGTH, "batch_size": BATCH_SIZE,
             "device": encoder.device, "torch": version("torch"), "transformers": version("transformers"),
             "pooling": "attention-masked mean; L2 normalization", "precision": "fp16" if encoder.device == "mps" else "fp32"}
    for dataset in args.datasets:
        directory = args.output / dataset
        if directory.exists() and not args.prepare_only:
            raise FileExistsError(directory)
        docs, queries, qrels, meta = load_dataset(dataset, args.docs, args.queries)
        run_key = digest([meta["archive_sha256"], args.docs, args.queries, SEED, model])
        doc_vecs = encoder.encode([text_for_doc(doc) for doc in docs], cache / f"beir-docs-{run_key}.npy", dataset)
        query_vecs = encoder.encode([query for _, query in queries], cache / f"beir-queries-{run_key}.npy", f"{dataset} queries")
        database = args.database or f"vexdb_beir_{dataset.replace('-', '_')}_{run_key[:8]}"
        setup_database(settings, database)
        with psycopg.connect(**settings, dbname=database, autocommit=True) as conn:
            import_documents(conn, docs, doc_vecs, digest([run_key, "snowball", version("nltk")]), tokenize)
            if args.prepare_only:
                continue
            extension = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'"
            ).fetchone()[0]
            metrics, rows = measure(conn, docs, queries, qrels, query_vecs, args.timeout_ms)
        summary = {"dataset": dataset, "database": database, **meta, **metrics, "model": model,
                   "ef_search": 100, "extension": extension, "statement_timeout_ms": args.timeout_ms,
                   "metric_gain": "linear",
                   "lexical": "English Snowball + normalized alphanumeric tokens"}
        directory.mkdir(parents=True)
        (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (directory / "queries.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        print(f"{dataset}: {metrics}", flush=True)


if __name__ == "__main__":
    main()
