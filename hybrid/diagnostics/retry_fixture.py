"""Create fresh benchmark databases from the existing BEIR and BGE caches."""

import json
import os
from pathlib import Path
import sys
from time import perf_counter
import psycopg
from psycopg import sql

import numpy as np
from beir_benchmark import load_dataset, tokenize
from evaluate import text_for_doc, vector_literal
from hybrid_client.balanced import install_balanced
from hybrid_client.plan_cache import install_plan_cache
from budget_trial import split_queries

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("nfcorpus", "quora", "fiqa", "scidocs", "arguana", "trec-covid", "scifact")


def config(ds):
    if ds not in DATASETS:
        raise ValueError(ds)
    return dict(
        host="127.0.0.1",
        port=int(os.environ["RETRY_PORT"]),
        user="postgres",
        dbname="retry_" + ds.replace("-", "_"),
        connect_timeout=10,
    )


def dataset(ds):
    return load_dataset(ds, *((0, 0) if ds == "scifact" else (20000, 300)))


def vector_paths(ds):
    if ds == "scifact":
        base = ROOT / "release-artifacts/0.2.0rc1/scifact"
        return base / "document-vectors.npy", base / "query-vectors.npy"
    folder = (
        "diagnostic-v1" if ds in ("nfcorpus", "arguana") else "diagnostic-bge128-v1"
    )
    base = ROOT / "diagnostics/results" / folder / ds / "vectors"
    return base / "bge128.npy", base / "bge-queries128.npy"


def inputs(ds, full=False):
    docs, queries, labels, _ = dataset(ds)
    vectors = np.load(vector_paths(ds)[1], mmap_mode="r")
    assert vectors.shape == (len(queries), 768)
    serialize = vector_literal if ds == "scifact" else lambda v: json.dumps(v.tolist())
    prepared = [
        (qid, sorted(set(tokenize(text))), serialize(v))
        for (qid, text), v in zip(queries, vectors, strict=True)
    ]
    if ds != "scifact" and not full:
        prepared = split_queries(prepared)[1]
    return [d["docid"] for d in docs], prepared, labels


def corpus(ds):
    docs, _, _, _ = dataset(ds)
    vectors = np.load(vector_paths(ds)[0], mmap_mode="r")
    assert vectors.shape == (len(docs), 768)
    return docs, vectors


def create(ds):
    begin = perf_counter()
    cfg = config(ds)
    db = cfg["dbname"]
    docs, vectors = corpus(ds)
    with psycopg.connect(**dict(cfg, dbname="postgres"), autocommit=True) as admin:
        admin.execute("LOAD 'vexdb_lite'")
        if admin.execute("SHOW vexdb.retry_distances").fetchone() != ("off",):
            raise RuntimeError("Expected isolated VexDB build with retry_distances off")
        admin.execute(
            sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(sql.Identifier(db))
        )
    with psycopg.connect(**cfg, autocommit=True) as c:
        c.execute("CREATE EXTENSION vexdb_lite")
        c.execute("SELECT vexdb_hybrid.init_corpus(768)")
        c.execute("DROP INDEX vexdb_hybrid.docs_embedding_idx")
        with (
            c.cursor() as cur,
            cur.copy(
                "COPY vexdb_hybrid.docs(doc_id,content,tokens,embedding) FROM STDIN"
            ) as cp,
        ):
            for i, (doc, v) in enumerate(zip(docs, vectors, strict=True), 1):
                text = text_for_doc(doc)
                cp.write_row((i, text, tokenize(text), vector_literal(v)))
        print(ds, "loaded", len(docs), round(perf_counter() - begin, 1), flush=True)
        c.execute(
            "CREATE INDEX docs_embedding_idx ON vexdb_hybrid.docs USING vexdb_graph(embedding floatvector_cosine_ops) WITH(m=16, ef_construction=128)"
        )
        c.execute("ANALYZE vexdb_hybrid.docs")
        c.execute("ANALYZE vexdb_hybrid.postings")
        assert (
            c.execute("SELECT count(*),sum(doc_len) FROM vexdb_hybrid.docs").fetchone()
            == c.execute(
                "SELECT n,total_len FROM vexdb_hybrid.bm25_corpus_stats"
            ).fetchone()
        )
        install_balanced(c)
        install_plan_cache(c)
        print(ds, "ready", round(perf_counter() - begin, 1), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    for dataset in sys.argv[1:] or DATASETS:
        create(dataset)
