"""Run local VexDB vector-only benchmarks against exact top-10 neighbors."""

import argparse
import json
from pathlib import Path
import struct
from time import perf_counter

import h5py
import numpy as np
import psycopg
from psycopg import sql

from evaluate import ROOT, connection_args, setup_database, vector_literal


def exact_top10(base, queries, metric):
    norms = (base * base).sum(axis=1) if metric == "l2" else None
    result = []
    for start in range(0, len(queries), 64):
        batch = queries[start:start+64]
        scores = batch @ base.T
        if metric == "l2":
            scores *= 2
            scores -= norms
        ids = np.argpartition(scores, -10, axis=1)[:, -10:]
        result.extend(ids)
    return np.asarray(result)


def inputs(name):
    if name == "sift":
        with h5py.File(ROOT / "benchmarks/sift-1m/sift-128-euclidean.hdf5") as data:
            return data["train"][:], data["test"][:], data["neighbors"][:, :10], "l2"
    if name == "catalog":
        path = ROOT / "benchmarks/catalog-20k"
        base = np.fromfile(path / "base.f32", dtype="<f4").reshape(-1, 64)
        queries = np.fromfile(path / "queries.f32", dtype="<f4").reshape(-1, 64)
        return base, queries, exact_top10(base, queries, "l2"), "l2"

    import pyarrow.parquet as pq
    blocks = []
    for path in sorted((ROOT / "benchmarks/dbpedia").glob("*.parquet")):
        file = pq.ParquetFile(path)
        vector_column = next(field.name for field in file.schema_arrow
                             if hasattr(field.type, "value_type") and field.type.value_type.bit_width in (32, 64))
        for batch in file.iter_batches(columns=[vector_column], batch_size=4096):
            arr = batch.column(0)
            if arr.null_count:
                raise ValueError("Null DBpedia vectors")
            blocks.append(np.asarray(arr.flatten()).reshape(len(arr), -1).astype(np.float32))
            if len(blocks) * 4096 >= 106000 and sum(len(block) for block in blocks) >= 101024:
                break
        if sum(len(block) for block in blocks) >= 101024:
            break
    vectors = np.concatenate(blocks)[:101024]
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    base, queries = vectors[:100000], vectors[100000:]
    return base, queries, exact_top10(base, queries, "cosine"), "cosine"


def copy_vectors(conn, base):
    dim = base.shape[1]
    rowtype = np.dtype([
        ("count", ">i2"), ("idsize", ">i4"), ("id", ">i8"),
        ("vecsize", ">i4"), ("dim", ">i2"), ("reserved", ">i2"),
        ("vec", ">f4", (dim,)),
    ])
    with conn.cursor().copy("COPY vectors (id, embedding) FROM STDIN WITH (FORMAT binary)") as copy:
        copy.write(b"PGCOPY\n\xff\r\n\x00" + struct.pack(">ii", 0, 0))
        for offset in range(0, len(base), 4096):
            block = base[offset:offset+4096]
            rows = np.zeros(len(block), dtype=rowtype)
            rows["count"], rows["idsize"], rows["vecsize"], rows["dim"] = 2, 8, 4 + dim * 4, dim
            rows["id"] = np.arange(offset, offset + len(block))
            rows["vec"] = block
            copy.write(rows.tobytes())
        copy.write(struct.pack(">h", -1))


def create_index(settings, database, base, version, metric, workers):
    setup_database(settings, database)
    with psycopg.connect(**settings, dbname=database) as conn:
        if conn.execute("SELECT to_regclass('public.vector_bench_info')").fetchone()[0]:
            info = conn.execute("SELECT rows, build_seconds FROM vector_bench_info").fetchone()
            if info[0] != len(base):
                raise RuntimeError("Benchmark database row count differs")
            return info[1]
        conn.execute(sql.SQL("CREATE EXTENSION vexdb_lite VERSION {}").format(sql.Literal(version)))
        conn.execute(sql.SQL("CREATE TABLE vectors (id bigint PRIMARY KEY, embedding floatvector({}))").format(
            sql.Literal(base.shape[1])
        ))
        started = perf_counter()
        copy_vectors(conn, base)
        print(f"{database}: copied {len(base)} vectors in {perf_counter()-started:.1f}s", flush=True)
        conn.execute("SET LOCAL maintenance_work_mem='3GB'")
        conn.execute("SET LOCAL max_parallel_maintenance_workers=0")
        opclass = "floatvector_l2_ops" if metric == "l2" else "floatvector_cosine_ops"
        started = perf_counter()
        conn.execute(sql.SQL(
            "CREATE INDEX vectors_graph ON vectors USING vexdb_graph (embedding {}) "
            "WITH (m=16, ef_construction=128, parallel_workers={})"
        ).format(sql.Identifier(opclass), sql.Literal(workers)))
        duration = perf_counter()-started
        conn.execute("ANALYZE vectors")
        conn.execute("CREATE TABLE vector_bench_info (rows bigint, build_seconds float8)")
        conn.execute("INSERT INTO vector_bench_info VALUES (%s,%s)", (len(base), duration))
        print(f"{database}: built graph in {duration:.1f}s", flush=True)
        return duration


def measure(settings, database, queries, expected, metric, version):
    operator = "<->" if metric == "l2" else "<=>"
    statement = f"SELECT id FROM vectors ORDER BY embedding {operator} %s::floatvector LIMIT 10"
    results = {}
    with psycopg.connect(**settings, dbname=database) as conn:
        installed = conn.execute("SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'").fetchone()[0]
        assert installed == version
        # The benchmark compares the graph AM on both versions, including small corpora.
        conn.execute("SET LOCAL enable_seqscan = off")
        plan = conn.execute("EXPLAIN (COSTS OFF) " + statement, (queries[0],)).fetchall()
        if not any("Index Scan using vectors_graph" in line[0] for line in plan):
            raise RuntimeError(f"Expected VexDB graph plan in {database}")
        size = conn.execute("SELECT pg_relation_size('vectors_graph')").fetchone()[0]
        for ef in (50, 100, 200):
            conn.execute("SELECT set_config('vexdb.ef_search', %s, true)", (str(ef),))
            for query in queries[:50]:
                conn.execute(statement, (query,), prepare=False).fetchall()
            durations = []
            total_hits = 0
            started = perf_counter()
            for query, truth in zip(queries, expected, strict=True):
                before = perf_counter()
                rows = conn.execute(statement, (query,), prepare=False).fetchall()
                durations.append((perf_counter() - before) * 1000)
                total_hits += len({row[0] for row in rows}.intersection(truth))
            results[str(ef)] = {
                "recall@10": total_hits / (len(queries) * 10),
                "p95_ms": float(np.percentile(durations, 95)),
                "qps": len(queries)/(perf_counter()-started),
                "index_bytes_main_fork": size,
            }
            print(f"{database}: ef={ef} {results[str(ef)]}", flush=True)
    return results


def clone_and_upgrade(settings, source, target, version):
    with psycopg.connect(**settings, dbname="postgres", autocommit=True) as conn:
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (target,)).fetchone():
            # VexDB uses the VM fork for vector pages. FILE_COPY preserves it verbatim.
            conn.execute(sql.SQL("CREATE DATABASE {} WITH TEMPLATE {} STRATEGY FILE_COPY").format(
                sql.Identifier(target), sql.Identifier(source)
            ))
    with psycopg.connect(**settings, dbname=target) as conn:
        installed = conn.execute("SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'").fetchone()[0]
        if installed != version:
            conn.execute(sql.SQL("ALTER EXTENSION vexdb_lite UPDATE TO {}").format(sql.Literal(version)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("sift", "catalog", "dbpedia"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--versions", nargs="+", choices=("1.2", "1.5", "1.8"), default=("1.2", "1.5"))
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    args.host, args.port, args.user, args.env_file = "127.0.0.1", 15433, "postgres", ROOT / ".vexdb-pg18.env"
    if args.output.exists() and not args.build_only:
        raise FileExistsError(args.output)
    settings = connection_args(args)
    base, vectors, truth, metric = inputs(args.dataset)
    if len(base) < 10 or len(vectors) != len(truth):
        raise ValueError("Invalid benchmark vectors or ground truth")
    queries = [vector_literal(v) for v in vectors]
    summary = {"dataset": args.dataset, "metric": metric, "documents": len(base),
               "dimensions": base.shape[1], "queries": len(queries), "versions": {}}
    original = f"vexdb_bench_{args.dataset}_12"
    build = create_index(settings, original, base, "1.2", metric, args.workers)
    for version in args.versions:
        database = f"vexdb_bench_{args.dataset}_{version.replace('.', '')}"
        if version != "1.2":
            clone_and_upgrade(settings, original, database, version)
        if not args.build_only:
            summary["versions"][version] = {
                "build_seconds": build, "search": measure(settings, database, queries, truth, metric, version),
            }
    if not args.build_only:
        summary["comparison"] = "Upgraded versions use a physical clone of the 1.2 graph"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
