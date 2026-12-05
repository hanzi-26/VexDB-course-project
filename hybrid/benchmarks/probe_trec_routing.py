"""Find slow TREC-COVID identifier queries with a bounded database timeout."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psycopg

from beir_benchmark import HERE, ROOT, SQL, load_dataset, tokenize
from evaluate import connection_args, vector_literal

DATABASE = "vexdb_beir_trec_covid_9ab00ea5"
LEXICAL = "SELECT * FROM vexdb_hybrid.identifier_bm25(%s, %s, 20, NULL)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default=DATABASE)
    parser.add_argument("--timeout-ms", type=int, default=1500)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    args.host, args.port, args.user = "127.0.0.1", 15433, "postgres"
    args.env_file = ROOT / ".vexdb-pg18.env"
    if args.timeout_ms < 1 or args.output.exists():
        parser.error("use a positive timeout and a new output directory")

    docs, queries, _, metadata = load_dataset("trec-covid", 20000, 300)
    vectors = np.load(HERE / ".cache/beir-queries-9ab00ea5e55d8123.npy", mmap_mode="r")
    measurements = []
    args.output.mkdir(parents=True)
    with psycopg.connect(**connection_args(args), dbname=args.database, autocommit=True) as conn:
        conn.execute("SELECT set_config('statement_timeout', %s, false)", (f"{args.timeout_ms}ms",))
        conn.execute("SET vexdb.ef_search=100")
        extension = conn.execute("SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'").fetchone()[0]
        for (qid, query), vector in zip(queries, vectors, strict=True):
            identifiers = conn.execute("SELECT vexdb_hybrid.identifier_terms(%s)", (query,)).fetchone()[0]
            if not identifiers:
                continue
            terms = tokenize(query)
            matches = conn.execute(
                "SELECT count(*) FROM vexdb_hybrid.docs "
                "WHERE vexdb_hybrid.identifier_terms(content) && %s",
                (identifiers,),
            ).fetchone()[0]
            started = perf_counter()
            row = {"qid": qid, "query": query, "identifiers": identifiers, "matched_docs": matches}
            try:
                found = conn.execute(SQL["routed"], (query, terms, vector_literal(vector), 11),
                                     prepare=False).fetchall()
                row.update(
                    route=found[0][1] if found else "empty",
                    ranked=[docs[docid-1]["docid"] for docid, _ in found],
                    timeout=False,
                )
            except psycopg.errors.QueryCanceled:
                row["timeout"] = True
            row["elapsed_ms"] = (perf_counter() - started) * 1000
            measurements.append(row)
            if row["timeout"] or (args.analyze and matches >= 100):
                explain = "EXPLAIN (ANALYZE, BUFFERS, TIMING OFF)" if args.analyze else "EXPLAIN (COSTS OFF)"
                plan = conn.execute(f"{explain} {LEXICAL}", (identifiers, terms), prepare=False).fetchall()
                (args.output / f"query-{qid}-plan.txt").write_text("\n".join(line[0] for line in plan) + "\n")
            print(f'query {qid}: {matches} matches, {row["elapsed_ms"]:.2f} ms, timeout={row["timeout"]}', flush=True)
    summary = {"extension": extension, "timeout_ms": args.timeout_ms, "dataset": metadata,
               "identifier_queries": len(measurements), "queries": measurements}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
