"""Compare batched corpus inserts with and without maintained BM25 statistics."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import psycopg

from evaluate import ROOT, connection_args

INSERT_BATCH = """
INSERT INTO vexdb_hybrid.docs (doc_id, content, tokens, embedding, category)
SELECT doc_id + %s, content, tokens, embedding, category
FROM vexdb_hybrid.docs ORDER BY doc_id LIMIT %s
"""


def measure(conn, offset, rows):
    with conn.transaction(force_rollback=True):
        start = perf_counter_ns()
        inserted = conn.execute(INSERT_BATCH, (offset, rows)).rowcount
        if inserted != rows:
            raise RuntimeError(f"Expected {rows} inserted documents, got {inserted}")
        return (perf_counter_ns() - start) / 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.host, args.port, args.user, args.env_file = "127.0.0.1", 15433, "postgres", ROOT / ".vexdb-pg18.env"
    settings = connection_args(args)
    rows, repeats = 1000, 5
    with (
        psycopg.connect(**settings, dbname=args.before, autocommit=True) as before,
        psycopg.connect(**settings, dbname=args.after, autocommit=True) as after,
    ):
        metadata = [conn.execute("""
            SELECT count(*), max(doc_id),
                (SELECT extversion FROM pg_extension WHERE extname = 'vexdb_lite')
            FROM vexdb_hybrid.docs
            """).fetchone() for conn in (before, after)]
        if metadata[0][:2] != metadata[1][:2] or metadata[0][0] < rows:
            raise RuntimeError("The databases must contain the same imported corpus")
        offset = metadata[0][1]
        times = [[], []]
        for i in range(repeats + 1):
            for j in (range(2) if i % 2 == 0 else reversed(range(2))):
                elapsed = measure((before, after)[j], offset, rows)
                if i:
                    times[j].append(elapsed)

    result = {
        "rows_per_insert": rows,
        "repeats": repeats,
        "samples_exclude_rollback_and_commit": True,
        "versions": {
            info[2]: {"samples_ms": samples, "median_ms": median(samples)}
            for info, samples in zip(metadata, times, strict=True)
        },
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
