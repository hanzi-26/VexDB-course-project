"""Force parameterized KNN rescans on a single PG executor node."""

import json
import psycopg
from retry_trial import fixture, setup, telemetry


def nodes(plan):
    yield plan
    for child in plan.get("Plans", []):
        yield from nodes(child)


def check(ds):
    _, queries, _ = fixture.inputs(ds)
    vectors = [q[2] for q in queries[:8]]
    vectors.extend([vectors[0], vectors[1]])
    stmt = """
        SELECT q.n, h.doc_id, h.dist
        FROM unnest(%s::text[]) WITH ORDINALITY AS q(v,n)
        CROSS JOIN LATERAL (
            SELECT d.doc_id, d.embedding <=> q.v::floatvector AS dist
            FROM vexdb_hybrid.docs d
            ORDER BY d.embedding <=> q.v::floatvector LIMIT 101
        ) h
    """
    out = {}
    for mode in ("off", "reuse"):
        with psycopg.connect(**fixture.config(ds), autocommit=True) as c:
            setup(c, mode)
            c.execute("SET LOCAL enable_memoize=off")
            plan = c.execute("EXPLAIN (ANALYZE, FORMAT JSON) " + stmt, (vectors,)).fetchone()[0][0][
                "Plan"
            ]
            scans = [p for p in nodes(plan) if p.get("Index Name") == "docs_embedding_idx"]
            assert len(scans) == 1 and scans[0]["Actual Loops"] == len(vectors), plan
            rows = c.execute(stmt, (vectors,)).fetchall()
            assert len(rows) == 101 * len(vectors)
            info = telemetry(c)
            results = [[row[1:] for row in rows if row[0] == j] for j in range(1, len(vectors) + 1)]
            assert results[:2] == results[-2:] and results[0] != results[1]
            if mode == "off":
                baseline = results
                assert info["slot_bytes"] == 0
            else:
                assert results == baseline
                assert info["slot_bytes"] > 0 and info["reused"] > 0, info
            out[mode] = dict(loops=scans[0]["Actual Loops"], rows=len(rows), last_scan=info)
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    print(json.dumps({ds: check(ds) for ds in ("fiqa", "scifact")}, indent=2))
