"""Measure whether cheap lexical statistics improve selective BM25 routing."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

import numpy as np
import psycopg

from beir_benchmark import SEED, SQL, load_dataset, tokenize
from evaluate import HERE, ROOT, connection_args, digest, quality, vector_literal
from replay_beir_fusion import rank, split, top10

STATS = """
SELECT s.n, t.term, coalesce(f.df, 0)
FROM unnest(%s::text[]) t(term)
CROSS JOIN vexdb_hybrid.bm25_corpus_stats s
LEFT JOIN vexdb_hybrid.bm25_term_stats f ON f.term = t.term
"""
VECTOR = """
SELECT doc_id, 1.0 - (embedding <=> %s::floatvector) AS similarity
FROM vexdb_hybrid.docs ORDER BY embedding <=> %s::floatvector LIMIT 50
"""
HYBRID = """
SELECT doc_id FROM vexdb_hybrid.hybrid_search_weighted(%s, %s::floatvector, %s, 11, %s, 50, %s)
"""


def features(row, terms):
    scores = [value for doc, value in row["vector"] if doc != row["qid"]]
    gap = scores[0] - scores[4] if len(scores) >= 5 else 0.
    counts = [df for _, df in terms.values() if df]
    idf = [np.log((n + 1) / (df + .5)) for n, df in terms.values() if df]
    return [gap, scores[0] if scores else 0., mean(idf) if idf else 0., max(idf, default=0.),
            sum(df / n < .01 for n, df in terms.values() if df) / max(len(counts), 1),
            len(terms)]


def assess(train, test, profile, budget):
    def vectors(rows):
        return np.array([quality(top10((d for d, _ in row["vector"]), row["qid"]), row["qrels"], 10) for row in rows])

    def fused(rows):
        return np.array([quality(rank(row, *profile), row["qrels"], 10) for row in rows])

    train_x, test_x = (np.array([r["features"] for r in rows]) for rows in (train, test))
    gains = (fused(train) - vectors(train))[:, 0]
    center, scale = train_x.mean(0), train_x.std(0)
    scale[scale == 0] = 1
    train_scaled, test_scaled = (x-center for x in (train_x, test_x))
    train_scaled /= scale
    test_scaled /= scale
    weights = np.linalg.solve(train_scaled.T @ train_scaled + 10*np.eye(train_x.shape[1]),
                              train_scaled.T @ (gains-gains.mean()))
    pure, hybrid = vectors(test), fused(test)
    rng = np.random.default_rng(20261123)

    def metrics(result, triggers):
        diff = result[:, 0] - pure[:, 0]
        bootstrap = diff[rng.integers(0, len(test), size=(2500, len(test)))].mean(axis=1)
        return {"ndcg@10": result[:, 0].mean(), "recall@10": result[:, 1].mean(),
                "ndcg_delta_ci95": np.percentile(bootstrap, [2.5, 97.5]).tolist(), "hybrid_queries": triggers}

    def select(priority):
        selected = np.argsort(-priority, kind="stable")[:int(len(test)*budget)]
        result = pure.copy()
        result[selected] = hybrid[selected]
        return metrics(result, len(selected))

    return {"train_queries": len(train), "test_queries": len(test), "budget": budget, "fusion": profile,
            "vector": metrics(pure, 0), "always_fuse": metrics(hybrid, len(test)),
            "margin_only": select(-test_x[:, 0]), "lexical_and_margin": select(test_scaled @ weights),
            "ideal_gate_with_labels": select(hybrid[:, 0]-pure[:, 0]),
            "model": {"offset": center.tolist(), "scale": scale.tolist(), "weights": weights.tolist(),
                      "threshold": float(np.quantile(train_scaled @ weights, 1-budget))}}


def online(conn, test, terms, vectors, docs, result):
    _, weight, depth, k = result["fusion"]
    model = result["model"]
    offset, scale, weights = [np.array(model[key]) for key in ("offset", "scale", "weights")]
    metrics = {mode: [] for mode in ("vector", "always_fuse", "lexical_and_margin")}
    warmup = min(10, len(test))
    for i, row in enumerate(test[:warmup] + test):
        qid = row["qid"]
        vector = vectors[qid]
        query = terms[qid]
        order = tuple(metrics)
        for mode in order[i % 3:] + order[:i % 3]:
            start = perf_counter_ns()
            runs_hybrid = mode == "always_fuse"
            if mode == "vector":
                hits = conn.execute(SQL["vector"], (vector, 11), prepare=False).fetchall()
            if mode == "lexical_and_margin":
                hits = conn.execute(VECTOR, (vector, vector), prepare=False).fetchall()
                vec = [[docs[h[0]-1]["docid"], h[1]] for h in hits]
                counts = conn.execute(STATS, (query,), prepare=False).fetchall()
                x = features({"qid": qid, "vector": vec}, {t: (n, df) for n, t, df in counts})
                runs_hybrid = ((x-offset)/scale) @ weights >= model["threshold"]
            if runs_hybrid:
                hits = conn.execute(HYBRID, (query, vector, weight, depth, k), prepare=False).fetchall()
            ms = (perf_counter_ns()-start)/1e6
            if i >= warmup:
                ranking = top10((docs[h[0]-1]["docid"] for h in hits), qid)
                metrics[mode].append((*quality(ranking, row["qrels"], 10), ms, int(runs_hybrid)))
    return {mode: {"ndcg@10": mean(x[0] for x in values), "recall@10": mean(x[1] for x in values),
                   "p95_ms": float(np.percentile([x[2] for x in values], 95)),
                   "hybrid_queries": sum(x[3] for x in values)} for mode, values in metrics.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--profiles", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--online", nargs="+", default=[], help="also measure frozen 25%% policies through SQL")
    args = p.parse_args()
    args.host, args.port, args.user, args.env_file = "127.0.0.1", 15433, "postgres", ROOT / ".vexdb-pg18.env"
    settings = connection_args(args)
    profiles = json.loads(args.profiles.read_text())
    report = {}
    for name, profile in profiles.items():
        rows = list(map(json.loads, (args.candidates / f"{name}.jsonl").read_text().splitlines()))
        baseline = json.loads((HERE / "results/local-1.8/beir-local" / name / "summary.json").read_text())
        docs, queries, _, meta = load_dataset(name, 20000, 300)
        terms = {qid: sorted(set(tokenize(query))) for qid, query in queries}
        with psycopg.connect(**settings, dbname=baseline["database"]) as conn:
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            conn.execute("SET LOCAL vexdb.ef_search=100")
            conn.execute("SET LOCAL statement_timeout=60000")
            for row in rows:
                found = conn.execute(STATS, (terms[row["qid"]],)).fetchall()
                row["features"] = features(row, {term: (n, df) for n, term, df in found})
            train, test = split(rows)
            report[name] = [assess(train, test, profile["selected"]["rrf"], budget) for budget in (.25, .50)]
            if name in args.online:
                key = digest([meta["archive_sha256"], 20000, 300, SEED, baseline["model"]])
                query_vectors = np.load(HERE / ".cache" / f"beir-queries-{key}.npy", mmap_mode="r")
                by_id = {qid: vector_literal(v) for (qid, _), v in zip(queries, query_vectors, strict=True)}
                report[name][0]["online"] = online(conn, test, terms, by_id, docs, report[name][0])
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
