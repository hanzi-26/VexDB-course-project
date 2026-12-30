"""Forced retry on a single-layer reference graph. Not an SQL benchmark."""

import argparse
from collections import Counter
import ctypes as ct
import hashlib
import json
from itertools import permutations
import math
from pathlib import Path
from time import perf_counter_ns

from retry_fixture import DATASETS, corpus, inputs, text_for_doc, tokenize
from standard_metrics import quality
import faiss
import numpy as np

MODES = ("off", "observe", "reuse")


def graph(x, path):
    # Fix FAISS construction order and cache the exact base-layer edges.
    key = hashlib.sha256(x.tobytes() + faiss.__version__.encode()).hexdigest()
    if path.exists():
        with np.load(path) as f:
            if str(f["key"]) == key:
                return f["edges"], int(f["entry"])
    index = faiss.IndexHNSWFlat(x.shape[1], 16, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 128
    index.add(x)
    offsets = faiss.vector_to_array(index.hnsw.offsets)[:-1].astype(np.int64)
    neighbors = faiss.vector_to_array(index.hnsw.neighbors)
    edges = np.ascontiguousarray(neighbors[offsets[:, None] + np.arange(32)], dtype=np.int32)
    entry = int(index.hnsw.entry_point)
    np.savez(path, edges=edges, entry=entry, key=key)
    return edges, entry


def prepare(dataset, out):
    docs, vectors = corpus(dataset)
    x = np.array(vectors, dtype=np.float32, order="C", copy=True)
    faiss.normalize_L2(x)
    edges, entry = graph(x, out / (dataset + ".npz"))
    assert edges.shape == (len(x), 32) and 0 <= entry < len(x)
    assert edges.min() >= -1 and edges.max() < len(x) and x.shape[1] == 768
    return docs, x, edges, entry


def ranking(docs, ids, qs):
    terms = {t for _, ts, _ in qs for t in ts}
    postings = {t: [] for t in terms}
    lengths = []
    for i, doc in enumerate(docs):
        tokens = tokenize(text_for_doc(doc))
        lengths.append(len(tokens))
        for t, tf in Counter(tokens).items():
            if t in terms:
                postings[t].append((i, tf))
    norms = 1.2 * (0.25 + 0.75 * np.asarray(lengths) / np.mean(lengths))
    weights = {}
    for t, rows in postings.items():
        if rows:
            ix, tf = np.asarray(rows).T
            idf = math.log1p((len(docs) - len(rows) + 0.5) / (len(rows) + 0.5))
            weights[t] = ix, idf * (tf * 2.2) / (tf + norms[ix])

    def rank(qid, ts, neighbors, distances):
        scores = np.zeros(len(docs))
        for t in ts:
            if t in weights:
                ix, vals = weights[t]
                scores[ix] += vals
        bm25 = [
            ids[i] for i in np.argsort(-scores, kind="stable") if scores[i] > 0 and ids[i] != qid
        ][:10]
        pool = dict(zip(neighbors[:100], distances[:100]))
        for i, dist in zip(neighbors[100:], distances[100:]):
            if i not in pool:
                pool[i] = dist
                break
        kept = sorted((float(d), i) for i, d in pool.items() if ids[i] != qid)[:100]
        dense = [ids[i] for d, i in kept[:10]]
        lo, hi = kept[0][0], kept[-1][0]
        max_text = max(scores[i] for d, i in kept[:50])
        fused = []
        for pos, (d, i) in enumerate(kept):
            value = (hi - d) / (hi - lo) if hi > lo else 1.0
            if max_text > 0:
                value = 0.7 * value + (0.3 * scores[i] / max_text if pos < 50 else 0.0)
            fused.append((-value, d, i))
        return bm25, dense, [ids[i] for _, _, i in sorted(fused)[:10]]

    return rank


def experiment(ds, out, run, repeats):
    docs, x, edges, entry = prepare(ds, out)
    ids, qs, labels = inputs(ds)
    assert [d["docid"] for d in docs] == ids
    rank = ranking(docs, ids, qs)
    queries = np.asarray([json.loads(v) for _, _, v in qs], dtype=np.float32, order="C")
    assert queries.shape == (len(qs), x.shape[1])
    faiss.normalize_L2(queries)
    idx = np.empty(300, np.int32)
    dist = np.empty(300, np.float32)
    stats = np.empty(5, np.uint64)
    first = (x.ctypes.data, edges.ctypes.data, *x.shape, edges.shape[1], entry)
    last = (idx.ctypes.data, dist.ctypes.data, stats.ctypes.data)
    raw = []
    for rounds in (1, 2):
        for v in queries[:10]:
            for mode in range(3):
                run(*first, v.ctypes.data, mode, rounds, *last)
        for repeat in range(repeats):
            schedule = np.random.default_rng(1383 + repeat).permutation(len(qs))
            # Separate whole sweeps so a different mode does not warm up the
            # very same query. Balance all mode positions and predecessors.
            order = list(permutations(range(3)))[repeat % 6]
            samples = [{} for _ in qs]
            for mode in order:
                for i in schedule:
                    query = queries[i].ctypes.data
                    start = perf_counter_ns()
                    length = run(*first, query, mode, rounds, *last)
                    elapsed = (perf_counter_ns() - start) / 1e6
                    assert length == (300 if rounds == 2 else 100)
                    samples[i][mode] = (
                        idx[:length].tobytes(),
                        dist[:length].tobytes(),
                        stats.tolist(),
                        elapsed,
                    )
            for (qid, terms, _), results in zip(qs, samples, strict=True):
                assert results[0][:2] == results[1][:2] == results[2][:2], (ds, qid)
                off, obs, reuse = [results[j][2] for j in range(3)]
                assert off[0] == obs[0] == obs[1] + obs[2] == reuse[0] + reuse[3]
                assert obs[1:] == reuse[1:]
                row = dict(
                    qid=qid,
                    rounds=rounds,
                    repeat=repeat,
                    initial=obs[1],
                    retry=obs[2],
                    saved=reuse[3],
                    slot_bytes=obs[4],
                    ms=[results[m][3] for m in range(3)],
                )
                if rounds == 2 and repeat == 0:
                    row["quality"] = [
                        quality(r, labels[qid])
                        for r in rank(
                            qid,
                            terms,
                            np.frombuffer(results[0][0], np.int32),
                            np.frombuffer(results[0][1], np.float32),
                        )
                    ]
                raw.append(row)
    (out / (ds + ".json")).write_text(json.dumps(raw))
    both = [r for r in raw if "quality" in r]
    total = sum(r["initial"] + r["retry"] for r in both)
    saved = sum(r["saved"] for r in both)
    summary = dict(
        documents=len(x),
        queries=len(qs),
        calls=total,
        saved=saved,
        retry_calls=sum(r["retry"] for r in both),
        slot_bytes=both[0]["slot_bytes"],
        graph_sha256=hashlib.sha256(edges.tobytes()).hexdigest(),
        entry=entry,
        mismatches=0,
        quality=dict(
            zip(("bm25", "dense", "hybrid"), np.mean([r["quality"] for r in both], axis=0).tolist())
        ),
    )
    for rounds in (1, 2):
        times = [r["ms"] for r in raw if r["rounds"] == rounds]
        summary[str(rounds)] = dict(
            zip(MODES, np.percentile(times, [50, 95, 99], axis=0).T.tolist())
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    if not __debug__ or args.repeats < 6 or args.repeats % 6:
        parser.error("Enable assertions and use a positive multiple of six repeats")
    args.out.mkdir(exist_ok=True, parents=True)
    faiss.omp_set_num_threads(1)
    run = ct.CDLL(str(args.library.resolve())).replay
    run.argtypes = (
        [ct.c_void_p] * 2 + [ct.c_int] * 4 + [ct.c_void_p] + [ct.c_int] * 2 + [ct.c_void_p] * 3
    )
    report = dict(
        scope="Offline reference graph, forced retry. Not VexDB or SQL performance.",
        faiss=faiss.__version__,
        repeats=args.repeats,
        quality_order=["ndcg@10", "recall@10"],
        latency_ms=["p50", "p95", "p99"],
        datasets={},
    )
    for dataset in args.datasets:
        result = experiment(dataset, args.out, run, args.repeats)
        print(dataset, result["saved"], result["calls"], flush=True)
        report["datasets"][dataset] = result
        (args.out / "offline.json").write_text(json.dumps(report, indent=2) + "\n")
