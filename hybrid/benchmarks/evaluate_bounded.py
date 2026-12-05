"""Compare bounded retrieval with deployed mainstream fusion baselines on BEIR."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean
from time import perf_counter_ns

import numpy as np
import psycopg
from psycopg import sql

from beir_benchmark import BENCHMARKS, SEED, SQL, load_dataset, tokenize
from evaluate import HERE, ROOT, connection_args, digest, quality, vector_literal

BOUNDED = """SELECT doc_id FROM vexdb_hybrid.bounded_search(
%s, %s::floatvector, 11, 100, %s, %s, %s)"""
CONFIGS = {
    "window_rrf": (0, .2, "rrf"),
    "bounded_rrf": (512, .2, "rrf"),
    "bounded_linear": (512, .2, "linear"),
}
TRIALS = [(budget, weight, method) for budget in (0, 128, 512)
          for weight in (.1, .2, .5, .65) for method in ("rrf", "linear")]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=BENCHMARKS, default=["nfcorpus", "quora", "trec-covid"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--version", default="1.9", choices=("1.9", "1.10", "1.11"))
    p.add_argument("--frozen-profiles", type=Path)
    p.add_argument("--database-prefix")
    p.add_argument("--standard-metrics", action="store_true", default=True,
                   help="use trec_eval linear gains (the default)")
    p.add_argument("--compare-reference", action="store_true")
    p.add_argument("--include-forward", action="store_true")
    p.add_argument("--include-routing", action="store_true")
    p.add_argument("--repeats", type=int, default=1)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("--repeats must be positive")
    global quality
    if args.standard_metrics:
        from standard_metrics import quality
    profiles = json.loads(args.frozen_profiles.read_text()) if args.frozen_profiles else None
    args.host, args.port, args.user, args.env_file = "127.0.0.1", 15433, "postgres", ROOT / ".vexdb-pg18.env"
    settings = connection_args(args)
    args.output.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        output = args.output / dataset
        if (output / "summary.json").exists():
            continue
        baseline = json.loads((HERE / "results/local-1.8/beir-local" / dataset / "summary.json").read_text())
        docs, queries, qrels, meta = load_dataset(dataset, 20000, 300)
        key = digest([meta["archive_sha256"], 20000, 300, SEED, baseline["model"]])
        vectors = np.load(HERE / ".cache" / f"beir-queries-{key}.npy", mmap_mode="r")
        ordered = sorted([(qid, text, vector_literal(v)) for (qid,text),v in zip(queries,vectors,strict=True)],
                         key=lambda row: sha256(("bounded19:"+row[0]).encode()).digest())
        train, test = ordered[:len(ordered)//2], ordered[len(ordered)//2:]
        database = args.database_prefix + dataset.replace("-", "_") if args.database_prefix else baseline["database"]
        with psycopg.connect(**settings, dbname=database, autocommit=True) as conn:
            if conn.execute("SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'").fetchone()[0] != args.version:
                conn.execute(sql.SQL("ALTER EXTENSION vexdb_lite UPDATE TO {}").format(sql.Literal(args.version)))
            with conn.transaction():
                conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                conn.execute("SET LOCAL vexdb.ef_search=100")
                conn.execute("SET LOCAL statement_timeout=60000")
                # Small calibration partition within training keeps SQL tuning bounded.
                calibration = train[:min(30, len(train))]
                trials = []
                has_profile = profiles is not None and dataset in profiles
                for config in ([] if has_profile else TRIALS):
                    score = []
                    for qid, text, vector in calibration:
                        hits = conn.execute(BOUNDED,(tokenize(text),vector,*config),prepare=False).fetchall()
                        ranked = [docs[h[0]-1]["docid"] for h in hits if docs[h[0]-1]["docid"] != qid][:10]
                        score.append(quality(ranked,qrels[qid],10)[0])
                    trials.append((mean(score),config))
                chosen = profiles[dataset]["selected"] if has_profile else max(trials, key=lambda item: item[0])[1]
                body = conn.execute(
                    "SELECT prosrc FROM pg_proc WHERE oid = "
                    "'vexdb_hybrid.bounded_search(text[],floatvector,integer,integer,integer,"
                    "double precision,text,text)'::regprocedure"
                ).fetchone()[0].split("RETURN QUERY", 1)[1].rsplit("END;", 1)[0].strip().rstrip(";")
                params = {
                    "query_terms": tokenize(test[0][1]), "query_vector": test[0][2],
                    "top_k": 11, "vector_candidates": 100, "posting_budget": chosen[0],
                    "text_weight": chosen[1], "fusion": chosen[2], "category_filter": None,
                }
                for name, value in params.items():
                    literal = sql.Literal(value).as_string(conn)
                    if name == "query_vector":
                        literal += "::floatvector"
                    if name == "query_terms":
                        literal += "::text[]"
                    body = re.sub(r"\b" + name + r"\b", lambda _: literal, body)
                plan = conn.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + body).fetchone()[0]
                methods = ("vector","bm25","full_rrf","window_rrf","bounded_rrf","bounded_linear","calibrated")
                if args.compare_reference:
                    methods += ("reference_19",)
                if args.include_forward:
                    methods += ("forward_111",)
                if args.include_routing:
                    methods += ("routed",)
                rows = []
                for i,(qid,text,vector) in enumerate(test[:10]+test*args.repeats):
                    terms = tokenize(text)
                    calls = {
                        "vector": (SQL["vector"],(vector,11)),
                        "bm25": (SQL["bm25"],(terms,11)),
                        "full_rrf": (SQL["weighted_rrf"],(terms,vector,11)),
                        **{name:(BOUNDED,(terms,vector,*cfg)) for name,cfg in CONFIGS.items()},
                        "calibrated": (BOUNDED,(terms,vector,*chosen)),
                    }
                    if args.compare_reference:
                        calls["reference_19"] = (
                            BOUNDED.replace(".bounded_search(", ".bounded_search_reference("),
                            (terms,vector,*chosen),
                        )
                    if args.include_forward:
                        calls["forward_111"] = (
                            BOUNDED.replace(".bounded_search(", ".bounded_search_forward("),
                            (terms,vector,*chosen),
                        )
                    if args.include_routing:
                        calls["routed"] = (SQL["routed"], (text,terms,vector,11))
                    row = {"qid":qid,"methods":{}}
                    offset=i%len(methods)
                    for name in methods[offset:]+methods[:offset]:
                        statement,params=calls[name]
                        start=perf_counter_ns()
                        hits=conn.execute(statement,params,prepare=False).fetchall()
                        ms=(perf_counter_ns()-start)/1e6
                        ranked=[docs[h[0]-1]["docid"] for h in hits if docs[h[0]-1]["docid"]!=qid][:10]
                        n,r=quality(ranked,qrels[qid],10)
                        row["methods"][name]={"ndcg@10":n,"recall@10":r,"ms":ms,"ranked":ranked}
                    if i>=10:
                        if args.include_forward and row["methods"]["calibrated"]["ranked"] != row["methods"]["forward_111"]["ranked"]:
                            raise RuntimeError(f"Forward ranking changed: {qid}")
                        if args.compare_reference and row["methods"]["calibrated"]["ranked"] != row["methods"]["reference_19"]["ranked"]:
                            raise RuntimeError(f"Ranking changed during optimization: {qid}")
                        rows.append(row)
                    if len(rows) and len(rows)%50==0:
                        print(dataset,len(rows),"/",len(test),flush=True)
                summary={
                    "dataset":dataset,"extension":args.version,"documents":len(docs),
                    "queries":len(test),"calibration_queries":len(calibration),"selected":chosen,
                    "database":database, "fixed_configs":CONFIGS,"ef_search":100,
                    "metric_gain":"linear" if args.standard_metrics else "exponential",
                    "profiles_frozen":has_profile,
                    "unique_test_queries":len(test),"repeats":args.repeats,
                    "methods":{m:{
                        "ndcg@10":mean(row["methods"][m]["ndcg@10"] for row in rows),
                        "recall@10":mean(row["methods"][m]["recall@10"] for row in rows),
                        "p95_ms":float(np.percentile([row["methods"][m]["ms"] for row in rows],95))
                    } for m in methods}}
        output.mkdir(parents=True,exist_ok=True)
        (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        (output/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")
        (output/"queries.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
        print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    main()
