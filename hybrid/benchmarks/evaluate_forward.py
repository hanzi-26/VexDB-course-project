"""Frozen-profile comparison of point-probe and forward candidate scoring."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import psycopg

from beir_benchmark import SEED,SQL,load_dataset,tokenize
from evaluate import HERE,ROOT,connection_args,digest,vector_literal
from standard_metrics import quality

settings=connection_args(SimpleNamespace(host="127.0.0.1",port=15433,user="postgres",env_file=ROOT/".vexdb-pg18.env"))
out=HERE/"results/forward111"
out.mkdir(exist_ok=True)
for name in ("nfcorpus","quora","trec-covid"):
    baseline=json.loads((HERE/"results/local-1.8/beir-local"/name/"summary.json").read_text())
    profile=json.loads((HERE/"results/review110"/name/"summary.json").read_text())["selected"]
    docs,queries,qrels,meta=load_dataset(name,20000,300)
    key=digest([meta["archive_sha256"],20000,300,SEED,baseline["model"]])
    vectors=np.load(HERE/".cache"/f"beir-queries-{key}.npy",mmap_mode="r")
    ordered=sorted([(qid,text,vector_literal(v)) for (qid,text),v in zip(queries,vectors,strict=True)],
                   key=lambda r:sha256(("bounded19:"+r[0]).encode()).digest())
    test=ordered[len(ordered)//2:]
    rows=[]
    samples={m:[] for m in ("vector","point","forward")}
    with psycopg.connect(**settings,dbname="vexdb_review110_"+name.replace("-","_"),autocommit=True) as conn:
        version=conn.execute("SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'").fetchone()[0]
        if version != "1.11":
            # Remove only the unowned pilot function in these isolated trial databases.
            conn.execute("DROP FUNCTION IF EXISTS vexdb_hybrid.bounded_search_forward("
                         "text[],floatvector,integer,integer,integer,double precision,text,text)")
            conn.execute("ALTER EXTENSION vexdb_lite UPDATE TO '1.11'")
        with conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            conn.execute("SET LOCAL vexdb.ef_search=100")
            conn.execute("SET LOCAL statement_timeout=60000")
            for i,(qid,text,vec) in enumerate(test[:10]+test*3):
                timed=i>=10
                values={}
                modes=tuple(samples)
                for mode in modes[i%3:]+modes[:i%3]:
                    if mode=="vector":
                        query,params=SQL["vector"],(vec,11)
                    else:
                        func="bounded_search" if mode=="point" else "bounded_search_forward"
                        query=f"SELECT * FROM vexdb_hybrid.{func}(%s,%s::floatvector,11,100,%s,%s,%s)"
                        params=(tokenize(text),vec,*profile)
                    start=perf_counter_ns()
                    found=conn.execute(query,params,prepare=False).fetchall()
                    ms=(perf_counter_ns()-start)/1e6
                    values[mode]=found
                    if timed:
                        samples[mode].append(ms)
                if [h[0] for h in values["point"]]!=[h[0] for h in values["forward"]]:
                    raise RuntimeError(f"{name}/{qid}: ranking mismatch")
                for a,b in zip(values["point"],values["forward"],strict=True):
                    if abs(a[1]-b[1])>1e-12:
                        raise RuntimeError(f"{name}/{qid}: BM25 mismatch")
                if timed and len(rows)<len(test):
                    row={"qid":qid,"methods":{}}
                    for mode,hits in values.items():
                        ranked=[docs[h[0]-1]["docid"] for h in hits if docs[h[0]-1]["docid"]!=qid][:10]
                        n,r=quality(ranked,qrels[qid])
                        row["methods"][mode]={"ndcg@10":n,"recall@10":r,"ranked":ranked}
                    rows.append(row)
    summary={"dataset":name,"queries":len(test),"repeats":3,"profile":profile,
             "metric_gain":"linear","score_tolerance":1e-12,"ranking_mismatches":0,"methods":{}}
    for mode,times in samples.items():
        summary["methods"][mode]={"ndcg@10":mean(r["methods"][mode]["ndcg@10"] for r in rows),
                                  "recall@10":mean(r["methods"][mode]["recall@10"] for r in rows),
                                  "p50_ms":float(np.percentile(times,50)),"p95_ms":float(np.percentile(times,95))}
    (out/f"{name}.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)
