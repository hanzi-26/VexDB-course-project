"""Screen candidate-local forward scoring with frozen retrieval parameters."""

import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import psycopg

from evaluate import HERE,ROOT,connection_args,digest,vector_literal
from beir_benchmark import SEED,load_dataset,tokenize
from types import SimpleNamespace

settings=connection_args(SimpleNamespace(host="127.0.0.1",port=15433,user="postgres",env_file=ROOT/".vexdb-pg18.env"))
output={}
for name in ("nfcorpus","quora","trec-covid"):
    baseline=json.loads((HERE/"results/local-1.8/beir-local"/name/"summary.json").read_text())
    profile=json.loads((HERE/"results/review110"/name/"summary.json").read_text())["selected"]
    _,queries,_,meta=load_dataset(name,20000,300)
    key=digest([meta["archive_sha256"],20000,300,SEED,baseline["model"]])
    vectors=np.load(HERE/".cache"/f"beir-queries-{key}.npy",mmap_mode="r")
    selected=sorted(range(len(queries)),key=lambda i:len(tokenize(queries[i][1])),reverse=True)[:20]
    measurements={"point":[],"forward":[]}
    with psycopg.connect(**settings,dbname="vexdb_review110_"+name.replace("-","_"),autocommit=True) as conn:
        conn.execute((HERE/"adaptive_trial.sql").read_text())
        with conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            conn.execute("SET LOCAL vexdb.ef_search=100")
            for n,i in enumerate(selected[:5]+selected*3):
                params=(tokenize(queries[i][1]),vector_literal(vectors[i]),*profile)
                values={}
                for method in (("point","forward") if n%2 else ("forward","point")):
                    function="bounded_search" if method=="point" else "bounded_search_adaptive"
                    start=perf_counter_ns()
                    values[method]=conn.execute(f"SELECT * FROM vexdb_hybrid.{function}(%s,%s::floatvector,11,100,%s,%s,%s)",params,prepare=False).fetchall()
                    if n>=5:
                        measurements[method].append((perf_counter_ns()-start)/1e6)
                if [x[0] for x in values["point"]]!=[x[0] for x in values["forward"]]:
                    raise RuntimeError("Ranking mismatch")
                for a,b in zip(values["point"],values["forward"],strict=True):
                    if abs(a[1]-b[1])>1e-12:
                        raise RuntimeError("BM25 score mismatch")
    output[name]={k:{"p50_ms":float(np.percentile(v,50)),"p95_ms":float(np.percentile(v,95))}
                  for k,v in measurements.items()}
    print(name,output[name],flush=True)
(HERE/"results/adaptive-pilot.json").write_text(json.dumps(output,indent=2)+"\n")
