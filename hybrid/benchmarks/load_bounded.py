"""Closed-loop 1/4/8-client load test using a fixed NFCorpus query workload."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from math import ceil
from pathlib import Path
import threading
from time import perf_counter

import numpy as np
import psycopg

from beir_benchmark import SEED, SQL, load_dataset, tokenize
from evaluate import HERE, ROOT, connection_args, digest, vector_literal

BOUNDED="SELECT doc_id FROM vexdb_hybrid.bounded_search(%s,%s::floatvector,11,100,128,.65,'linear')"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--requests",type=int,default=1024)
    args=p.parse_args()
    args.host,args.port,args.user,args.env_file="127.0.0.1",15433,"postgres",ROOT/".vexdb-pg18.env"
    settings=connection_args(args)
    base=json.loads((HERE/"results/local-1.8/beir-local/nfcorpus/summary.json").read_text())
    _,queries,_,meta=load_dataset("nfcorpus",20000,300)
    key=digest([meta["archive_sha256"],20000,300,SEED,base["model"]])
    vectors=np.load(HERE/".cache"/f"beir-queries-{key}.npy",mmap_mode="r")
    workload=[(tokenize(text),vector_literal(v)) for (_,text),v in zip(queries,vectors,strict=True)]
    output=[]
    for clients in (1,4,8):
        for method in ("vector","full_rrf","bounded"):
            barrier=threading.Barrier(clients+1)
            def worker(number):
                samples=[]
                with psycopg.connect(**settings,dbname="vexdb_review110_nfcorpus") as conn:
                    conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                    conn.execute("SET LOCAL vexdb.ef_search=100")
                    conn.execute("SET LOCAL statement_timeout=60000")
                    def call(i):
                        terms,vector=workload[i%len(workload)]
                        if method=="vector":
                            return conn.execute(SQL["vector"],(vector,11),prepare=False).fetchall()
                        if method=="full_rrf":
                            return conn.execute(SQL["weighted_rrf"],(terms,vector,11),prepare=False).fetchall()
                        return conn.execute(BOUNDED,(terms,vector),prepare=False).fetchall()
                    for i in range(5):
                        call(number*5+i)
                    barrier.wait(timeout=120)
                    for i in range(number,args.requests,clients):
                        start=perf_counter()
                        result=call(i)
                        if len(result)>11:
                            raise RuntimeError("Query returned too many results")
                        samples.append((perf_counter()-start)*1000)
                return samples
            with ThreadPoolExecutor(max_workers=clients) as pool:
                futures=[pool.submit(worker,i) for i in range(clients)]
                start=perf_counter()
                barrier.wait(timeout=120)
                times=[ms for future in futures for ms in future.result()]
                seconds=perf_counter()-start
            output.append({"clients":clients,"method":method,"requests":len(times),
                           "p50_ms":float(np.percentile(times,50)),"p95_ms":float(np.percentile(times,95)),
                           "p99_ms":float(np.percentile(times,99)),"qps":len(times)/seconds})
            print(output[-1],flush=True)
    args.output.write_text(json.dumps({"database":"vexdb_review110_nfcorpus","load_model":"closed loop",
                                      "results":output},indent=2)+"\n")


if __name__=="__main__":
    main()
