"""Re-evaluate stored rankings with official trec_eval and paired uncertainty."""

import argparse
import json
from pathlib import Path
from statistics import mean
import subprocess
import tempfile

import numpy as np

from beir_benchmark import load_dataset
from standard_metrics import quality


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--trec-eval", type=Path, required=True)
    args=p.parse_args()
    all_results={}
    for directory in sorted(args.results.iterdir()):
        path=directory/"queries.jsonl"
        if not path.exists() or directory.name=="miracl-100k":
            continue
        _, _, labels, _=load_dataset(directory.name,20000,300)
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        rng=np.random.default_rng(20261125)
        indices=rng.integers(0,len(rows),size=(5000,len(rows)))
        results={}
        methods=tuple(rows[0]["methods"])
        vectors=np.array([quality(r["methods"]["vector"]["ranked"],labels[r["qid"]])[0] for r in rows])
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            qrels=root/"qrels"
            qrels.write_text("".join(f"{r['qid']} 0 {d} {rel}\n" for r in rows for d,rel in labels[r["qid"]].items()))
            for method in methods:
                run=root/"run"
                run.write_text("".join(f"{r['qid']} Q0 {d} {rank} {100-rank} local\n" for r in rows
                                       for rank,d in enumerate(r["methods"][method]["ranked"],1)))
                raw=subprocess.check_output([str(args.trec_eval),"-q","-c","-m","ndcg_cut.10","-m","recall.10",
                                              str(qrels),str(run)],text=True)
                external={}
                for line in raw.splitlines():
                    metric,qid,value=line.split()
                    if qid!="all":
                        external.setdefault(qid,{})[metric]=float(value)
                scores=[quality(r["methods"][method]["ranked"],labels[r["qid"]]) for r in rows]
                for row,score in zip(rows,scores,strict=True):
                    for key,value in zip(("ndcg_cut_10","recall_10"),score,strict=True):
                        if abs(external[row["qid"]][key]-value)>0.000051:
                            raise RuntimeError(f"Metric mismatch: {directory.name}/{method}/{row['qid']}")
                deltas=np.array([x[0] for x in scores])-vectors
                boot=deltas[indices].mean(axis=1)
                results[method]={"ndcg@10":mean(x[0] for x in scores),"recall@10":mean(x[1] for x in scores),
                                 "p95_ms":float(np.percentile([r["methods"][method]["ms"] for r in rows],95)),
                                 "delta_ndcg_ci95":np.percentile(boot,[2.5,97.5]).tolist()}
        all_results[directory.name]={"queries":len(rows),"official_metric_parity":True,"methods":results}
    (args.results/"standard-metrics.json").write_text(json.dumps(all_results,indent=2)+"\n")
    print(json.dumps(all_results,indent=2))


if __name__=="__main__":
    main()
