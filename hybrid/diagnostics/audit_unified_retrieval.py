"""Audit query coverage, stable rankings, source hashes and comparison metrics."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import numpy as np
from sift_concurrency import write_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path);args=parser.parse_args();out=args.output
    s=json.loads((out/'summary.json').read_text());assert s['status']=='complete'
    assert len(s['runs'])==s['planned_runs']==216
    for f,h in s['source_sha256'].items():assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h,f
    seen={};requests=0
    for run in s['runs']:
        rows=json.loads((out/run['raw_file']).read_text());requests+=len(rows)
        expected=set(s['datasets'][run['dataset']]['qids']);assert len(rows)==len(expected)
        assert {r['qid'] for r in rows}==expected
        for r in rows:
            key=(run['dataset'],run['mode'],r['qid'])
            if key in seen:assert r['ids']==seen[key]['ids'],key
            else:seen[key]=r
    old=json.loads((ROOT/'diagnostics/results/preserved-20261206-v2/audited-results.json').read_text())
    deltas=[]
    for r in s['aggregates']:
        assert r['rounds']==3
        assert r['requests']==r['queries']*3
        reference={'embedding100':'native100','exact_bm25':'exact_bm25','previous_impact':'previous_fast','optimized_hybrid':'selected'}.get(r['mode'])
        if reference:
            ref=old[r['dataset']]['quality'][reference]
            diff=np.array([r['ndcg@10'],r['recall@10']])-ref
            deltas.append({'dataset':r['dataset'],'mode':r['mode'],'clients':r['clients'],'delta_from_prior_quality':diff.tolist()})
            if r['mode']=='optimized_hybrid':assert np.max(np.abs(diff))<1e-12,'Batch execution changed frozen selected quality'
    # Separately compute per-domain changes versus the actual old product path.
    comparisons=[]
    for name in s['datasets']:
        for clients in (1,16):
            rows={r['mode']:r for r in s['aggregates'] if r['dataset']==name and r['clients']==clients}
            old_row,new=rows['original_hybrid'],rows['optimized_hybrid']
            comparisons.append({'dataset':name,'clients':clients,
                'ndcg_delta':new['ndcg@10']-old_row['ndcg@10'],'recall_delta':new['recall@10']-old_row['recall@10'],
                'qps_ratio':new['qps']/old_row['qps'],'p95_ratio':new['p95_ms']/old_row['p95_ms']})
    result={'status':'passed','groups':len(s['runs']),'timed_requests':requests,'unique_dataset_mode_queries':len(seen),
        'checks':['source hashes','complete held-out query cycles','all rounds complete','same-query ranking stable across rounds and client counts','optimized quality equals previously frozen quality'],
        'quality_deltas_from_prior':deltas,'optimized_vs_original_hybrid':comparisons}
    write_json(out/'audit.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('quality_deltas_from_prior','optimized_vs_original_hybrid')},ensure_ascii=False))


if __name__=='__main__':main()
