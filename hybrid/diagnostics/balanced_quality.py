"""Offline ranking ablation on fixed 1.12 candidate windows. No new SDK defaults."""
import argparse
import fcntl
from pathlib import Path

import optimize_hybrid as opt
from budget_trial import split_queries
from hybrid_client import search, SearchOptions
from preserved_trial import configure
from sift_concurrency import settings, write_json
from standard_metrics import quality
import numpy as np
import psycopg

ROOT = Path(__file__).resolve().parents[1]
MODES = ('original', 'confidence', 'selective', 'both', 'full100')


def replay(hits):
    # Restrict decisions to scores available on the first 50 documents.
    rows = sorted(hits, key=lambda h: (h.vector_distance, h.doc_id))
    distance = np.array([h.vector_distance for h in rows])
    dense = 1.-distance
    span = np.ptp(dense)
    dense = (dense-dense.min())/span if span else np.ones_like(dense)
    text = np.array([h.bm25_score for h in rows])
    doc = np.array([h.doc_id for h in rows])

    def fuse(depth, weight):
        sparse = text.copy()
        sparse[depth:] = 0.
        peak = sparse.max()
        return (1.-weight)*dense + weight*sparse/peak if peak else dense

    def rank(scores):
        return np.lexsort((doc, distance, -scores))

    original = fuse(50, .3)
    order = rank(original)
    # Gap between the two highest scores estimates confidence on each side.
    # A bounded adjustment limits the effect of near-tied signals.
    lexical = np.sort(text[:50])
    gap = 1.-lexical[-2]/lexical[-1] if lexical[-1] else 0.
    w = .3 + float(np.clip(.25*(gap-(dense[0]-dense[1])), -.075, .075))
    # Spend at most 25 extra probes on uncertain cutoffs. Scores after rank 50
    # cannot influence routing. This is an experiment, not exact pruning.
    close = original[order[9]] - original[order[10]] <= .01
    viable = .7*dense[50] + .3 >= original[order[9]]
    depth = 75 if close and viable else 50
    actions = {'original': (50,.3), 'confidence': (50,w), 'selective': (depth,.3),
               'both': (depth,w), 'full100': (100,.3)}
    return {name: (doc[rank(fuse(k,weight))[:10]].tolist(), k)
            for name,(k,weight) in actions.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    lock = (ROOT/'baselines/runner.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    args.output.mkdir(parents=True, exist_ok=False)
    state = dict(status='running', datasets={})
    for name in opt.BENCHMARKS:
        ids,queries,labels,_ = opt.inputs(name)
        excluded = {d:i+1 for i,d in enumerate(ids)}
        db = 'vexdb_impact_'+name.replace('-','_')+'_20261203'
        rows = []
        with psycopg.connect(**settings(), dbname=db, autocommit=True) as c:
            configure(c)
            for qid,terms,vec in split_queries(queries)[1]:
                ref = search(c, vec, terms, exclude_doc_id=excluded.get(qid))
                hits = search(c, vec, terms, exclude_doc_id=excluded.get(qid),
                              options=SearchOptions(top_k=100,bm25_candidates=100))
                assert len(hits)==100
                result = replay(hits)
                assert result['original'][0]==[h.doc_id for h in ref], (name,qid)
                assert result['full100'][0]==[h.doc_id for h in hits[:10]]
                row = {'qid':qid}
                for mode,(ranking,depth) in result.items():
                    n,r = quality([ids[i-1] for i in ranking],labels[qid])
                    row[mode] = dict(ndcg=n,recall=r,depth=depth,ids=ranking)
                rows.append(row)
        write_json(args.output/(name+'.json'),rows)
        state['datasets'][name] = {
            mode:{k:float(np.mean([x[mode][k] for x in rows])) for k in ('ndcg','recall','depth')}
            for mode in MODES}
        print(name,len(rows),flush=True)
        write_json(args.output/'summary.json',state)
    state['macro'] = {m:{k:float(np.mean([v[m][k] for v in state['datasets'].values()]))
                       for k in ('ndcg','recall','depth')} for m in MODES}
    state['status'] = 'complete'
    write_json(args.output/'summary.json',state)
    print(state['macro'])


if __name__ == '__main__':
    main()
