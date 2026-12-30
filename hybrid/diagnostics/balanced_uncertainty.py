"""Paired query resampling within each observed domain. No timing inference."""
import json
from pathlib import Path
import sys
import numpy as np


def evaluate(folder, rounds=10000):
    summary = json.loads((folder/'summary.json').read_text())
    assert summary['status']=='complete'
    rng = np.random.default_rng(20261213)
    methods = [m for m in summary['macro'] if m!='original']
    metrics = ['recall','ndcg']
    changes = np.zeros((rounds,len(methods),len(metrics)))
    signs = np.zeros((len(methods),len(metrics),2), dtype=int)
    count = 0
    for domain in sorted(summary['datasets']):
        rows = json.loads((folder/(domain+'.json')).read_text())
        count += len(rows)
        deltas = np.array([[[r[m][k]-r['original'][k] for k in metrics]
                            for m in methods] for r in rows])
        signs[...,0] += (deltas>1e-10).sum(axis=0)
        signs[...,1] += (deltas< -1e-10).sum(axis=0)
        for start in range(0,rounds,250):
            idx = rng.integers(len(rows),size=(min(rounds-start,250),len(rows)))
            changes[start:start+len(idx)] += deltas[idx].mean(axis=1)
    changes /= len(summary['datasets'])
    output = {'queries':count,'rounds':rounds,'seed':20261213,'methods':{}}
    for i,m in enumerate(methods):
        output['methods'][m] = {
            k:dict(delta=summary['macro'][m][k]-summary['macro']['original'][k],
                   interval=np.percentile(changes[:,i,j],[2.5,97.5]).tolist(),
                   wins=int(signs[i,j,0]), losses=int(signs[i,j,1]))
            for j,k in enumerate(metrics)}
    (folder/'uncertainty.json').write_text(json.dumps(output,indent=2)+'\n')
    return output


if __name__=='__main__':
    print(evaluate(Path(sys.argv[1])))
