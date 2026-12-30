"""Recalculate per-round and pooled gates from balanced_trial raw requests."""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np

METRICS = ('qps','p50','p95','p99')
METHODS = ('original','cached','balanced')


def compare(current, baseline):
    deltas = {k:100*(current[k]/baseline[k]-1) for k in METRICS}
    passed = (current['qps'] >= baseline['qps']*1.05
              and current['p95'] <= baseline['p95']*.95
              and current['p99'] <= baseline['p99'])
    return dict(changes_pct=deltas, passed=passed)


def summarize(folder):
    state = json.loads((folder/'summary.json').read_text())
    assert state['status']=='complete' and set(state['cleaned'])==set(state['quality'])
    arms = ('original','balanced') if state.get('pair') else METHODS
    bases = arms[:-1]
    groups = {}
    total = 0
    for run in state['runs']:
        raw = json.loads((folder/run['raw']).read_text())
        assert len(raw)==run['requests']
        total += len(raw)
        assert all(0 <= t and 0 < ms and t+ms/1000 <= run['wall']+1e-8
                   for _,_,t,ms in raw)
        lat = [row[3] for row in raw]
        assert np.allclose(np.percentile(lat,[50,95,99]), [run[k] for k in METRICS[1:]])
        group = groups.setdefault((run['dataset'],run['clients']), {})
        batch = group.setdefault(run['method'], [])
        assert run['repeat']==len(batch)
        batch.append((run,lat,Counter(row[1] for row in raw)))
    rows=[]
    for (name,clients),group in groups.items():
        assert set(group)==set(arms)
        if not state['seconds']:
            for r in range(len(arms)):
                assert all(group[m][r][2]==group['original'][r][2] for m in arms)
        methods={}
        for method in arms:
            runs=group[method]
            assert len(runs)==len(arms)
            delays=[v for _,lat,_ in runs for v in lat]
            samples=[waits for run,_,_ in runs for _,waits in run['samples']]
            waits=Counter()
            for obs in samples:
                waits.update(obs)
            wall=sum(run['wall'] for run,_,_ in runs)
            methods[method]=dict(qps=len(delays)/wall, requests=len(delays), wall=wall,
                **dict(zip(METRICS[1:],np.percentile(delays,[50,95,99]).tolist())),
                over_50_ms=sum(x>50 for x in delays), sampled_waits=dict(waits),
                rounds=[{k:run[k] for k in METRICS} for run,_,_ in runs])
        checks={}
        for base in bases:
            checks[base]=compare(methods['balanced'],methods[base])
            checks[base]['rounds_passed']=sum(
                compare(a,b)['passed'] for a,b in zip(methods['balanced']['rounds'],methods[base]['rounds']))
        rows.append(dict(dataset=name,clients=clients,methods=methods,comparisons=checks))
    report=dict(version=state['version'],seconds=state['seconds'],requests=total,
                quality=state['quality'],rows=rows)
    for base in bases:
        comparisons=[row['comparisons'][base] for row in rows]
        report[base]=dict(passed=sum(x['passed'] for x in comparisons),
            median_change_pct={k:float(np.median([x['changes_pct'][k] for x in comparisons]))
                               for k in METRICS})
    print(folder,total,{k:report[k] for k in bases})
    (folder/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    for name in sys.argv[1:]:
        summarize(Path(name))
