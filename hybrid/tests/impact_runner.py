"""Regress cross-dataset output paths and failure checkpointing, without SQL."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'diagnostics'),str(ROOT/'benchmarks'),str(ROOT)]
import numpy as np
import impact_trial as trial


def main():
    with TemporaryDirectory() as tmp:
        out=Path(tmp);state={'status':'running','stage':'test','profiles':{},'inventory':{},'runs':[],'loads':[]}
        def fake(cfg,db,mode,queries,ids,labels,clients,repeat,target,minimum,**kwargs):
            stem=f'{mode}-clients{clients}-repeat{repeat}'
            np.savez_compressed(target/(stem+'.npz'),latency_ms=[1.,2.])
            return dict(mode=mode,clients=clients,repeat=repeat,requests=2,wall_seconds=.003,
                        qps=666.,p95_ms=2.,**{'ndcg@10':.5,'recall@10':.2})
        with patch.object(trial.common.bench,'measure',fake):
            for name in ('nfcorpus','miracl-100k'):
                state['profiles'][name]={}
                row=trial.measure_dataset({},'testdb',name,[],[],{},1,0,out,'native100',None,None)
                state['runs'].append(row);trial.report(out,state)
                assert (out/name/'native100-clients1-repeat0.npz').exists()
        assert len(json.loads((out/'summary.json').read_text())['aggregates'])==2
        with patch.object(trial,'aggregate',side_effect=RuntimeError('intentional report failure')):
            trial.record_failure(out,state,ValueError('original benchmark error'))
        saved=json.loads((out/'summary.json').read_text())
        assert saved['status']=='failed' and 'original benchmark error' in saved['error']
        assert 'intentional report failure' in saved['report_error'] and len(saved['runs'])==2
    print(json.dumps({'status':'passed','checks':['dataset-specific measurement output','aggregation after each dataset','failed state persists despite report failure']}))


if __name__=='__main__':main()
