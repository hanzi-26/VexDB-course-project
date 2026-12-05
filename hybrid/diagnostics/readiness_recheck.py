"""Queue one sleep-monitored rerun after the main readiness suite releases its lock."""
import argparse
import fcntl
import json
import os
from pathlib import Path
from time import time,perf_counter
import readiness_background as suite
from sift_concurrency import ROOT,settings,write_json,now


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    out=p.parse_args().output.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Use fresh output directory')
    state={'status':'waiting_for_main_suite','started':now(),'pid':os.getpid(),
        'reason':'Previous Quora20k sql20 30min test overlapped confirmed clamshell sleep; results not suitable for uninterrupted-soak claim.'}
    write_json(out/'summary.json',state)
    lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    try:
        config=settings();ids,prepared,labels,meta=suite.opt.inputs('quora')
        db='vexdb_admit_quora20k_recheck_20261202'
        suite.clone(config,'vexdb_bge_score_quora',db)
        state['status']='running';write_json(out/'summary.json',state)
        wall=time();mono=perf_counter()
        row=suite.load(config,db,'quora20k','sql20',ids,prepared,out,200,1800,'soak_recheck')
        clock_gap=(time()-wall)-(perf_counter()-mono)
        state.update(status='complete',finished=now(),result=row,
            wall_minus_monotonic_seconds=clock_gap,
            clock_contamination_detected=abs(clock_gap)>2,
            interpretation='Clock divergence flags sleep or wall-clock adjustment; no uninterrupted-soak conclusion when flagged.')
        write_json(out/'summary.json',state)
    except BaseException as exc:
        state.update(status='failed',error=str(exc));write_json(out/'summary.json',state);raise


if __name__=='__main__':main()
