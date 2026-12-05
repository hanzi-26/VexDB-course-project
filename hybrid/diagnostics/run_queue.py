"""Wait for competing benchmarks, repair missing groups, then run diagnostics serially."""
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=Path(os.environ.get('VEXDB_DIAGNOSTIC_OUTPUT',str(HERE/'results/diagnostic-bge128-v1')));OUT.mkdir(parents=True,exist_ok=True)
BASE=ROOT/'baselines/results/shared-rrf-v1'
PYTHON=ROOT/'benchmarks/.venv/bin/python'
CHILD=None
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'


def state(stage,**fields):
    row={'time':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'stage':stage,**fields}
    with (OUT/'queue-status.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    (OUT/'queue-current.json').write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n')
    print(row,flush=True)


def run(script,args=()):
    global CHILD
    CHILD=subprocess.Popen([str(PYTHON),str(script),*map(str,args)],cwd=ROOT)
    code=CHILD.wait();CHILD=None
    if code:raise RuntimeError(f'{script.name} exited {code}')


def terminate(signum,frame):
    if CHILD is not None:
        CHILD.terminate()
        try:CHILD.wait(timeout=30)
        except subprocess.TimeoutExpired:pass
    raise KeyboardInterrupt


def main():
    own=(HERE/'queue.lock').open('w');fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (OUT/'queue.pid').write_text(str(os.getpid())+'\n')
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,terminate)
    shared=(ROOT/'baselines/runner.lock').open('a')
    state('queued_waiting_for_cross_engine_benchmark')
    fcntl.flock(shared,fcntl.LOCK_EX);fcntl.flock(shared,fcntl.LOCK_UN)
    sys.path.insert(0,str(ROOT/'baselines'))
    from run_benchmark import ENGINES,BENCHMARKS,suspend_previous
    missing=[(e,d) for e in ENGINES for d in BENCHMARKS if not (BASE/e/d/'summary.json').exists()]
    if missing:
        state('repairing_incomplete_baselines',groups=missing)
        run(ROOT/'baselines/run_benchmark.py',['--output',BASE])
        run(ROOT/'baselines/report_results.py',['--output',BASE])
        remaining=[(e,d) for e in ENGINES for d in BENCHMARKS if not (BASE/e/d/'summary.json').exists()]
        state('baseline_retry_finished',remaining=remaining)
    fcntl.flock(shared,fcntl.LOCK_EX)
    try:
        with suspend_previous(OUT):
            # Download subprocess may already be active; serialize with it before checking readiness.
            if not (HERE/'models.ready.json').exists():
                download_pid=HERE/'download.pid'
                if download_pid.exists():
                    pid=int(download_pid.read_text())
                    for _ in range(240):
                        try:os.kill(pid,0)
                        except ProcessLookupError:break
                        if (HERE/'models.ready.json').exists():break
                        time.sleep(5)
            if not (HERE/'models.ready.json').exists():
                state('downloading_models');run(HERE/'download_models.py')
            state('validating_models_and_metrics');run(HERE/'validate.py',['--models'])
            state('running_diagnostics');run(HERE/'run_diagnostics.py',['--output',OUT,'--arms',*os.environ.get('VEXDB_DIAGNOSTIC_ARMS','bge128').split(),'--datasets',*os.environ.get('VEXDB_DIAGNOSTIC_DATASETS','nfcorpus arguana fiqa scidocs trec-covid quora').split()])
        state('complete')
    finally:
        fcntl.flock(shared,fcntl.LOCK_UN)

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        state('stopped' if isinstance(exc,KeyboardInterrupt) else 'failed',error=str(exc));traceback.print_exc();raise
