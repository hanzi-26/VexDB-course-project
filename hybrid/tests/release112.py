"""Isolated local1.12 release verification; does not upgrade existing databases."""
from pathlib import Path
import fcntl
import json
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'diagnostics'),str(ROOT/'benchmarks')]
from readiness_gaps import lifecycle
from sift_concurrency import write_json,now

out=ROOT/'diagnostics/results/release112-validation'
out.mkdir(parents=True,exist_ok=True)
lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
state={'status':'running','started':now(),'local_version':'1.12','scope':'PG18 Linux ARM64; original native library'}
write_json(out/'summary.json',state)
try:
    cases=lifecycle(out/'lifecycle',image_override='vexdb-lite-course:hybrid-1.12',target_version='1.12',api_validation=True)
    state.update(status='complete' if all(c['passed'] for c in cases) else 'failed',cases=cases,finished=now())
    write_json(out/'summary.json',state)
    print(json.dumps(state))
    if state['status']!='complete':raise RuntimeError('Release recovery validation failed')
except BaseException as exc:
    state.update(status='failed',error=str(exc));write_json(out/'summary.json',state);raise
