"""Launch the serial benchmark detached; no periodic assistant polling required."""
from pathlib import Path
import os
import subprocess
import sys

here=Path(__file__).resolve().parent
root=here.parent
out=here/'results/shared-rrf-v1'
out.mkdir(parents=True,exist_ok=True)
log=(here/'logs/shared-rrf-v1.log').open('a')
args=[str(root/'benchmarks/.venv/bin/python'),str(here/'run_benchmark.py'),'--output',str(out)]
proc=subprocess.Popen(args,cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(proc.pid)],cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
subprocess.Popen([sys.executable,str(here/'report_results.py'),'--output',str(out),'--follow-pid',str(proc.pid)],cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(out/'launcher.pid').write_text(str(proc.pid)+'\n')
print(f'PID {proc.pid}; log {here}/logs/shared-rrf-v1.log')
