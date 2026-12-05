"""Launch the selected BGE128 diagnostic profile in the background."""
import argparse,json,os
from pathlib import Path
import subprocess,sys
HERE=Path(__file__).resolve().parent
profile=json.loads((HERE.parent/'embedding-profile.json').read_text())
p=argparse.ArgumentParser()
p.add_argument('--datasets',nargs='+',default=['fiqa','scidocs','trec-covid','quora'])
p.add_argument('--arms',nargs='+',default=[profile['name']])
p.add_argument('--output',type=Path,default=HERE/'results/diagnostic-bge128-v1')
a=p.parse_args();env=os.environ.copy()
env.update({'VEXDB_DIAGNOSTIC_OUTPUT':str(a.output.resolve()),'VEXDB_DIAGNOSTIC_ARMS':' '.join(a.arms),'VEXDB_DIAGNOSTIC_DATASETS':' '.join(a.datasets)})
log=(HERE/'logs/bge128-queue.log').open('a')
process=subprocess.Popen([sys.executable,str(HERE/'run_queue.py')],cwd=HERE.parent,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(process.pid)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('BGE128 diagnostics queue PID',process.pid)
