"""Official Python containers, installed wheel and live PG18/ARM64 integration."""
import subprocess,json,sys,hashlib,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent;out=ROOT/'release-artifacts/0.2.0rc1/python-matrix';out.mkdir(parents=True,exist_ok=True)
state={'status':'running','versions':{},'wheel_sha256':hashlib.sha256((ROOT/'dist/vexdb_hybrid_client-0.2.0rc1-py3-none-any.whl').read_bytes()).hexdigest()}
def save():(out/'summary.json').write_text(json.dumps(state,indent=2)+'\n')
save()
try:
 for version in ('3.10','3.11','3.12','3.13','3.14'):
  image=os.environ.get('VEXDB_PYTHON_REGISTRY','python')+':'+version+'-slim';print('matrix',version,flush=True)
  pull=subprocess.run(['docker','pull',image],capture_output=True,text=True,check=True,timeout=120)
  digest=subprocess.run(['docker','image','inspect',image,'--format','{{json .RepoDigests}}'],capture_output=True,text=True,check=True).stdout.strip()
  command=['docker','run','--rm','--network','container:vexdb-hybrid-pg18','--env-file',str(ROOT/'.vexdb-pg18.env'),'-v',str(ROOT/'dist')+':/wheels:ro','-v',str(ROOT/'tests/matrix_api.py')+':/matrix_api.py:ro',image,'sh','-c','pip install --no-cache-dir /wheels/vexdb_hybrid_client-0.2.0rc1-py3-none-any.whl && python /matrix_api.py']
  result=subprocess.run(command,capture_output=True,text=True,timeout=180)
  (out/(version+'.log')).write_text(result.stdout+result.stderr)
  result.check_returncode();lines=[x for x in result.stdout.splitlines() if x.startswith('{')];row=json.loads(lines[-1]);assert row['status']=='passed'
  state['versions'][version]={**row,'image_digest':digest};save()
 state['status']='passed';save()
except BaseException as e:state.update(status='failed',error=repr(e));save();raise
