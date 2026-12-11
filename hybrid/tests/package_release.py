"""Offline wheel build, clean-environment upgrade/rollback and installed API QA."""
import hashlib,json,os,subprocess,sys,sysconfig,tempfile,venv,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'release-artifacts/0.2.0rc1';OUT.mkdir(parents=True,exist_ok=True)
state={'status':'running','version':'0.2.0rc1','target':'PG18/Linux ARM64 opt-in client','python':sys.version,'checks':[]}

def save():(OUT/'package-evidence.json').write_text(json.dumps(state,indent=2)+'\n')
def run(args,**kwargs):
    r=subprocess.run(args,capture_output=True,text=True,check=True,**kwargs)
    with (OUT/'build-and-validation.log').open('a') as f:f.write(r.stdout+r.stderr)
    return r.stdout

save()
try:
    run([sys.executable,'-m','build','--no-isolation','--wheel','--outdir',str(ROOT/'dist')],cwd=ROOT)
    wheel=ROOT/'dist/vexdb_hybrid_client-0.2.0rc1-py3-none-any.whl';old=ROOT/'dist/vexdb_hybrid_client-0.1.0-py3-none-any.whl'
    with zipfile.ZipFile(wheel) as z:
        files=z.namelist();assert 'hybrid_client/sql/server_exact_install.sql' in files
        assert not any('models/' in f or f.endswith('.env') for f in files)
        assert any('LICENSE' in f for f in files)
    state['checks'].append('wheel contains SQL/license and excludes model/credentials')
    with tempfile.TemporaryDirectory(prefix='vexdb-release-',dir='/private/tmp') as temp:
        env=Path(temp)/'env';venv.EnvBuilder(with_pip=True,system_site_packages=True).create(env);python=env/'bin/python'
        def pip(w):run([str(python),'-I','-m','pip','install','--no-deps','--no-index','--upgrade',str(w)],cwd=temp)
        pip(old);pip(wheel)
        check="import hybrid_client,hybrid_client.server_exact,sys; assert hybrid_client.__version__=='0.2.0rc1'; assert 'torch' not in sys.modules and 'numpy' not in sys.modules; print(hybrid_client.__file__); assert hybrid_client.__file__.startswith("+repr(str(env))+")"
        run([str(python),'-I','-c',check],cwd=temp)
        state['checks'].append('clean venv 0.1.0 to 0.2.0rc1 upgrade and lightweight import')
        pip(old)
        run([str(python),'-I','-c',"import hybrid_client,importlib.util; assert importlib.util.find_spec('hybrid_client.server_exact') is None"],cwd=temp)
        state['checks'].append('rollback to 0.1.0 removes new modules')
        pip(wheel)
        code="import hybrid_client,hybrid_client.server_exact,site,runpy; assert hybrid_client.__file__.startswith("+repr(str(env))+");site.addsitedir("+repr(sysconfig.get_paths()['purelib'])+");runpy.run_path("+repr(str(ROOT/'tests/server_exact_api.py'))+",run_name='__main__')"
        run([str(python),'-I','-c',code],cwd=temp)
        state['checks'].append('installed wheel API, RLS, atomic installation and uninstall integration')
    state.update(status='passed',wheel=str(wheel),wheel_bytes=wheel.stat().st_size,sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'hybrid_client').rglob('*') if p.is_file() and '__pycache__' not in p.parts},release_approved=False)
    (OUT/'SHA256SUMS').write_text(state['sha256']+'  '+wheel.name+'\n');save();print(json.dumps(state))
except BaseException as exc:
    state.update(status='failed',error=repr(exc));save();raise
