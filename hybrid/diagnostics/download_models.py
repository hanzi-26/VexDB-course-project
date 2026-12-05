"""Download pinned public model files into this directory, without executing Hub code."""
import hashlib
import fcntl
import json
from pathlib import Path
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo
import requests

HERE=Path(__file__).resolve().parent
SPECS={'bge':{'repo':'BAAI/bge-base-en-v1.5','revision':'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a'},'reranker':{'repo':'cross-encoder/ms-marco-MiniLM-L6-v2','revision':'233902d25c440f23af6f7d6e94d2946bac0bee0a'}}


def download():
    download_lock=(HERE/'.download.lock').open('a')
    fcntl.flock(download_lock,fcntl.LOCK_EX)
    lock=HERE/'models.lock.json'
    models=json.loads(lock.read_text()) if lock.exists() else SPECS
    session=requests.Session();session.trust_env=True
    for name,spec in models.items():
        revision=spec.get('revision','main')
        response=session.get(f"https://huggingface.co/api/models/{spec['repo']}/revision/{revision}?blobs=true",timeout=60)
        response.raise_for_status();info=response.json();spec['revision']=info['sha']
        files={f['rfilename']:f for f in info['siblings']}
        weight='model.safetensors' if 'model.safetensors' in files else 'pytorch_model.bin'
        wanted=[weight]+[n for n in ('config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt','README.md','LICENSE') if n in files]
        target=HERE/'models'/name;target.mkdir(parents=True,exist_ok=True)
        spec['files']=spec.get('files',{})
        lock.write_text(json.dumps(models,indent=2)+'\n')
        for filename in wanted:
            dest=target/filename;meta=files[filename];expected=meta.get('lfs',{}).get('sha256')
            if not dest.exists():
                partial=dest.with_suffix(dest.suffix+'.part')
                subprocess.run(['curl','-fL','--retry','4','--retry-delay','3','--connect-timeout','20',
                    '--max-time','1800','--continue-at','-','--limit-rate','8M','-o',str(partial),
                    f"https://hf-mirror.com/{spec['repo']}/resolve/{spec['revision']}/{filename}"],check=True)
                partial.replace(dest)
            with dest.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
            if expected and actual!=expected:raise ValueError(f'SHA256 mismatch {name}/{filename}')
            spec['files'][filename]={'download_base':'https://hf-mirror.com','official_revision':spec['revision'],'bytes':dest.stat().st_size,'sha256':actual,'hub_lfs_sha256':expected}
            lock.write_text(json.dumps(models,indent=2)+'\n')
        print(name,'downloaded',spec['revision'],sum(x['bytes'] for x in spec['files'].values()),flush=True)
    (HERE/'models.ready.json').write_text(json.dumps({'time':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'models':models},indent=2)+'\n')
    return models

if __name__=='__main__':download()
