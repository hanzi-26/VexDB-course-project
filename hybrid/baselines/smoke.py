"""Small integration check, excluded from all reported quality/latency measurements."""
import argparse
import json
from pathlib import Path
import time
import traceback
import numpy as np
from adapters import create

p=argparse.ArgumentParser();p.add_argument('engines',nargs='+');args=p.parse_args()
rng=np.random.default_rng(42)
v=rng.normal(size=(80,384)).astype('float32');v/=np.linalg.norm(v,axis=1,keepdims=True)
docs=[{'title':'check','text':f'database retrieval alpha {i}'} for i in range(80)]
tokens=[['database','retrieval','alpha' if i%2==0 else 'beta',str(i)] for i in range(80)]
for name in args.engines:
 print(name,'begin',flush=True)
 a=create(name)
 try:
  a.prepare('smoke',docs,v,tokens)
  b=a.search('bm25',['alpha','database'],v[0]);d=a.search('vector',['alpha'],v[0])
  assert b and d and d[0]==0,(b[:5],d[:5])
  print(name,'OK',b[:5],d[:5],flush=True)
 except Exception:
  traceback.print_exc()
 finally:
  try:a.cleanup()
  except Exception: traceback.print_exc()
