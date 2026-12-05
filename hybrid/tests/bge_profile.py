"""Integration check for the selected embedding client and single-arm diagnostic path."""
from pathlib import Path
import sys,tempfile

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'diagnostics'))
from hybrid_client import BGEEncoder
import run_diagnostics as d
import numpy as np

d.ARMS=('bge128',)
docs=[{'docid':'d1','title':'Paris','text':'Paris is the capital of France.'},
      {'docid':'d2','title':'Bananas','text':'Bananas are yellow tropical fruit.'}]
queries=[('q1','What is the capital of France?')];labels={'q1':{'d1':2}}
client=BGEEncoder();v=np.asarray(client.encode_documents([x['title']+'\n'+x['text'] for x in docs]));q=np.asarray(client.encode_queries([queries[0][1]]))
assert v.shape==(2,768) and q.shape==(1,768)
np.testing.assert_allclose(np.linalg.norm(v,axis=1),1,atol=1e-5)
assert float(v[0]@q[0])>float(v[1]@q[0])
del client
import gc,torch;gc.collect();torch.mps.empty_cache()
with tempfile.TemporaryDirectory() as name:
 out=Path(name);vectors,qvectors,enc=d.build_vectors('profile-check',docs,queries,{},out,{})
 np.testing.assert_allclose(np.load(vectors['bge128'][0]),v,atol=1e-5)
 d.retrieve(docs,queries,labels,vectors,qvectors,out)
 d.candidate_summary(out)
 rows=d.rerank(docs,queries,labels,out)
 audited=d.audit(rows,labels,out)
 d.summarize(rows,out,enc,audited,{})
 assert (out/'summary.json').exists()
print('BGE128 client, query prefix, unit vectors, single-arm retrieval/rerank/report and trec_eval: passed')
