"""Integration checks kept separate from the diagnostic implementation and plugin."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'benchmarks'))
import numpy as np
from retrieval import BM25,top,rrf,recall,oracle
from standard_metrics import quality


def mathematical_checks():
    corpus=[['alpha','alpha','beta'],['alpha'],['gamma']]
    actual=BM25(corpus).score(['alpha','alpha'])
    avg=5/3;idf=np.log(1+(3-2+.5)/(2+.5))
    expected=np.array([idf*2*2.2/(2+1.2*(.25+.75*3/avg)),idf*2.2/(1+1.2*(.25+.75/avg)),0])
    np.testing.assert_allclose(actual,expected,rtol=1e-12)
    assert top(np.array([1.,1.,2.]),['a','b','c'],'c')==['a','b']
    owners=np.array([0,0,1]);scores=np.array([.2,.9,.6]);docs=np.full(2,-np.inf);np.maximum.at(docs,owners,scores)
    assert top(docs,['a','b'],'q')==['a','b']
    before=['a','b','c'];after=['c','b','a'];judged={'a':1,'c':2,'x':1}
    assert recall(before,judged,100)==recall(after,judged,100)
    assert quality(before,judged)[0]<=oracle(before,judged)['oracle_ndcg@10']
    # Exercise actual TREC serialization and official metric checks at10/50/100.
    from run_diagnostics import audit,ARMS,metrics
    methods={'vector':metrics(before,judged),'rrf50':metrics(before,judged),'rrf100':metrics(before,judged),'rerank':metrics(after,judged)}
    rows={arm:[{'qid':'q','dense_top100':before,'rrf50_top100':before,'rrf100_top100':before,'reranked_top100':after,'metrics':methods}] for arm in ARMS}
    with tempfile.TemporaryDirectory() as temp:assert audit(rows,{'q':judged},Path(temp))['official_trec_eval_verified']
    print('BM25, chunk aggregation, fixed-pool membership and official trec_eval10/50/100: passed',flush=True)


def model_checks():
    from models import Encoder,Reranker
    query='What is the capital of France?';docs=['Paris is the capital city of France.','Bananas are yellow tropical fruit.']
    for name,dim in [('minilm',384),('bge',768)]:
        encoder=Encoder(name)
        values=encoder.encode(docs,128);q=encoder.encode([query],128,query=True)
        assert values.shape==(2,dim) and q.shape==(1,dim)
        np.testing.assert_allclose(np.linalg.norm(values,axis=1),1,atol=1e-5)
        scores=(values@q[0]).tolist();assert scores[0]>scores[1],scores
        if name=='minilm':
            ids=encoder.document_ids(docs)
            assert encoder.tokenizer(docs[0])['input_ids']==[encoder.tokenizer.cls_token_id,*ids[0],encoder.tokenizer.sep_token_id]
            chunks,owners=encoder.encode_chunks(ids,window=8,overlap=2,batch_size=2)
            assert chunks.shape[1]==dim and set(owners.tolist())=={0,1}
            assert np.isfinite(chunks).all()
            np.testing.assert_allclose(np.linalg.norm(chunks,axis=1),1,atol=1e-5)
            print('Chunk special tokens, padding, attention mask, mapping and forward: passed',flush=True)
        encoder.close();print(name,'model/pooling/query instruction:',scores,flush=True)
    reranker=Reranker();scores=reranker.score(query,docs);assert scores[0]>scores[1],scores
    reranker.close();print('reranker model/label direction:',scores,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--models',action='store_true');args=p.parse_args()
    mathematical_checks()
    if args.models:model_checks()
