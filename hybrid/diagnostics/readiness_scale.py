"""Prepare authentic Quora100k with frozen BGE128; no synthetic replication."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import numpy as np
import psycopg
from psycopg import sql
from beir_benchmark import load_dataset,tokenize
from sift_concurrency import settings,event,write_json
from evaluate import import_documents
import optimize_hybrid as opt
import compare_hybrid_throughput as bench


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    out=p.parse_args().output.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'context.json').exists():return
    if shutil.disk_usage(ROOT).free<20*1024**3:raise RuntimeError('Insufficient disk headroom for scale preparation')
    docs,queries,labels,meta=load_dataset('quora',100000,300)
    assert len(docs)==100000 and len({d['docid'] for d in docs})==100000
    profile=json.loads((ROOT/'embedding-profile.json').read_text())
    write_json(out/'manifest.json',{'source':meta,'documents':len(docs),'unique_queries':len(queries),
        'embedding_profile':profile,'scope':'authentic fixed 100k subset; same selected300 queries; no document replication'})
    path=out/'documents.npy';progress=out/'encoding-progress.json'
    if not path.exists():
        from models import Encoder
        old_docs,old_queries,_,_=load_dataset('quora',20000,300)
        if queries!=old_queries:raise ValueError('Query order changed')
        old={d['docid']:i for i,d in enumerate(old_docs)}
        previous=np.load(ROOT/'diagnostics/results/diagnostic-bge128-v1/quora/vectors/bge128.npy',mmap_mode='r')
        partial=out/'documents.part.npy'
        start=json.loads(progress.read_text())['rows'] if progress.exists() else 0
        values=np.lib.format.open_memmap(partial,mode='r+' if start else 'w+',dtype=np.float32,shape=(len(docs),768))
        encoder=Encoder('bge')
        # Check cached and newly encoded vectors use the same text/model recipe.
        sample=old_docs[:16];fresh=encoder.encode([d['title']+'\n'+d['text'] for d in sample],128)
        cos=np.einsum('ij,ij->i',fresh,previous[:16])
        if float(cos.min())<.999:raise ValueError('Cached BGE vectors incompatible with encoder')
        write_json(out/'encoder-audit.json',{'device':encoder.device,'cached_sample_min_cosine':float(cos.min())})
        for offset in range(start,len(docs),128):
            block=docs[offset:offset+128];missing=[];positions=[]
            for j,d in enumerate(block):
                if d['docid'] in old:values[offset+j]=previous[old[d['docid']]]
                else:missing.append(d['title']+'\n'+d['text']);positions.append(offset+j)
            if missing:
                encoded=encoder.encode(missing,128)
                if not np.isfinite(encoded).all():raise ValueError('Invalid generated embedding')
                values[positions]=encoded
            values.flush();write_json(progress,{'rows':offset+len(block),'total':len(docs)})
            if offset%2048==0:event(out,stage='encoding',completed=offset+len(block),total=len(docs),device=encoder.device)
        del values;encoder.close();partial.replace(path)
    vectors=np.load(path,mmap_mode='r')
    if vectors.shape!=(100000,768) or not np.isfinite(vectors).all():raise ValueError('Invalid scale embedding cache')
    config=settings();db='vexdb_admit_quora100k_20261202'
    with psycopg.connect(**config,dbname='postgres',autocommit=True) as c:
        if not c.execute('SELECT 1 FROM pg_database WHERE datname=%s',(db,)).fetchone():
            c.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(db)))
    with path.open('rb') as f:vector_hash=hashlib.file_digest(f,'sha256').hexdigest()
    fingerprint=hashlib.sha256(json.dumps([meta,profile,vector_hash],sort_keys=True).encode()).hexdigest()
    event(out,stage='importing',database=db,documents=len(docs))
    with psycopg.connect(**config,dbname=db) as c:
        c.execute("SET maintenance_work_mem='2GB'");c.execute('SET max_parallel_maintenance_workers=0')
        import_documents(c,docs,vectors,fingerprint,tokenize=tokenize)
    ids=[d['docid'] for d in docs]
    qvectors=np.load(ROOT/'diagnostics/results/diagnostic-bge128-v1/quora/vectors/bge-queries128.npy',mmap_mode='r')
    prepared=[(qid,sorted(set(tokenize(text))),json.dumps(v.tolist())) for (qid,text),v in zip(queries,qvectors,strict=True)]
    from readiness_background import executor,audit
    check=audit(config,db,len(docs));write_json(out/'stats-audit.json',check)
    if not check['passed']:raise RuntimeError('Scale corpus statistics failed audit')
    execute=executor(ids);runs=[]
    for rep in range(3):
        for clients in ((1,16) if rep%2==0 else (16,1)):
            modes=('native_minimal','our_hybrid','sql100','sql50','sql20');offset=(rep+(clients==16))%5
            for mode in modes[offset:]+modes[:offset]:
                event(out,stage='scale_measuring',mode=mode,clients=clients,repeat=rep)
                r=bench.measure(config,db,mode,prepared,ids,labels,clients,rep,out,2048,call_fn=execute)
                runs.append(r);write_json(out/'quality-throughput.json',{'runs':runs,'scope':'100k real Quora subset; retrieval-only timings'})
    write_json(out/'context.json',{'database':db,'ids':ids,'prepared':prepared,'embedding_sha256':vector_hash,
        'documents':len(docs),'source':meta,'complete':True})
    event(out,stage='complete',database=db,documents=len(docs))


if __name__=='__main__':main()
