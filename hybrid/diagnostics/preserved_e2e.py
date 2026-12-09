"""Small, separately labelled real-encoding latency profile (not a QPS test)."""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import argparse
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import numpy as np
import psycopg
import torch
from hybrid_client.embedding import BGEEncoder
from hybrid_client.preserved import PreservedOptions
from hybrid_client.preserved_optimized import search_preserved_optimized
from preserved_trial import configure,call
from beir_benchmark import load_dataset,tokenize
from sift_concurrency import settings,write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--quality',type=Path,required=True);p.add_argument('--execution',type=Path,required=True);args=p.parse_args()
    state=json.loads((args.quality/'summary.json').read_text());assert state['status']=='complete'
    execution=json.loads((args.execution/'summary.json').read_text());assert execution['status']=='complete'
    lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    encoder=BGEEncoder(device='cpu');encoder.encode_queries(['warmup query'])
    result={'status':'running','device':'cpu','torch_threads':1,'profile':encoder.profile,
        'protocol':'six fixed held-out queries per domain, three repeats, rotated native/optimized hybrid order; model loaded/warmed outside timer; fresh query encoding per request; no concurrency/QPS claim','datasets':{}}
    out=args.execution/'e2e-latency.json';write_json(out,result)
    for name,profile in state['profiles'].items():
        docs,queries,_,_=load_dataset(name,20000,300);texts=dict(queries);excluded={d['docid']:i+1 for i,d in enumerate(docs)}
        qids=profile['evaluation_qids'][:6];opts=PreservedOptions(**profile['options']);raw=[]
        with psycopg.connect(**settings(),dbname='vexdb_impact_'+name.replace('-','_')+'_20261203',autocommit=True) as c:
            configure(c)
            for repeat in range(3):
                for i,qid in enumerate(qids):
                    modes=('native100','optimized_hybrid') if (i+repeat)%2==0 else ('optimized_hybrid','native100')
                    for mode in modes:
                        start=perf_counter();terms=sorted(set(tokenize(texts[qid]))) if mode=='optimized_hybrid' else []
                        token_end=perf_counter();vector=json.dumps(encoder.encode_queries([texts[qid]])[0]);encoded=perf_counter()
                        if mode=='native100':found=call(c,'native100',(qid,terms,vector),excluded.get(qid),{}, {})
                        else:found=search_preserved_optimized(c,vector,terms,options=opts,exclude_doc_id=excluded.get(qid),scoring_path='batch')
                        end=perf_counter();raw.append({'qid':qid,'repeat':repeat,'mode':mode,'tokenize_ms':(token_end-start)*1000,'encode_and_serialize_ms':(encoded-token_end)*1000,
                            'retrieval_ms':(end-encoded)*1000,'total_ms':(end-start)*1000,'ids':found})
        summary={mode:{key:float(np.percentile([r[field] for r in raw if r['mode']==mode],percentile)) for key,field,percentile in
            [('total_p50_ms','total_ms',50),('total_p95_ms','total_ms',95),('encoding_p50_ms','encode_and_serialize_ms',50),('retrieval_p50_ms','retrieval_ms',50)]} for mode in ('native100','optimized_hybrid')}
        result['datasets'][name]={'qids':qids,'options':asdict_options(opts),'raw':raw,'summary':summary};write_json(out,result);print(name,summary,flush=True)
    result['status']='complete';write_json(out,result)
    lines=['# 包含实时embedding的端到端延迟小样本','',result['protocol'],
        '本机CPU、Torch单线程、既有本地BGE128模型，加载及预热不计入请求。每域6个固定留出查询、三轮，每模式18请求；仅作延迟构成诊断，不是完整质量/吞吐评测。每次实际重新编码，包含tokenize、向量序列化、SQL和本机往返；新向量的浮点值可能与历史缓存不同。',
        'optimized_hybrid使用第一轮冻结的候选预算/融合权重和等价batch执行；可能含质量门槛未达标的配置，只作诊断，不自动部署。','',
        '| 数据集 | 方法 | 总P50 ms | 总P95 ms | 编码P50 ms | 检索P50 ms |','|---|---|---:|---:|---:|---:|']
    for name,d in result['datasets'].items():
        for mode,v in d['summary'].items():lines.append(f'| {name} | {mode} | {v["total_p50_ms"]:.2f} | {v["total_p95_ms"]:.2f} | {v["encoding_p50_ms"]:.2f} | {v["retrieval_p50_ms"]:.2f} |')
    (args.execution/'e2e-latency.md').write_text('\n'.join(lines)+'\n')


def asdict_options(options):
    from dataclasses import asdict
    return asdict(options)


if __name__=='__main__':main()
