"""Controlled embedding, truncation, candidate-recall and fixed-pool reranking diagnosis."""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import perf_counter
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BENCH=ROOT/'benchmarks'
sys.path.insert(0,str(BENCH))
import numpy as np
from beir_benchmark import BENCHMARKS,SEED,load_dataset,tokenize
from evaluate import digest
from standard_metrics import quality
from models import Encoder,Reranker,MINILM_REVISION,sync
from retrieval import BM25,top,rrf,recall,oracle

ARMS=('minilm128','minilm256','minilm512','minilm_chunk128','bge128','bge512')


def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    partial=path.with_suffix(path.suffix+'.tmp')
    partial.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str)+'\n');partial.replace(path)


def event(out,**fields):
    row={'time':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),**fields}
    with (out/'status.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(json.dumps(row,ensure_ascii=False),flush=True)


def np_save(path,array):
    with path.with_suffix('.tmp').open('wb') as f:np.save(f,array)
    path.with_suffix('.tmp').replace(path)


def unit_vectors(vectors):
    values=np.asarray(vectors,dtype=np.float32)
    norms=np.linalg.norm(values,axis=1,keepdims=True)
    if not np.isfinite(values).all() or np.any(norms<=0):raise ValueError('Invalid embeddings')
    return values/norms


def metrics(ranked,judged):
    n,r=quality(ranked,judged)
    return {'ndcg@10':n,'recall@10':r,'recall@50':recall(ranked,judged,50),'recall@100':recall(ranked,judged,100)}


def aggregate(rows):
    names=rows[0]['metrics'].keys()
    return {k:mean(r['metrics'][k] for r in rows) for k in names}


def timed_embeddings(encoder,texts,length,path):
    if path.exists():return np.load(path,mmap_mode='r')
    partial=path.with_suffix('.part.npy');progress=path.with_suffix('.progress.json')
    start=json.loads(progress.read_text())['rows'] if progress.exists() else 0
    values=np.lib.format.open_memmap(partial,mode='r+' if start else 'w+',dtype=np.float32,shape=(len(texts),encoder.dims))
    for offset in range(start,len(texts),16):
        batch=encoder.encode(texts[offset:offset+16],length,batch_size=16)
        values[offset:offset+len(batch)]=batch
        values.flush();save(progress,{'rows':offset+len(batch)})
        if offset%512==0:print(encoder.name,length,'documents',offset+len(batch),'/',len(texts),flush=True)
    values.flush();del values;partial.replace(path)
    progress.unlink(missing_ok=True)
    return np.load(path,mmap_mode='r')


def build_vectors(name,docs,queries,meta,out,model_lock):
    cache=out/'vectors';cache.mkdir(exist_ok=True)
    texts=[d['title']+'\n'+d['text'] for d in docs];query_texts=[t for _,t in queries]
    vectors={};qvectors={};encoding={}
    for model in ('minilm','bge'):
        model_arms=tuple(a for a in ARMS if a.startswith(model))
        if not model_arms:continue
        event(out,stage='encoding',model=model)
        encoder=Encoder(model)
        tokpath=cache/(model+'-token-stats.json')
        token_ids=None
        if not tokpath.exists():
            token_ids=encoder.document_ids(texts)
            lens=np.asarray([len(ids)+encoder.tokenizer.num_special_tokens_to_add() for ids in token_ids])
            save(tokpath,{'median_tokens':float(np.median(lens)),'p95_tokens':float(np.percentile(lens,95)),
                'truncated_fraction':{str(k):float(np.mean(lens>k)) for k in (128,256,512)}})
        qpath=cache/(model+'-queries128.npy');qtime=cache/(model+'-query-latency.json')
        if not qpath.exists():np_save(qpath,encoder.encode(query_texts,128,query=True))
        if not qtime.exists():save(qtime,{'ms':encoder.query_latency(query_texts),'warmup':5})
        q=np.load(qpath,mmap_mode='r')
        for arm in model_arms:
            path=cache/(arm+'.npy');owner_path=cache/(arm+'-owners.npy');started=perf_counter()
            if arm=='minilm_chunk128':
                if not path.exists():
                    if token_ids is None:token_ids=encoder.document_ids(texts)
                    values,owners=encoder.encode_chunks(token_ids)
                    np_save(owner_path,owners);np_save(path,values)
                values=np.load(path,mmap_mode='r');owners=np.load(owner_path,mmap_mode='r')
                if len(values)!=len(owners) or set(owners.tolist())!=set(range(len(docs))):raise ValueError('Chunk-to-document mapping mismatch')
            else:
                length=int(arm.removeprefix(model));values=timed_embeddings(encoder,texts,length,path);owners=None
            vectors[arm]=(path,owner_path if owners is not None else None)
            qvectors[arm]=qpath
            encoding[arm]={'embedding_rows':len(values),'dimensions':values.shape[1],'vector_bytes':path.stat().st_size,
                'owner_map_bytes':owner_path.stat().st_size if owners is not None else 0,
                'query_encoding_p95_ms':float(np.percentile(json.loads(qtime.read_text())['ms'],95)),
                'stage_wall_seconds_this_invocation':perf_counter()-started,'device':encoder.device,
                'precision':'fp16 weights / fp32 pooling' if encoder.device=='mps' else 'fp32'}
            event(out,stage='encoded',arm=arm,rows=len(values))
        encoder.close();del encoder
    # Preserve the prior cached baseline; quantify numeric differences from controlled recomputation.
    if 'minilm128' in vectors:
        old=json.loads((BENCH/'results/local-1.8/beir-local'/name/'summary.json').read_text())
        key=digest([meta['archive_sha256'],20000,300,SEED,old['model']])
        original=unit_vectors(np.load(BENCH/'.cache'/f'beir-docs-{key}.npy',mmap_mode='r'))
        fresh=unit_vectors(np.load(vectors['minilm128'][0],mmap_mode='r'))
        cosines=np.einsum('ij,ij->i',original,fresh)
        save(out/'cached-baseline-parity.json',{'mean_doc_cosine':float(cosines.mean()),'min_doc_cosine':float(cosines.min()),
             'note':'Original batch96 vs recomputed batch16. Both use same checkpoint and fp16-on-MPS recipe; original files are untouched.'})
        if float(cosines.mean())<.999:raise ValueError('Recomputed MiniLM128 diverges from existing baseline')
    save(out/'encoding.json',encoding)
    return vectors,qvectors,encoding


def retrieve(docs,queries,qrels,vectors,qvectors,out):
    texts=[d['title']+'\n'+d['text'] for d in docs];ids=[d['docid'] for d in docs]
    lexical=BM25([tokenize(t) for t in texts]);lex=[];lex_times=[]
    for _,text in queries[:20]:lexical.score(tokenize(text))
    for qid,text in queries:
        start=perf_counter();ranked=top(lexical.score(tokenize(text)),ids,qid,positive_only=True);lex_times.append((perf_counter()-start)*1000)
        lex.append(ranked)
    save(out/'bm25.json',{'metrics':{k:mean(metrics(r,qrels[qid])[k] for r,(qid,_) in zip(lex,queries,strict=True)) for k in metrics(lex[0],qrels[queries[0][0]])},
                        'search_p95_ms':float(np.percentile(lex_times,95)),'ranked':[{'qid':qid,'ranked':r} for (qid,_),r in zip(queries,lex,strict=True)]})
    for arm,(path,owner_path) in vectors.items():
        target=out/(arm+'-candidates.jsonl')
        if target.exists():continue
        dv=unit_vectors(np.load(path,mmap_mode='r'));qv=unit_vectors(np.load(qvectors[arm],mmap_mode='r'))
        owners=np.load(owner_path,mmap_mode='r') if owner_path else None
        for v in qv[:20]:dv@v
        with target.with_suffix('.tmp').open('w') as f:
            for i,((qid,text),v) in enumerate(zip(queries,qv,strict=True)):
                started=perf_counter();scores=dv@v
                if owners is not None:
                    doc_scores=np.full(len(docs),-np.inf,dtype=np.float32);np.maximum.at(doc_scores,owners,scores);scores=doc_scores
                dense=top(scores,ids,qid);ms=(perf_counter()-started)*1000
                start=perf_counter();hybrid50=rrf(lex[i],dense,50)[:100];hybrid100=rrf(lex[i],dense,100)[:100]
                fuse_ms=(perf_counter()-start)*1000
                union50=sorted(set(lex[i][:50])|set(dense[:50]));union100=sorted(set(lex[i])|set(dense))
                row={'qid':qid,'arm':arm,'dense_top100':dense,'bm25_top100':lex[i],'rrf50_top100':hybrid50,'rrf100_top100':hybrid100,
                     'union50x2':union50,'union100x2':union100,
                     'metrics':{m:metrics(r,qrels[qid]) for m,r in [('vector',dense),('rrf50',hybrid50),('rrf100',hybrid100)]},
                     'oracles':{'union50x2':oracle(union50,qrels[qid]),'union100x2':oracle(union100,qrels[qid]),
                                'fixed_rrf100_pool':oracle(hybrid100,qrels[qid])},
                     'search_ms':ms,'bm25_ms':lex_times[i],'fusion_ms':fuse_ms,
                     'fixed_pool_sha256':hashlib.sha256('\n'.join(hybrid100).encode()).hexdigest()}
                f.write(json.dumps(row)+'\n')
        target.with_suffix('.tmp').replace(target)
        event(out,stage='retrieved',arm=arm)



def candidate_summary(out):
    results={}
    lines=['# '+out.name+'：已完成的候选召回诊断','',
           '以下为精确离线检索；重排结果另见summary.md。相同语料与查询，RRF每路100候选、k60、等权。','',
           '| 方案 | 方法 | nDCG@10 | Recall@10 | Recall@50 | Recall@100 |','|---|---|---:|---:|---:|---:|']
    for arm in ARMS:
        values=[json.loads(line) for line in (out/(arm+'-candidates.jsonl')).read_text().splitlines()]
        methods={m:{k:mean(r['metrics'][m][k] for r in values) for k in values[0]['metrics'][m]} for m in values[0]['metrics']}
        results[arm]={'metrics':methods,'oracles':{p:{k:mean(r['oracles'][p][k] for r in values) for k in values[0]['oracles'][p]} for p in values[0]['oracles']}}
        for method,m in methods.items():
            lines.append(f"| {arm} | {method} | {m['ndcg@10']:.4f} | {m['recall@10']:.2%} | {m['recall@50']:.2%} | {m['recall@100']:.2%} |")
    save(out/'candidate-summary.json',results)
    (out/'candidate-summary.md').write_text('\n'.join(lines)+'\n')


def rerank(docs,queries,qrels,out):
    lookup={d['docid']:d['title']+'\n'+d['text'] for d in docs}
    rows={arm:[json.loads(line) for line in (out/(arm+'-candidates.jsonl')).read_text().splitlines()] for arm in ARMS}
    reranker=Reranker()
    reranker.score(queries[0][1],[lookup[d] for d in rows[ARMS[0]][0]['rrf100_top100'][:16]])
    cache_dir=out/'rerank-scores';cache_dir.mkdir(exist_ok=True)
    for i,(qid,text) in enumerate(queries):
        # Share inference only; every arm keeps precisely its own frozen100 candidate set.
        union=sorted({d for arm in ARMS for d in rows[arm][i]['rrf100_top100']})
        key=hashlib.sha256((qid+'\n'+'\n'.join(union)).encode()).hexdigest()[:20]
        p=cache_dir/(key+'.json')
        if not p.exists():
            sync(reranker.device);start=perf_counter();scores=reranker.score(text,[lookup[d] for d in union]);sync(reranker.device)
            save(p,{'qid':qid,'score_by_doc':dict(zip(union,scores,strict=True)),'shared_union_inference_ms':(perf_counter()-start)*1000,
                    'note':'Shared score-cache time over union of arms, not the per100 request latency'})
        score=json.loads(p.read_text())['score_by_doc']
        for arm in ARMS:
            row=rows[arm][i];pool=row['rrf100_top100'];ordered=sorted(pool,key=lambda d:(-score[d],d))
            if set(ordered)!=set(pool):raise ValueError('Fixed candidate pool changed')
            if recall(ordered,qrels[qid],100)!=row['metrics']['rrf100']['recall@100']:raise ValueError('Recall100 changed under fixed-pool reranking')
            row['reranked_top100']=ordered;row['metrics']['rerank']=metrics(ordered,qrels[qid])
        if i%20==0:event(out,stage='reranking',query=i+1,total=len(queries))
    # Measure real per-query100 latency separately; score-cache timing would understate/overstate it.
    timing=out/'rerank-latency.json'
    if not timing.exists():
        measurements=[]
        # Fixed hash-selected30 queries, shared across all arms, without qrels-based selection.
        indices=sorted(range(len(queries)),key=lambda j:hashlib.sha256(('reranklatency:'+queries[j][0]).encode()).hexdigest())[:30]
        for i in indices:
            qid,text=queries[i]
            for arm in ARMS[(i%len(ARMS)):]+ARMS[:(i%len(ARMS))]:
                pool=rows[arm][i]['rrf100_top100'];sync(reranker.device);start=perf_counter()
                reranker.score(text,[lookup[d] for d in pool]);sync(reranker.device)
                measurements.append({'qid':qid,'arm':arm,'candidates':len(pool),'ms':(perf_counter()-start)*1000})
        save(timing,{'sampling':'Fixed hash-selected30 unique queries, arm order rotates; includes tokenizer/transfer/inference','requests':measurements})
    for arm,values in rows.items():
        p=out/(arm+'-reranked.jsonl');p.write_text(''.join(json.dumps(r)+'\n' for r in values))
    reranker.close()
    return rows


def audit(rows,qrels,out):
    binary=ROOT/'baselines/tools/trec_eval';audit_dir=out/'trec_eval';audit_dir.mkdir(exist_ok=True)
    qfile=audit_dir/'qrels';qfile.write_text(''.join(f'{qid} 0 {d} {rel}\n' for qid in [r['qid'] for r in rows[ARMS[0]]] for d,rel in qrels[qid].items()))
    checked=[]
    for arm in ARMS:
        for method,key in [('vector','dense_top100'),('rrf50','rrf50_top100'),('rrf100','rrf100_top100'),('rerank','reranked_top100')]:
            run=audit_dir/(arm+'-'+method+'.run')
            run.write_text(''.join(f"{r['qid']} Q0 {d} {rank} {1000-rank} diagnostics\n" for r in rows[arm] for rank,d in enumerate(r[key],1)))
            raw=subprocess.check_output([str(binary),'-q','-c','-m','ndcg_cut.10','-m','recall.10,50,100',str(qfile),str(run)],text=True)
            (audit_dir/(arm+'-'+method+'.txt')).write_text(raw)
            expected={r['qid']:r['metrics'][method] for r in rows[arm]}
            for line in raw.splitlines():
                metric,qid,value=line.split()
                if qid=='all':continue
                key='ndcg@10' if metric=='ndcg_cut_10' else 'recall@'+metric.split('_')[-1]
                if abs(float(value)-expected[qid][key])>.000051:raise ValueError(f'Official metric mismatch {arm}/{method}/{qid}/{key}')
            checked.append(arm+'/'+method)
    return {'official_trec_eval_verified':True,'methods':checked}


def summarize(rows,out,encoding,audited,meta):
    result={'dataset':out.name,'metadata':meta,'unique_queries':len(rows[ARMS[0]]),'encoding':encoding,'audit':audited,'arms':{}}
    latency=json.loads((out/'rerank-latency.json').read_text())['requests']
    rng=np.random.default_rng(20261125);n=len(rows[ARMS[0]]);indices=rng.integers(0,n,size=(5000,n))
    for arm,values in rows.items():
        methods={m:{k:mean(r['metrics'][m][k] for r in values) for k in values[0]['metrics'][m]} for m in values[0]['metrics']}
        before=np.asarray([r['metrics']['rrf100']['ndcg@10'] for r in values]);after=np.asarray([r['metrics']['rerank']['ndcg@10'] for r in values])
        delta=(after-before)[indices].mean(1)
        dense_ci=None
        if 'minilm128' in rows:
            baseline=np.asarray([r['metrics']['vector']['ndcg@10'] for r in rows['minilm128']])
            dense=np.asarray([r['metrics']['vector']['ndcg@10'] for r in values])
            dense_ci=np.percentile((dense-baseline)[indices].mean(1),[2.5,97.5]).tolist()
        result['arms'][arm]={'metrics':methods,'oracles':{p:{k:mean(r['oracles'][p][k] for r in values) for k in values[0]['oracles'][p]} for p in values[0]['oracles']},
            'rerank_delta_ndcg_ci95':np.percentile(delta,[2.5,97.5]).tolist(),'dense_vs_minilm128_delta_ci95':dense_ci,
            'exact_dense_search_p95_ms':float(np.percentile([r['search_ms'] for r in values],95)),
            'rerank100_p95_ms':float(np.percentile([r['ms'] for r in latency if r['arm']==arm],95)),
            'rerank_latency_unique_queries':len({r['qid'] for r in latency if r['arm']==arm})}
    save(out/'summary.json',result)
    lines=['# '+out.name+'：召回、截断与重排诊断','',
           '精确向量检索，排除ANN误差；同一语料/qrels，固定参数。候选50/100各一路，RRF等权k60。重排前后固定同一100条候选。',
           '这是离线诊断，下面的向量计算与模型推理耗时不能直接当作数据库P95。','',
           '| 方案 | 方法 | nDCG@10 | Recall@10 | Recall@50 | Recall@100 |','|---|---|---:|---:|---:|---:|']
    for arm,item in result['arms'].items():
        for method,m in item['metrics'].items():lines.append(f"| {arm} | {method} | {m['ndcg@10']:.4f} | {m['recall@10']:.2%} | {m['recall@50']:.2%} | {m['recall@100']:.2%} |")
    lines+=['','| 方案 | 两路100并集召回 | 固定100候选Oracle nDCG@10 | 重排增益95%CI | 查询编码P95 ms | 重排100条P95 ms | 向量文件MiB |',
            '|---|---:|---:|---|---:|---:|---:|']
    for arm,item in result['arms'].items():
        e=encoding[arm];ci=item['rerank_delta_ndcg_ci95']
        lines.append(f"| {arm} | {item['oracles']['union100x2']['recall_pool']:.2%} | {item['oracles']['fixed_rrf100_pool']['oracle_ndcg@10']:.4f} | [{ci[0]:+.4f},{ci[1]:+.4f}] | {e['query_encoding_p95_ms']:.2f} | {item['rerank100_p95_ms']:.2f} | {(e['vector_bytes']+e['owner_map_bytes'])/2**20:.1f} |")
    lines+=['','Oracle使用标注构造理想排序，只是诊断上限，不是可部署方法。置信区间按唯一查询配对bootstrap5000次，属于未校正多重比较的探索性分析。',
            '重排质量覆盖全部查询；重排P95单独在固定哈希选取的30条查询测量，包含分词、传输和推理。模型共享打分缓存的总耗时不用于冒充单查询P95。',
            'MiniLM128重新编码并记录与旧缓存的cosine一致性；原数据库baseline和缓存不覆盖。模型权重文件大小见models.lock.json，截断比例见vectors/*-token-stats.json。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')


def overview(output):
    lines=['# Embedding与候选池诊断进度','',
           '六组BEIR固定子集，六个预注册方案。纯向量/混合/重排的完整nDCG、Recall10/50/100、Oracle和延迟见各数据集summary.md。','']
    for name in BENCHMARKS:
        p=output/name/'summary.json'
        if not p.exists():
            selected=json.loads((output/'protocol.json').read_text()).get('datasets',list(BENCHMARKS)) if (output/'protocol.json').exists() else list(BENCHMARKS)
            historical=HERE/'results/diagnostic-v1'/name/'summary.md'
            if name not in selected and historical.exists():lines.append('- '+name+'：已完成历史对照，见['+name+']('+str(historical)+')')
            else:lines.append('- '+name+'：待完成')
            continue
        s=json.loads(p.read_text());lines.append('- '+name+'：已完成，详见['+name+']('+name+'/summary.md)')
    (output/'overview.md').write_text('\n'.join(lines)+'\n')


def main():
    global ARMS
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--datasets',nargs='+',choices=BENCHMARKS,default=list(BENCHMARKS))
    p.add_argument('--arms',nargs='+',choices=ARMS,default=[json.loads((ROOT/'embedding-profile.json').read_text())['name']])
    p.add_argument('--output',type=Path,default=HERE/'results/diagnostic-bge128-v1');args=p.parse_args()
    ARMS=tuple(args.arms)
    args.output.mkdir(parents=True,exist_ok=True)
    lock=json.loads((HERE/'models.lock.json').read_text())
    protocol=json.loads((HERE/'protocol.json').read_text())
    protocol['arms']=list(ARMS)
    protocol['datasets']=args.datasets
    fingerprint=hashlib.sha256(json.dumps({'protocol':protocol,'revisions':{k:v['revision'] for k,v in lock.items()},'minilm_revision':MINILM_REVISION},sort_keys=True).encode()).hexdigest()
    fp_path=args.output/'fingerprint.json'
    if fp_path.exists() and json.loads(fp_path.read_text())['sha256']!=fingerprint:
        raise ValueError('Protocol/model version changed; select a new output directory')
    save(fp_path,{'sha256':fingerprint});save(args.output/'protocol.json',protocol)
    save(args.output/'models.lock.json',lock)
    save(args.output/'environment.json',{k:version(k) for k in ('torch','transformers','numpy','tokenizers')})
    overview(args.output)
    for name in args.datasets:
        out=args.output/name;out.mkdir(exist_ok=True)
        if (out/'summary.json').exists():continue
        event(args.output,dataset=name,stage='starting')
        docs,queries,qrels,meta=load_dataset(name,20000,300)
        meta['model_revisions']={'minilm':MINILM_REVISION,**{k:v['revision'] for k,v in lock.items()}}
        save(out/'metadata.json',meta);save(out/'queries.json',[{'qid':q,'text':t} for q,t in queries])
        vectors,qvectors,encoding=build_vectors(name,docs,queries,meta,out,lock)
        retrieve(docs,queries,qrels,vectors,qvectors,out)
        candidate_summary(out)
        event(args.output,dataset=name,stage="candidates_complete")
        rows=rerank(docs,queries,qrels,out)
        audited=audit(rows,qrels,out)
        summarize(rows,out,encoding,audited,meta);overview(args.output)
        event(args.output,dataset=name,stage='complete')
    event(args.output,stage='all_complete')

if __name__=='__main__':main()
