"""Fast-path parity, honest baseline regression, and bounded lexical expansion."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import psycopg
import numpy as np
from hybrid_client import search,SearchOptions
from hybrid_client.fast import search_fast
from hybrid_client.fusion import fuse
from hybrid_client.window_sql import _POINT,_FORWARD
import optimize_hybrid as old
import readiness_background as base
from sift_concurrency import settings,event,write_json,now

TEMPLATE=(Path(__file__).parent/'sql/rare_expand.sql').read_text()
EXP={k:TEMPLATE.replace('/* LEXICAL_SCORE */',v) for k,v in [('point',_POINT),('forward',_FORWARD)]}


def expansion(c,q,ids,exclusions,weight=.3):
    qid,terms,vec=q
    rows=c.execute(EXP['forward' if len(terms)>=24 else 'point'],
        dict(vector=vec,terms=terms,exclude=exclusions.get(qid)),prepare=True).fetchall()
    dense=[ids[d-1] for d,cos,bm,rank in sorted(rows,key=lambda r:r[3] if r[3] is not None else 10000) if rank is not None]
    lexical=[ids[d-1] for d,cos,bm,rank in sorted(rows,key=lambda r:(-r[2],ids[r[0]-1])) if bm>0]
    return fuse(dense,lexical,{ids[d-1]:cos for d,cos,bm,r in rows},
        {ids[d-1]:bm for d,cos,bm,r in rows},text_weight=weight,method='cc_linear',top_k=100)


def report(out,s):
    write_json(out/'summary.json',s)
    lines=['# 1.12回退优化与预算关键词补召回','',f"状态：{s['status']}；阶段：{s['stage']}；更新时间：{now()}。",'',
        'fast50为实验性单SQL客户端路径；ANN候选可能与1.12不同，不能宣称完整排名等价。server50为原1.12函数；cached50为实验性通用计划函数。默认接口不变。',
        'exp01/exp03额外读取完整低频词倒排：单词DF<=32、累计倒排条数<=64；候选<=164，包含向量池外文档，全局BM25统计与新增文档真实向量分数共同融合。固定权重0.1/0.3，不按测试标注选择配置。',
        '不能保证优于纯向量；负结果照常报告。20k六数据集与100k Quora分开，延迟排除embedding和分词。','',
        '| 数据集 | 方法 | 并发 | 轮次 | QPS | P95 ms | nDCG@10 | Recall@10 | Recall@100 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in s['runs']:lines.append(f"| {r['dataset']} | {r['mode']} | {r['clients']} | {r['repeat']+1} | {r['qps']:.1f} | {r['p95_ms']:.2f} | {r['ndcg@10']:.4f} | {r['recall@10']:.2%} | {r['recall@100']:.2%} |")
    (out/'summary.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--only-100k',action='store_true');args=p.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'summary.json').exists():raise FileExistsError('Use new directory')
    s={'status':'running','stage':'fast_parity','started':now(),'runs':[],'parity':{}};report(out,s)
    cfg=settings()
    try:
        ctx=json.loads((ROOT/'diagnostics/results/readiness-20261202/scale100k/context.json').read_text())
        ids=ctx['ids'];queries=[tuple(q) for q in ctx['prepared']];exclude={d:i+1 for i,d in enumerate(ids)}
        with psycopg.connect(**cfg,dbname='vexdb_engineering113',autocommit=True) as c:
            old.configure(c)
            candidate_differences=[];top10_differences=[]
            for q in queries:
                opts=SearchOptions(top_k=100,bm25_candidates=50)
                a=search(c,q[2],q[1],options=opts,exclude_doc_id=exclude.get(q[0]))
                b=search_fast(c,q[2],q[1],options=opts,exclude_doc_id=exclude.get(q[0]))
                if {h.doc_id for h in a}!={h.doc_id for h in b}:candidate_differences.append(q[0])
                if [h.doc_id for h in a[:10]]!=[h.doc_id for h in b[:10]]:top10_differences.append(q[0])
                # Independent score check within the ACTUAL returned ANN pool.
                lo=min(1-h.vector_distance for h in b);hi=max(1-h.vector_distance for h in b)
                max_text=max(h.bm25_score for h in b);weight=.3 if max_text>0 else 0.
                for h in b:
                    dense=(1-h.vector_distance-lo)/(hi-lo) if hi>lo else 1.
                    expected=(1-weight)*max(0.,dense)+(weight*h.bm25_score/max_text if max_text>0 else 0.)
                    assert abs(expected-h.hybrid_score)<1e-12
            # Empty/no-hit semantics and filtered calls must retain server behavior.
            for terms in ([],['__missing__']):
                for fn in (search,search_fast):
                    hits=fn(c,queries[0][2],terms)
                    assert all(h.bm25_score==0 and not h.bm25_evaluated for h in hits)
                    assert hits==sorted(hits,key=lambda h:(h.vector_distance,h.doc_id))
            assert search(c,queries[0][2],['database'],category='__absent__')==search_fast(c,queries[0][2],['database'],category='__absent__')
        s['parity']={'tested_queries':len(queries),'fixed_pool_score_check':True,
            'candidate_set_different_qids':candidate_differences,'top10_different_qids':top10_differences,
            'strict_full_rank_equivalence_passed':not candidate_differences and not top10_differences,
            'default_promotion':'blocked until independent quality and performance validation; prior strict failure preserved'}
        report(out,s)
        _,_,labels,_=old.load_dataset('quora',100000,300)
        reference=base.executor(ids)
        def execute(c,mode,q,docids):
            if mode=='native_minimal':return reference(c,mode,q,docids)
            if mode in ('exp01','exp03'):return expansion(c,q,docids,exclude,.1 if mode=='exp01' else .3)
            opts=SearchOptions(top_k=100,bm25_candidates=50)
            if mode=='cached50':
                rows=c.execute('SELECT * FROM vexdb_hybrid.search_cached(%s::floatvector,%s::text[],100,100,50,.3,NULL,%s)',(q[2],q[1],exclude.get(q[0])),prepare=True).fetchall()
                return [docids[r[0]-1] for r in rows]
            fn=search_fast if mode=='fast50' else search
            return [docids[h.doc_id-1] for h in fn(c,q[2],q[1],options=opts,exclude_doc_id=exclude.get(q[0]))]
        modes=('native_minimal','server50','cached50','fast50','exp01','exp03')
        for rep in range(3):
            for clients in ((1,16) if rep%2==0 else (16,1)):
                offset=(rep+(clients==16))%len(modes)
                for mode in modes[offset:]+modes[:offset]:
                    s['stage']=f'quora100k:{mode}:{clients}:{rep}';report(out,s)
                    r=base.bench.measure(cfg,'vexdb_engineering113',mode,queries,ids,labels,clients,rep,out,2048,call_fn=execute)
                    r['dataset']='quora100k';s['runs'].append(r);report(out,s)
        # Cross-domain tests use previous frozen corpora; no test-label tuning.
        for name in (() if args.only_100k else old.BENCHMARKS):
            docids,prepared,labels,meta=old.inputs(name);exclude={d:i+1 for i,d in enumerate(docids)}
            ref=base.executor(docids);target=out/name;target.mkdir(exist_ok=True)
            def call(c,mode,q,docids):
                return ref(c,'native_minimal',q,docids) if mode=='native_minimal' else expansion(c,q,docids,exclude,.1 if mode=='exp01' else .3)
            modes=('native_minimal','exp01','exp03')
            for rep in range(3):
                for clients in ((1,16) if rep%2==0 else (16,1)):
                    offset=(rep+(clients==16))%3
                    for mode in modes[offset:]+modes[:offset]:
                        s['stage']=f'{name}:{mode}:{clients}:{rep}';report(out,s)
                        r=base.bench.measure(cfg,'vexdb_bge_score_'+name.replace('-','_'),mode,prepared,docids,labels,clients,rep,target,2048,call_fn=call)
                        r['dataset']=name;s['runs'].append(r);report(out,s)
        s.update(status='complete',stage='complete',finished=now());report(out,s)
    except BaseException as exc:
        s.update(status='failed',error=str(exc));report(out,s);raise


if __name__=='__main__':main()
