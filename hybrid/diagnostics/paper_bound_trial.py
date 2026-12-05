"""Paper-inspired dense-first BM25 bound: prove equivalence before benchmarking."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import psycopg
import numpy as np
import optimize_hybrid as opt
import readiness_background as base
from hybrid_client.window_sql import _POINT,_FORWARD
from hybrid_client import search,SearchOptions
from sift_concurrency import settings,write_json,event,now
from standard_metrics import quality

TEMPLATE=(Path(__file__).parent/'sql/dense_bound.sql').read_text()
SQL={k:TEMPLATE.replace('/* LEXICAL_SCORE */',v) for k,v in [('point',_POINT),('forward',_FORWARD)]}
MODES=('native_minimal','current_hybrid','sat01_full','sat01_bound','sat03_full','sat03_bound')


def fetch(c,q,exclude,alpha,prune):
    qid,terms,vec=q
    return c.execute(SQL['forward' if len(terms)>=24 else 'point'],
        dict(vector=vec,terms=terms,exclude=exclude.get(qid),alpha=alpha,prune=prune),prepare=True).fetchall()


def report(out,state):
    write_json(out/'summary.json',state)
    lines=['# 论文启发：dense-first安全BM25剪枝','',f"状态：{state['status']}；阶段：{state['stage']}；更新：{now()}。",'',
        '借鉴UniGraph的dense-first边界判断与EAHR固定目标/执行分离思想，不声称复现其统一图或完整列表RRF。所有实验保留上游原生图索引和BGE128。',
        '新评分目标为(1-alpha)*dense_minmax + alpha*BM25/(BM25+sum_IDF)，不是1.12的BM25窗口最大值归一化。alpha固定0.1/0.3；先比较新目标的全量与剪枝Top10一致，再与原生和1.12比较质量。',
        'BM25每词贡献<=2.2*IDF，因此词法归一化<=11/16。向量前10的最低dense贡献是最终第10名分数的下界，候选上界严格低于该阈值才可跳过BM25。浮点容差1e-12，保留边界相等候选。',
        '保证仅限相同ANN100候选池和新评分目标的Top10；不是全库精确检索，也不保证优于原生相关性。未评分尾部不提供真实融合排序；Recall@100是候选池召回。计时不含embedding与分词。','',
        '| 数据集 | 方法 | 并发 | 轮次 | QPS | P95 ms | nDCG@10 | Recall@10 | 候选Recall@100 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in state['runs']:lines.append(f"| {r['dataset']} | {r['mode']} | {r['clients']} | {r['repeat']+1} | {r['qps']:.1f} | {r['p95_ms']:.2f} | {r['ndcg@10']:.4f} | {r['recall@10']:.2%} | {r['recall@100']:.2%} |")
    lines+=['','验证结果：','```json',json.dumps(state['validation'],ensure_ascii=False,indent=2),'```', '',
        '来源：[UniGraph, Nov2026预印本](https://arxiv.org/abs/2611.20758)；[EAHR, Aug2026预印本](https://arxiv.org/abs/2608.07152)。两者均不支持“每个请求必然加速/相关性更好”的承诺。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Use new output directory')
    state={'status':'waiting','stage':'waiting_for_other_benchmarks','started':now(),'runs':[],'validation':{}}
    report(out,state)
    lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    state.update(status='running',stage='initializing');report(out,state)
    cfg=settings()
    try:
        contexts=[]
        scale=json.loads((ROOT/'diagnostics/results/readiness-20261202/scale100k/context.json').read_text())
        _,_,labels,_=opt.load_dataset('quora',100000,300)
        contexts.append(('quora100k','vexdb_engineering113',scale['ids'],[tuple(q) for q in scale['prepared']],labels))
        for name in opt.BENCHMARKS:
            ids,prepared,labels,_=opt.inputs(name)
            db='vexdb_bound113_'+name.replace('-','_')
            base.clone(cfg,'vexdb_bge_score_'+name.replace('-','_'),db)
            with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
                version=c.execute("SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'").fetchone()[0]
                if version!='1.12':c.execute("ALTER EXTENSION vexdb_lite UPDATE TO '1.12'")
            contexts.append((name,db,ids,prepared,labels))
        for name,db,ids,prepared,labels in contexts:
            target=out/name;target.mkdir(exist_ok=True);exclude={d:i+1 for i,d in enumerate(ids)}
            state['stage']='validation:'+name;report(out,state);counts={}
            with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
                opt.configure(c)
                for alpha in (.1,.3):
                    evaluated=[]
                    for q in prepared:
                        full=fetch(c,q,exclude,alpha,False);bound=fetch(c,q,exclude,alpha,True)
                        assert [r[0] for r in full[:10]]==[r[0] for r in bound[:10]],(name,q[0],alpha)
                        assert {r[0] for r in full}=={r[0] for r in bound},'Candidate pool changed'
                        f={r[0]:r for r in full}
                        for r in bound:
                            if r[1] is not None:assert abs(r[1]-f[r[0]][1])<1e-12
                            else:assert r[3]+1e-12<r[4]
                        evaluated.append(sum(r[2] for r in bound))
                    counts[str(alpha)]={'unique_queries':len(prepared),'bm25_docs_mean':float(np.mean(evaluated)),
                        'bm25_docs_p95':float(np.percentile(evaluated,95)),'pool_size':100,'top10_parity':True}
            state['validation'][name]=counts;write_json(target/'validation.json',counts);report(out,state)
        for name,db,ids,prepared,labels in contexts:
            target=out/name;exclude={d:i+1 for i,d in enumerate(ids)};native=base.executor(ids)
            def call(c,mode,q,docids):
                if mode=='native_minimal':return native(c,mode,q,docids)
                if mode=='current_hybrid':
                    hits=search(c,q[2],q[1],options=SearchOptions(top_k=100),exclude_doc_id=exclude.get(q[0]))
                    return [docids[h.doc_id-1] for h in hits]
                rows=fetch(c,q,exclude,.1 if mode.startswith('sat01') else .3,mode.endswith('bound'))
                return [docids[r[0]-1] for r in rows]
            for repeat in range(3):
                for clients in ((1,16) if repeat%2==0 else (16,1)):
                    offset=(repeat+(clients==16))%len(MODES)
                    for mode in MODES[offset:]+MODES[:offset]:
                        state['stage']=f'{name}:{mode}:{clients}:{repeat}';report(out,state)
                        r=base.bench.measure(cfg,db,mode,prepared,ids,labels,clients,repeat,target,2048,call_fn=call)
                        r.update(dataset=name,hybrid_baseline='server1.12',database=db)
                        state['runs'].append(r);report(out,state)
        state.update(status='complete',stage='complete',finished=now());report(out,state)
    except BaseException as exc:
        state.update(status='failed',error=repr(exc));report(out,state);raise


if __name__=='__main__':main()
