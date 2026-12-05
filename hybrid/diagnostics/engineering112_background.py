"""Same-round API1.12 quality/performance and four-writer engineering check."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import psycopg
from hybrid_client import search,SearchOptions
import readiness_background as base
from readiness_load_v2 import run
from beir_benchmark import load_dataset
from sift_concurrency import settings,write_json,event,now
from standard_metrics import quality

MODES=('native_minimal','our_hybrid','api100','api50','api20')


def multiwriter(config,db,last_id,stop,errors,stats):
    def worker(n):
        cycles=0;ms=[];docid=last_id-3+n
        try:
            with psycopg.connect(**config,dbname=db,autocommit=True) as c:
                c.execute('SET statement_timeout=10000')
                while not stop.is_set():
                    t=perf_counter()
                    with c.transaction():
                        c.execute("INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding) SELECT %s,content,tokens,embedding FROM vexdb_hybrid.docs WHERE doc_id=1",(docid,))
                        c.execute("UPDATE vexdb_hybrid.docs SET tokens=array_append(tokens,'multiwritermarker') WHERE doc_id=%s",(docid,))
                        c.execute('DELETE FROM vexdb_hybrid.docs WHERE doc_id=%s',(docid,))
                    ms.append((perf_counter()-t)*1000);cycles+=1;stop.wait(.2)
        except Exception as exc:errors.append({'writer':n,'type':type(exc).__name__,'sqlstate':getattr(exc,'sqlstate',None)})
        finally:
            with psycopg.connect(**config,dbname=db,autocommit=True) as c:c.execute('DELETE FROM vexdb_hybrid.docs WHERE doc_id=%s',(docid,))
        return {'writer':n,'cycles':cycles,'transaction_ms':ms}
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(worker,range(4)))
    stats.update(committed_cycles=sum(r['cycles'] for r in rows),writers=rows,
        semantics='Each cycle inserts, updates and deletes its reserved ID in one committed transaction; four writers, target5 cycles/s each.')


def report(out,state):
    write_json(out/'summary.json',state)
    lines=['# 本地1.12 API验收与性能回归','',f"状态：{state['status']}；阶段：{state['stage']}；更新时间：{now()}。",'',
        '独立候选库vexdb_engineering112，10万篇真实Quora、同一BGE128缓存。原实验库未升级。新API明确同分排序及空词回退，不沿用旧版本的性能数字。','',
        '| 方法 | 并发 | 轮次 | QPS | P95 ms | nDCG@10 | Recall@10 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in state['runs']:lines.append(f"| {r['mode']} | {r['clients']} | {r['repeat']+1} | {r['qps']:.1f} | {r['p95_ms']:.2f} | {r['ndcg@10']:.4f} | {r['recall@10']:.2%} |")
    lines+=['','写入检查为四写入者，读取200QPS、120秒，固定工作负载，不代表极限写吞吐。WAL变化为整个PG实例计数，可能包含其他活动；不是本插件独占WAL。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'summary.json').exists():raise FileExistsError('Use new output directory')
    state={'status':'running','stage':'preparing','runs':[],'started':now()};report(out,state)
    config=settings();source='vexdb_admit_quora100k_20261202';db='vexdb_engineering112'
    try:
        base.clone(config,source,db)
        with psycopg.connect(**config,dbname=db,autocommit=True) as c:
            c.execute("ALTER EXTENSION vexdb_lite UPDATE TO '1.12'")
        context=json.loads((ROOT/'diagnostics/results/readiness-20261202/scale100k/context.json').read_text())
        ids=context['ids'];prepared=[tuple(q) for q in context['prepared']]
        _,_,labels,_=load_dataset('quora',100000,300)
        old=base.executor(ids);exclude={d:i+1 for i,d in enumerate(ids)}
        def execute(c,mode,q,docids):
            if mode in ('native_minimal','our_hybrid'):return old(c,mode,q,docids)
            qid,terms,vec=q
            hits=search(c,vec,terms,options=SearchOptions(top_k=100,bm25_candidates=int(mode[3:])),exclude_doc_id=exclude.get(qid))
            return [docids[h.doc_id-1] for h in hits]
        for rep in range(3):
            for clients in ((1,16) if rep%2==0 else (16,1)):
                offset=(rep+(clients==16))%len(MODES)
                for mode in MODES[offset:]+MODES[:offset]:
                    state['stage']=f'benchmark:{mode}:{clients}:{rep}';report(out,state)
                    r=base.bench.measure(config,db,mode,prepared,ids,labels,clients,rep,out,2048,call_fn=execute)
                    state['runs'].append(r);report(out,state)
        with psycopg.connect(**config,dbname=db,autocommit=True) as c:
            initial=c.execute("SELECT pg_current_wal_lsn()::text,pg_total_relation_size('vexdb_hybrid.docs'),pg_total_relation_size('vexdb_hybrid.postings')").fetchone()
        extended=ids+['__w0','__w1','__w2','__w3']
        def read_api(c,mode,q,docids):
            qid,terms,vec=q
            return search(c,vec,terms,options=SearchOptions.profile('balanced'),exclude_doc_id=exclude.get(qid))
        state['stage']='four_writer_check';report(out,state)
        state['read_write']=run(config,db,extended,prepared,'api50',200,120,'poisson',out/'four-writer',True,
            execute_fn=read_api,writer_fn=multiwriter)
        check=base.audit(config,db,len(ids));state['statistics']=check
        if not check['passed']:raise RuntimeError('Multiwriter statistics mismatch')
        with psycopg.connect(**config,dbname=db,autocommit=True) as c:
            final=c.execute("SELECT pg_wal_lsn_diff(pg_current_wal_lsn(),%s::pg_lsn),pg_total_relation_size('vexdb_hybrid.docs'),pg_total_relation_size('vexdb_hybrid.postings')",(initial[0],)).fetchone()
        state['storage']={'cluster_wal_delta_bytes':int(final[0]),'docs_before':initial[1],'docs_after':final[1],
                          'postings_before':initial[2],'postings_after':final[2]}
        state.update(status='complete',stage='complete',finished=now());report(out,state)
    except BaseException as exc:
        state.update(status='failed',error=str(exc));report(out,state);raise


if __name__=='__main__':main()
