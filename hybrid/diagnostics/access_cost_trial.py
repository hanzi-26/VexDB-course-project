"""Experimental, dataset-independent access routing; never installs into the SDK.

Train only on the existing six calibration folds. SciFact is an already-observed
external check, not a blind test. Routing reads same-statement candidate lengths
and known query terms. All routing/planning overhead is inside timed SQL calls.
"""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,fcntl,hashlib,json,sys,uuid
from collections import Counter
from pathlib import Path
from time import perf_counter
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import numpy as np
import psycopg
from psycopg import sql
import optimize_hybrid as opt
import preserved_execution_trial as perf
from budget_trial import split_queries,digest
from beir_benchmark import load_dataset,tokenize
from evaluate import text_for_doc,vector_literal
from standard_metrics import quality
from sift_concurrency import settings,write_json,now
from hybrid_client import search,SearchOptions,SearchHit
from hybrid_client.server_exact import install_server_exact,uninstall_server_exact,search_server_exact,PLANS
from hybrid_client.original_exact import STATEMENTS
from server_exact_trial import equivalent

NAME='search_access_cost_trial'
SIGNATURE='(floatvector,text[],integer,integer,integer,double precision,text,bigint,text)'
GRID=(0,1,2,4,8,16,32,64,128,256,1024)
OVERHEAD_MS=0.15  # Calibration guard only; actual overhead is measured later.
FEATURE_SQL=STATEMENTS['point'].split('), lexical AS MATERIALIZED (')[0]+''')
 SELECT (SELECT count(*) FROM terms),coalesce(avg(c.doc_len),0),count(*),
 (SELECT coalesce(avg(s.df),0) FROM vexdb_hybrid.bm25_term_stats s
 WHERE s.term=ANY(%(terms)s::text[]) AND s.df>0),
 (SELECT total_len::float8/nullif(n,0) FROM vexdb_hybrid.bm25_corpus_stats)
 FROM candidates c'''


def features(c,q,exclude):
    known,avglen,k,df,avgdl=c.execute(FEATURE_SQL,dict(vector=q[2],terms=q[1],fetch=101,ann=100,
        depth=50,weight=.3,exclude=exclude,category=None),prepare=True).fetchone()
    return dict(input_terms=len(q[1]),known_terms=known,candidate_mean_length=float(avglen),
        candidate_count=k,mean_df=float(df),corpus_avgdl=float(avgdl),
        ratio=float(avglen)/max(known,1),legacy='forward' if len(q[1])>=24 else 'point')


def choose(row,policy):
    f=row['features']
    return 'doc_batch' if f['known_terms'] and f['ratio']<=policy[f['legacy']] else 'original'


def fit(rows):
    """Two thresholds; equal domain weight, asymmetric penalty for regressions."""
    result={}
    for branch in ('point','forward'):
        subset=[r for r in rows if r['features']['legacy']==branch]
        domains=sorted({r['dataset'] for r in subset})
        costs={}
        for threshold in GRID:
            ds=[]
            for d in domains:
                losses=[]
                for r in subset:
                    if r['dataset']!=d:continue
                    base=r['median_ms']['original']
                    selected=choose(r,{branch:threshold})
                    delta=(r['median_ms'][selected]+OVERHEAD_MS)/base-1
                    losses.append(delta+2*max(delta,0))
                ds.append(float(np.mean(losses)))
            costs[threshold]=float(np.mean(ds)) if ds else 0
        result[branch]=min(costs,key=lambda t:(costs[t],t))
    return result


def offline(rows,policy):
    return {d:{'queries':len(rs),'selected_doc_batch':sum(choose(r,policy)=='doc_batch' for r in rs),
        'predicted_latency_ratio_excluding_router':sum(r['median_ms'][choose(r,policy)] for r in rs)/sum(r['median_ms']['original'] for r in rs),
        'median_candidate_length':float(np.median([r['features']['candidate_mean_length'] for r in rs])),
        'median_known_terms':float(np.median([r['features']['known_terms'] for r in rs]))}
        for d in sorted({r['dataset'] for r in rows}) if (rs:=[r for r in rows if r['dataset']==d])}


def router_sql(policy):
    source=(ROOT/'hybrid_client/sql/server_exact_install.sql').read_text()
    bodies={}
    for plan in PLANS:
        func=source.split('CREATE FUNCTION vexdb_hybrid.search_exact_'+plan+'(')[1].split('\n$$;')[0]
        bodies[plan]=func.split('), lexical AS MATERIALIZED (')[1].split('), ranges AS (')[0].strip()
    point=source[source.index('CREATE FUNCTION vexdb_hybrid.search_exact_point('):].split('\n$$;')[0]+'\n$$;\n'
    point=point.replace('search_exact_point(',NAME+'(').replace('d.doc_len FROM pool','d.doc_len,d.tokens FROM pool')
    prefix,rest=point.split('), lexical AS MATERIALIZED (',1)
    _,suffix=rest.split('), ranges AS (',1)
    decision=f'''(SELECT count(*) FROM terms)>0 AND
      coalesce((SELECT avg(c.doc_len) FROM candidates c),0) <=
      (SELECT count(*) FROM terms)*CASE WHEN selected_path='forward'
      THEN {policy['forward']}::float8 ELSE {policy['point']}::float8 END'''
    branch_sql=[]
    for plan in ('point','forward','doc_batch'):
        condition="(SELECT use_batch FROM route)" if plan=='doc_batch' else f"NOT (SELECT use_batch FROM route) AND selected_path='{plan}'"
        # All physical scans are behind a one-time route predicate.
        body=bodies[plan].replace('GROUP BY c.doc_id',f'WHERE {condition} GROUP BY c.doc_id')
        branch_sql.append(body)
    router=prefix+'''), route AS MATERIALIZED (
      SELECT '''+decision+''' AS use_batch
    ), lexical AS MATERIALIZED (
    '''+'\nUNION ALL\n'.join(branch_sql)+ '\n), ranges AS ('+suffix
    router=router.replace("'server_point'", "'cost_'||(CASE WHEN (SELECT use_batch FROM route) THEN 'doc_batch' ELSE selected_path END)")
    return router


def route(c,q,exclude,options):
    params=(q[2],q[1],options.top_k,options.vector_candidates,options.bm25_candidates,
        options.text_weight,None,exclude,options.scoring_path)
    return [SearchHit(*r) for r in c.execute('SELECT * FROM vexdb_hybrid.'+NAME+'(%s::floatvector,%s::text[],%s,%s,%s,%s,%s,%s,%s)',params,prepare=True).fetchall()]


def call(c,q,exclude,options,path):
    if path=='original':hits=search(c,q[2],q[1],exclude_doc_id=exclude,options=options)
    elif path=='adaptive':hits=route(c,q,exclude,options)
    else:hits=search_server_exact(c,q[2],q[1],exclude_doc_id=exclude,options=options,access='doc_batch')
    return [h.doc_id for h in hits]


def regular_contexts():
    for name in opt.BENCHMARKS:
        ids,qs,labels,meta=opt.inputs(name)
        yield name,'vexdb_impact_'+name.replace('-','_')+'_20261203',ids,qs,labels,meta


def calibrate(cfg,out):
    rows=[]
    for name,db,ids,qs,_,_ in regular_contexts():
        excluded={d:i+1 for i,d in enumerate(ids)};cal,_=split_queries(qs)
        with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
            install_server_exact(c)
            try:
                # Use the same outer prepared-plan mode as perf.benchmark().
                perf.configure(c)
                for i,q in enumerate(cal[:32]):
                    ex=excluded.get(q[0]);ref=search(c,q[2],q[1],exclude_doc_id=ex)
                    f=features(c,q,ex);timings={p:[] for p in ('original',*PLANS)}
                    paths=list(timings);paths=paths[i%5:]+paths[:i%5]
                    for p in paths:
                        equivalent(ref,search(c,q[2],q[1],exclude_doc_id=ex) if p=='original' else search_server_exact(c,q[2],q[1],exclude_doc_id=ex,access=p))
                    for repeat in range(5):
                        for p in paths[repeat:]+paths[:repeat]:
                            t=perf_counter()
                            if p=='original':search(c,q[2],q[1],exclude_doc_id=ex)
                            else:search_server_exact(c,q[2],q[1],exclude_doc_id=ex,access=p)
                            timings[p].append((perf_counter()-t)*1000)
                    rows.append(dict(dataset=name,qid=q[0],features=f,raw_ms=timings,
                        median_ms={p:float(np.median(v)) for p,v in timings.items()}))
            finally:
                c.execute('SET default_transaction_read_only=off');uninstall_server_exact(c)
        write_json(out/'calibration.json',rows);print('calibrated',name,flush=True)
    policy=fit(rows)
    frozen={'policy':policy,'fit_only_calibration':True,'used_qrels':False,'feature_policy':'candidate mean token length / known query-term count, with separate original point/forward thresholds',
        'grid':GRID,'overhead_guard_ms':OVERHEAD_MS,'loss':'domain-balanced latency ratio delta + 2*positive delta; prefer lower threshold on ties',
        'calibration_sha256':digest(rows),'calibration_session_plan_cache_mode':'force_generic_plan',
        'training':offline(rows,policy),'leave_one_domain_out':{}}
    for d in opt.BENCHMARKS:
        p=fit([r for r in rows if r['dataset']!=d])
        frozen['leave_one_domain_out'][d]={'policy':p,**offline([r for r in rows if r['dataset']==d],p)[d]}
    write_json(out/'frozen-policy.json',frozen);(out/'router.sql').write_text(router_sql(policy))
    print(json.dumps(frozen,indent=2),flush=True)


def build_scifact(cfg,db):
    docs,queries,labels,meta=load_dataset('scifact',0,0)
    cache=ROOT/'release-artifacts/0.2.0rc1/scifact'
    vectors=np.load(cache/'document-vectors.npy');qvec=np.load(cache/'query-vectors.npy')
    assert len(docs)==len(vectors) and len(queries)==len(qvec)
    with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
        c.execute("CREATE EXTENSION vexdb_lite VERSION '1.11'");c.execute("ALTER EXTENSION vexdb_lite UPDATE TO '1.12'")
        c.execute('SELECT vexdb_hybrid.init_corpus(768)');c.execute('DROP INDEX vexdb_hybrid.docs_embedding_idx')
        with c.cursor() as cur,cur.copy('COPY vexdb_hybrid.docs(doc_id,content,tokens,embedding) FROM STDIN') as cp:
            for i,(d,v) in enumerate(zip(docs,vectors,strict=True),1):
                text=text_for_doc(d);cp.write_row((i,text,tokenize(text),vector_literal(v)))
        c.execute('CREATE INDEX docs_embedding_idx ON vexdb_hybrid.docs USING vexdb_graph(embedding floatvector_cosine_ops) WITH(m=16,ef_construction=128)')
        c.execute('ANALYZE vexdb_hybrid.docs');c.execute('ANALYZE vexdb_hybrid.postings')
    qs=[(q[0],sorted(set(tokenize(q[1]))),json.dumps(v.tolist())) for q,v in zip(queries,qvec,strict=True)]
    return 'scifact',db,[d['docid'] for d in docs],qs,labels,meta


def save(out,state):
    write_json(out/'summary.json',state)


def evaluate(cfg,out):
    frozen=json.loads((out/'frozen-policy.json').read_text());assert digest(json.loads((out/'calibration.json').read_text()))==frozen['calibration_sha256']
    ddl=(out/'router.sql').read_text();assert ddl==router_sql(frozen['policy'])
    state={'status':'running','started':now(),'policy':frozen['policy'],'router_sha256':hashlib.sha256(ddl.encode()).hexdigest(),
        'protocol':'Six previously-used held-out development folds plus previously-observed SciFact. No evaluation-based refitting. Three rotated rounds, 512 closed-loop requests per method, 1/16 clients. Fixed ANN100/BM25-50/ef100/weight0.3. Timing includes router, feature computation, SQL, driver, transport; excludes tokenization/embedding.',
        'calibration_session_plan_cache_mode':frozen.get('calibration_session_plan_cache_mode','force_custom_plan'),
        'timing_session_plan_cache_mode':'force_generic_plan',
        'quality':{},'runs':[],'cleanup_failures':[],'stable_release_approved':False}
    save(out,state);own='cost_scifact_'+uuid.uuid4().hex[:10];created=False
    try:
        contexts=list(regular_contexts())
        with psycopg.connect(**cfg,dbname='postgres',autocommit=True) as c:
            c.execute(sql.SQL('CREATE DATABASE {} TEMPLATE template0').format(sql.Identifier(own)));created=True
        contexts.append(build_scifact(cfg,own))
        for name,db,ids,qs,labels,_ in contexts:
            if name!='scifact':_,qs=split_queries(qs)
            excluded={d:i+1 for i,d in enumerate(ids)};ref={};scores=[];routes=Counter();fs=[]
            target=out/name;target.mkdir(exist_ok=True)
            with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
                install_server_exact(c)
                try:
                    with c.transaction():c.execute(ddl,prepare=False)
                    perf.configure(c)
                    for q in qs:
                        ex=excluded.get(q[0]);base=search(c,q[2],q[1],exclude_doc_id=ex);new=route(c,q,ex,SearchOptions());equivalent(base,new)
                        ref[q[0]]=[h.doc_id for h in base];scores.append(quality([ids[h.doc_id-1] for h in base],labels[q[0]]))
                        if new:routes[new[0].retrieval_path]+=1
                        fs.append(dict(qid=q[0],**features(c,q,ex)))
                    state['quality'][name]={'verified_queries':len(qs),'ndcg@10':float(np.mean([v[0] for v in scores])),
                        'recall@10':float(np.mean([v[1] for v in scores])),'routes':dict(routes)}
                    write_json(target/'rankings.json',ref);write_json(target/'features.json',fs);save(out,state)
                    perf.retrieve=call
                    for clients in (1,16):
                        for repeat in range(3):
                            paths=['original','doc_batch','adaptive'];paths=paths[repeat:]+paths[:repeat]
                            for path in paths:
                                run=perf.benchmark(cfg,db,qs,excluded,SearchOptions(),path,clients,512);raw=run.pop('raw')
                                assert all(r['ids']==ref[r['qid']] for r in raw)
                                file=f'{name}/{path}-c{clients}-r{repeat}.json';write_json(out/file,raw)
                                state['runs'].append(dict(dataset=name,clients=clients,repeat=repeat,path=path,raw_file=file,**run));save(out,state)
                                print(name,clients,repeat,path,round(run['qps'],1),flush=True)
                finally:
                    c.execute('SET default_transaction_read_only=off')
                    c.execute('DROP FUNCTION IF EXISTS vexdb_hybrid.'+NAME+SIGNATURE);uninstall_server_exact(c)
        state.update(status='complete',finished=now())
    except BaseException as exc:
        state.update(status='failed',error=repr(exc));raise
    finally:
        if created:
            with psycopg.connect(**cfg,dbname='postgres',autocommit=True) as c:c.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(own)))
            state['scifact_cleanup']='owned fixture dropped'
        save(out,state)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--stage',choices=('calibrate','evaluate'),required=True);args=p.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.stage=='calibrate':
        assert not (out/'calibration.json').exists(),'retain previous evidence; use a fresh output directory'
        (out/'experiment-source.py').write_bytes(Path(__file__).read_bytes());calibrate(settings(),out)
    else:
        assert not (out/'summary.json').exists(),'retain previous evaluation; use a new experiment for changes'
        evaluate(settings(),out)


if __name__=='__main__':main()
