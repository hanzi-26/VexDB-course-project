"""Instrument identical prepared scoring SQL; not throughput measurements."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,argparse,re,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import psycopg
from psycopg import sql
import optimize_hybrid as opt
from budget_trial import split_queries
from sift_concurrency import settings,write_json
from hybrid_client import search,SearchHit
from hybrid_client.plan_cache import _BODY
from server_exact_trial import equivalent


def shape(node):
 return {**{k:node[k] for k in ('Node Type','Relation Name','Index Name','Actual Loops','Actual Rows','Shared Hit Blocks','Shared Read Blocks') if k in node},
  'filter_present':'Filter' in node,'one_time_filter_present':'One-Time Filter' in node,'children':[shape(x) for x in node.get('Plans',[])]}


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
 statement=_BODY.split('RETURN QUERY',1)[1].rsplit('END;',1)[0].strip()
 names=('query_vector','clean_terms','top_k','vector_candidates','bm25_candidates','text_weight','category_filter','exclude_doc_id','selected_path')
 mapping={name:'$'+str(i) for i,name in enumerate(names,1)}
 statement=re.sub(r'\b('+ '|'.join(names)+r')\b',lambda m:mapping[m[0]],statement)
 rows=[]
 for dataset in ('nfcorpus','arguana'):
  ids,qs,_,_=opt.inputs(dataset);qs,_=split_queries(qs);excluded={d:i+1 for i,d in enumerate(ids)}
  with psycopg.connect(**settings(),dbname='vexdb_impact_'+dataset+'_20261203',autocommit=True) as c:
   opt.configure(c)
   for mode in ('custom','generic'):
    c.execute('PREPARE mechanism_'+mode+'(public.floatvector,text[],integer,integer,integer,double precision,text,bigint,text) AS '+statement,prepare=False)
   for q in qs[:4]:
    reference=search(c,q[2],q[1],exclude_doc_id=excluded.get(q[0]))
    args=(q[2],q[1],10,100,50,.3,None,excluded.get(q[0]),'forward' if len(q[1])>=24 else 'point')
    for mode in ('custom','generic'):
     c.execute('SET plan_cache_mode=force_'+mode+'_plan')
     execute=sql.SQL('EXECUTE {} ({})').format(sql.Identifier('mechanism_'+mode),sql.SQL(',').join(sql.Literal(x) for x in args))
     actual=[SearchHit(*r) for r in c.execute(execute,prepare=False).fetchall()];equivalent(reference,actual)
     for repeat in range(5):
      plan=c.execute(sql.SQL('EXPLAIN (ANALYZE,BUFFERS,FORMAT JSON,TIMING OFF) ')+execute,prepare=False).fetchone()[0][0]
      if repeat<2:continue
      rows.append({'dataset':dataset,'qid':q[0],'mode':mode,'repeat':repeat-2,'planning_ms':plan['Planning Time'],'execution_ms':plan['Execution Time'],'plan':shape(plan['Plan'])})
   c.execute('DEALLOCATE mechanism_custom');c.execute('DEALLOCATE mechanism_generic')
 write_json(out/'measurements.json',{'sql_sha256':hashlib.sha256(statement.encode()).hexdigest(),'rows':rows,'scope':'Extract original RETURN QUERY; identical9-parameter prepared SQL, custom versus generic. Instrumented EXPLAIN excludes outer PLpgSQL/driver time. Not QPS evidence; plans may differ.'})
 print('mechanism samples',len(rows))


if __name__=='__main__':main()
