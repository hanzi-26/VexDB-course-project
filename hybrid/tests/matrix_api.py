"""Installed-wheel integration test using only the declared psycopg dependency."""
import json,os,uuid,sys
import psycopg
from psycopg import sql
from hybrid_client import search,SearchOptions
from hybrid_client.server_exact import install_server_exact,uninstall_server_exact,search_server_exact,PLANS
cfg=dict(host=os.environ.get('PGHOST','127.0.0.1'),port=int(os.environ.get('PGPORT','5432')),user=os.environ.get('PGUSER','postgres'),password=os.environ['POSTGRES_PASSWORD'])
db='release_matrix_'+uuid.uuid4().hex[:10];created=False;cases=0
try:
 with psycopg.connect(**cfg,dbname='postgres',autocommit=True) as c:c.execute(sql.SQL('CREATE DATABASE {} TEMPLATE template0').format(sql.Identifier(db)));created=True
 with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
  c.execute("CREATE EXTENSION vexdb_lite VERSION '1.11'");c.execute("ALTER EXTENSION vexdb_lite UPDATE TO '1.12'");c.execute('SELECT vexdb_hybrid.init_corpus(3)')
  for i in range(1,65):c.execute('INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding,category) VALUES(%s,%s,%s,%s::floatvector,%s)',(i,'test',['common']+['rare']*(i%4),json.dumps([1.,i*.01,.1]),'even' if i%2==0 else 'odd'))
  install_server_exact(c)
  try:
   with c.transaction():install_server_exact(c)
  except psycopg.errors.DuplicateFunction:cases+=1
  else:raise AssertionError('duplicate installation succeeded')
  for weight,depth in ((0.,0),(.3,32),(1.,50)):
   options=SearchOptions(vector_candidates=60,bm25_candidates=depth,text_weight=weight)
   for terms in ([],['common'],['common','rare','rare'],['absent']+['x'+str(j) for j in range(30)]):
    for category in (None,'even','missing'):
     kwargs=dict(options=options,category=category,exclude_doc_id=1)
     ref=search(c,'[1,.1,.1]',terms,**kwargs)
     for plan in PLANS:
      found=search_server_exact(c,'[1,.1,.1]',terms,access=plan,**kwargs)
      assert [h.doc_id for h in ref]==[h.doc_id for h in found]
      for a,b in zip(ref,found):
       assert (a.bm25_evaluated,a.candidate_count)==(b.bm25_evaluated,b.candidate_count)
       assert all(abs(getattr(a,k)-getattr(b,k))<1e-10 for k in ('bm25_score','vector_distance','hybrid_score'))
      cases+=1
  uninstall_server_exact(c);assert search(c,'[1,.1,.1]',['common']);cases+=1
  from hybrid_client.plan_cache import install_plan_cache,uninstall_plan_cache,search_with_plan_cache,PlanCachePolicy
  policy=PlanCachePolicy({'matrix'})
  install_plan_cache(c)
  try:
   with c.transaction():install_plan_cache(c)
  except psycopg.errors.DuplicateFunction:cases+=1
  else:raise AssertionError('plan-cache duplicate installation replaced function')
  for terms in ([],['common'],['common','rare'],['common']+['oov'+str(i) for i in range(30)]):
   a=search(c,'[1,.1,.1]',terms,exclude_doc_id=1)
   b=search_with_plan_cache(c,'[1,.1,.1]',terms,policy=policy,context_id='matrix',exclude_doc_id=1)
   assert a==b;cases+=1
  uninstall_plan_cache(c)
  for kw in ({'context_id':'unknown'},{'context_id':'matrix','category':'even'},{'context_id':'matrix','options':SearchOptions(text_weight=1.)}):
   assert search_with_plan_cache(c,'[1,.1,.1]',['common'],policy=policy,**kw);cases+=1
  try:
   with c.transaction():search_with_plan_cache(c,'[1,.1,.1]',['common'],policy=policy,context_id='matrix')
  except psycopg.errors.UndefinedFunction:cases+=1
  else:raise AssertionError('missing optional function silently retried')

  from hybrid_client.balanced import install_balanced, uninstall_balanced, BalancedPolicy, search_balanced
  approval=dict(policy=BalancedPolicy({'matrix'}),context_id='matrix')
  install_balanced(c)
  try:
   with c.transaction():install_balanced(c)
  except psycopg.errors.DuplicateFunction:cases+=1
  else:raise AssertionError('duplicate specialization installed')
  for n in (0,1,22,23,24,25,38):
   terms=(['common']+['oov'+str(i) for i in range(n-1)] if n else [])
   if n:terms+=['common']*4
   for excluded in (None,1,2**40):
    ref=search(c,'[1,.1,.1]',terms,exclude_doc_id=excluded)
    got=search_balanced(c,'[1,.1,.1]',terms,exclude_doc_id=excluded,**approval)
    assert ref==got
    assert all(x.retrieval_path==('ann_window_forward' if n>=24 else 'ann_window_point') for x in got)
    cases+=1
  uninstall_balanced(c)
  for kw in ({'category':'even'},{'options':SearchOptions(text_weight=1.)},{'options':SearchOptions(top_k=1)}):
   assert search_balanced(c,'[1,.1,.1]',['common'],**approval,**kw)==search(c,'[1,.1,.1]',['common'],**kw)
   cases+=1
  try:
   with c.transaction():search_balanced(c,'[1,.1,.1]',[],**approval)
  except psycopg.errors.UndefinedFunction:cases+=1
  else:raise AssertionError('missing specialization silently retried')

 print(json.dumps({'status':'passed','python':sys.version,'machine':__import__('platform').machine(),'cases':cases,'wheel':__import__('hybrid_client').__file__}))
finally:
 if created:
  with psycopg.connect(**cfg,dbname='postgres',autocommit=True) as c:c.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(db)))
