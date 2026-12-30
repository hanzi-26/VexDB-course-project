"""Final isolated API/RLS/role-cache/write validation of the cache prototype."""
import sys,json,uuid,time,threading,argparse,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
if '--installed' not in sys.argv:sys.path.insert(0,str(ROOT))
import psycopg
from psycopg import sql
from hybrid_client import SearchHit
from datetime import datetime,timezone

def now():return datetime.now(timezone.utc).isoformat()
def write_json(p,s):p.write_text(json.dumps(s,indent=2)+'\n')
def settings():
 password=__import__('os').environ.get('POSTGRES_PASSWORD')
 if not password:
  for line in (ROOT/'.vexdb-pg18.env').read_text().splitlines():
   if line.startswith('POSTGRES_PASSWORD='):password=line.split('=',1)[1].strip().strip('"'+"'")
 return dict(host='127.0.0.1',port=15433,user='postgres',password=password)
def equivalent(a,b):
 assert [h.doc_id for h in a]==[h.doc_id for h in b]
 for x,y in zip(a,b):
  assert (x.bm25_evaluated,x.candidate_count)==(y.bm25_evaluated,y.candidate_count)
  assert all(abs(getattr(x,k)-getattr(y,k))<1e-10 for k in ('bm25_score','vector_distance','hybrid_score'))

SIG='(public.floatvector,text[],integer,integer,integer,double precision,text,bigint,text)'
NAME='search_cached_final_trial'


def main():
 global NAME
 p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--seconds',type=int,default=120);p.add_argument('--public-api',action='store_true');p.add_argument('--installed',action='store_true');p.add_argument('--balanced',action='store_true');args=p.parse_args();assert args.seconds>=60
 if args.balanced:
  args.public_api=True
  from hybrid_client.balanced import BalancedPolicy,install_balanced,uninstall_balanced,search_balanced,_DDL
  approval=dict(policy=BalancedPolicy({'test'}),context_id='test')
  long_terms=['common','rare']+['oov'+str(i) for i in range(22)]
 if args.public_api:NAME='search_plan_cached'
 out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
 cfg=settings();suffix=uuid.uuid4().hex[:10];db='cache_final_'+suffix;roles=['cache_even_'+suffix,'cache_odd_'+suffix];made=[];created=False
 state={'status':'running','started':now(),'api_pairs':0,'invalid_pairs':0,'reader_transactions':0,'writer_commits':0,'errors':[],'seconds':args.seconds,'stable_release_approved':False}
 state.update(balanced=args.balanced,module=__import__('hybrid_client').__file__,balanced_pairs=0)
 stop=threading.Event();lock=threading.Lock()
 def save():write_json(out/'summary.json',state)
 def invoke(c,name,params):return [SearchHit(*r) for r in c.execute('SELECT * FROM vexdb_hybrid.'+name+'(%s::floatvector,%s::text[],%s,%s,%s,%s,%s,%s,%s)',params,prepare=True).fetchall()]
 def pair(c,params,parity=None):
  a=invoke(c,'search',params);b=invoke(c,NAME,params);equivalent(a,b)
  if parity is not None:assert all(h.doc_id%2==parity for h in b)
  state['api_pairs']+=1
 def base(**kwargs):
  d=dict(v='[1,.08,.1]',terms=['common','rare'],k=10,n=60,m=32,w=.3,cat=None,ex=1,path='auto');d.update(kwargs)
  return tuple(d[k] for k in ('v','terms','k','n','m','w','cat','ex','path'))
 save();(out/'source.py').write_bytes(Path(__file__).read_bytes())
 try:
  with psycopg.connect(**cfg,dbname='postgres',autocommit=True) as c:
   c.execute(sql.SQL('CREATE DATABASE {} TEMPLATE template0').format(sql.Identifier(db)));created=True
   for role in roles:c.execute(sql.SQL('CREATE ROLE {} NOLOGIN').format(sql.Identifier(role)));made.append(role)
  with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
   c.execute("CREATE EXTENSION vexdb_lite VERSION '1.11'");c.execute("ALTER EXTENSION vexdb_lite UPDATE TO '1.12'");c.execute('SELECT vexdb_hybrid.init_corpus(3)')
   for i in range(1,241):c.execute('INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding,category) VALUES(%s,%s,%s,%s::floatvector,%s)',(i,'final',['common']+['rare']*(i%4),json.dumps([1.,i*.001,.1]),'even' if i%2==0 else 'odd'))
   ddl=c.execute("SELECT pg_get_functiondef('vexdb_hybrid.search"+SIG+"'::regprocedure)").fetchone()[0];assert ddl.count('force_custom_plan')==1
   clone=ddl.replace('CREATE OR REPLACE FUNCTION vexdb_hybrid.search(','CREATE FUNCTION vexdb_hybrid.'+NAME+'(',1).replace('force_custom_plan','force_generic_plan',1)
   state['original_sha256']=hashlib.sha256(ddl.encode()).hexdigest();(out/'clone.sql').write_text(clone)
   if args.public_api:
    from hybrid_client.plan_cache import install_plan_cache,uninstall_plan_cache,search_with_plan_cache,PlanCachePolicy
    for alteration in ('VOLATILE',"SET plan_cache_mode TO 'force_generic_plan'"):
     try:
      with c.transaction():
       c.execute('ALTER FUNCTION vexdb_hybrid.search'+SIG+' '+alteration)
       install_plan_cache(c)
     except ValueError:state['unrecognized_contract_rejections']=state.get('unrecognized_contract_rejections',0)+1
     else:raise AssertionError('modified contract accepted')
    install_plan_cache(c)
    if args.balanced:
     install_balanced(c)
     (out/'balanced.sql').write_text(_DDL)
    try:
     with c.transaction():install_plan_cache(c)
    except psycopg.errors.DuplicateFunction:state['duplicate_install_rejected']=True
    else:raise AssertionError('duplicate installation replaced function')
   else:c.execute(clone,prepare=False)
   c.execute('SET jit=off');c.execute('SET vexdb.ef_search=100')
   def cases(parity=None):
    if args.balanced:
     for terms in (None,[],['missing'],['common','rare'],long_terms[:-1]+['common'],long_terms,long_terms+['more']):
      for ex in (None,1,2**40):
       a=invoke(c,'search',base(n=100,m=50,terms=terms,ex=ex))
       b=search_balanced(c,'[1,.08,.1]',terms,exclude_doc_id=ex,**approval)
       assert a==b
       if parity is not None:assert all(h.doc_id%2==parity for h in b)
       state['balanced_pairs']+=1
    for terms in (None,[],['missing'],['common','common','rare'],['common']+['oov'+str(i) for i in range(30)]):
     for w,m in ((0.,0),(.3,1),(.3,32),(1.,60)):
      for cat in (None,'even','odd','missing'):
       for path in ('auto','point','forward'):pair(c,base(terms=terms,w=w,m=m,cat=cat,path=path),parity)
    for k,n,m in ((1,1,0),(1,2,2),(10,10,10),(10,2000,2000)):pair(c,base(k=k,n=n,m=m),parity)
   cases()
   for kwargs in ({'v':None},{'v':'[0,0,0]'}, {'v':'[NaN,0,0]'},{'v':'[Infinity,0,0]'},{'v':'[1,0]'},{'v':'bad'},{'k':0},{'n':2001},{'m':61},{'w':-1},{'w':float('nan')},{'path':'invalid'}):
    errors=[]
    for name in ('search',NAME):
     try:
      with c.transaction():invoke(c,name,base(**kwargs))
     except psycopg.Error as e:errors.append(e.sqlstate)
     else:raise AssertionError('invalid request accepted')
    assert errors[0]==errors[1];state['invalid_pairs']+=1
   if args.balanced:
    for vector in (None,'[0,0,0]','[NaN,0,0]','[Infinity,0,0]','[1,0]','bad'):
     errors=[]
     for specialized in (False,True):
      try:
       with c.transaction():
        if specialized:c.execute('SELECT * FROM vexdb_hybrid.search_balanced(%s::floatvector,NULL,NULL)',(vector,))
        else:invoke(c,'search',base(v=vector,n=100,m=50))
      except psycopg.Error as e:errors.append(e.sqlstate)
      else:raise AssertionError('invalid vector accepted')
     assert errors[0]==errors[1]
    state['balanced_invalid_pairs']=6
   c.execute('ALTER TABLE vexdb_hybrid.docs ENABLE ROW LEVEL SECURITY')
   for role,parity in zip(roles,(0,1)):
    c.execute(sql.SQL('GRANT USAGE ON SCHEMA public,vexdb_hybrid TO {}').format(sql.Identifier(role)))
    c.execute(sql.SQL('GRANT SELECT ON ALL TABLES IN SCHEMA vexdb_hybrid TO {}').format(sql.Identifier(role)))
    c.execute(sql.SQL('CREATE POLICY {} ON vexdb_hybrid.docs TO {} USING(doc_id%2={})').format(sql.Identifier(role),sql.Identifier(role),sql.Literal(parity)))
   # Reuse owner-warmed prepared calls across both restricted roles and owner.
   for role,parity in zip(roles,(0,1)):
    c.execute(sql.SQL('SET ROLE {}').format(sql.Identifier(role)));cases(parity);c.execute('RESET ROLE')
   cases();save()
  def reader(i):
   try:
    with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
     c.execute('SET jit=off');c.execute('SET vexdb.ef_search=100');c.execute('SET statement_timeout=10000')
     if i<2:c.execute(sql.SQL('SET ROLE {}').format(sql.Identifier(roles[i])))
     j=0
     while not stop.is_set():
      with c.transaction():
       c.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
       if args.balanced:
        terms=long_terms if j%2 else ['common','rare']
        a=invoke(c,'search',base(n=100,m=50,terms=terms))
        b=search_balanced(c,'[1,.08,.1]',terms,exclude_doc_id=1,**approval)
        assert a==b
       else:
        params=base(cat=(None,'even','odd')[j%3]);a=invoke(c,'search',params);b=invoke(c,NAME,params);equivalent(a,b)
       if i<2:assert all(h.doc_id%2==i for h in b)
      with lock:state['reader_transactions']+=1
      j+=1
   except BaseException as e:
    with lock:state['errors'].append({'reader':i,'error':repr(e)})
    stop.set()
  def writer():
   try:
    with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
     c.execute('SET statement_timeout=10000');i=0
     while not stop.is_set():
      c.execute('UPDATE vexdb_hybrid.docs SET tokens=%s WHERE doc_id=%s',(['common']+['rare']*(i%5),i%64+1));i+=1
      with lock:state['writer_commits']+=1
      stop.wait(.01)
   except BaseException as e:
    with lock:state['errors'].append({'writer':True,'error':repr(e)})
    stop.set()
  threads=[threading.Thread(target=reader,args=(i,)) for i in range(4)]+[threading.Thread(target=writer)]
  start=time.monotonic()
  for t in threads:t.start()
  while time.monotonic()-start<args.seconds and not stop.wait(2):
   with lock:save()
  stop.set()
  for t in threads:t.join(timeout=30)
  assert not any(t.is_alive() for t in threads);assert not state['errors'],state['errors']
  assert state['reader_transactions']>=100 and state['writer_commits']>=100
  with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
   assert c.execute('SELECT count(*),sum(doc_len) FROM vexdb_hybrid.docs').fetchone()==c.execute('SELECT n,total_len FROM vexdb_hybrid.bm25_corpus_stats').fetchone()
   assert c.execute('SELECT count(*) FROM vexdb_hybrid.bm25_term_stats s FULL JOIN (SELECT term,count(*) AS df FROM vexdb_hybrid.postings GROUP BY term) p USING(term) WHERE s.df IS DISTINCT FROM p.df').fetchone()[0]==0
   if args.public_api:
    policy=PlanCachePolicy({'approved'})
    reference=invoke(c,'search',base(n=100,m=50))
    equivalent(reference,search_with_plan_cache(c,'[1,.08,.1]',['common','rare'],policy=policy,context_id='approved',exclude_doc_id=1))
    if args.balanced:uninstall_balanced(c)
    uninstall_plan_cache(c)
    equivalent(reference,search_with_plan_cache(c,'[1,.08,.1]',['common','rare'],policy=policy,context_id='unknown',exclude_doc_id=1))
    try:
     with c.transaction():search_with_plan_cache(c,'[1,.08,.1]',['common'],policy=policy,context_id='approved')
    except psycopg.errors.UndefinedFunction:state['missing_function_not_retried']=True
    else:raise AssertionError('missing function silently retried')
   else:c.execute('DROP FUNCTION vexdb_hybrid.'+NAME+SIG)
   assert invoke(c,'search',base())
  state.update(status='passed',finished=now(),scope='Synthetic3D correctness/RLS write stress; not latency or production capacity certification')
 except BaseException as e:state.update(status='failed',error=repr(e));raise
 finally:
  stop.set()
  with psycopg.connect(**cfg,dbname='postgres',autocommit=True) as c:
   if created:c.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(db)))
   for role in made:c.execute(sql.SQL('DROP ROLE {}').format(sql.Identifier(role)))
  state['cleanup']='owned database and both roles dropped';save()
 print(json.dumps(state))


if __name__=='__main__':main()
