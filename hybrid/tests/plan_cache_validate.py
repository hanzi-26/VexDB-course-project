"""Final isolated API/RLS/role-cache/write validation of the cache prototype."""
import sys,json,uuid,time,threading,argparse,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks'),str(ROOT/'diagnostics')]
import psycopg
from psycopg import sql
from hybrid_client import SearchHit
from server_exact_trial import equivalent
from sift_concurrency import settings,write_json,now

SIG='(public.floatvector,text[],integer,integer,integer,double precision,text,bigint,text)'
NAME='search_cached_final_trial'


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--seconds',type=int,default=120);args=p.parse_args();assert args.seconds>=60
 out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
 cfg=settings();suffix=uuid.uuid4().hex[:10];db='cache_final_'+suffix;roles=['cache_even_'+suffix,'cache_odd_'+suffix];made=[];created=False
 state={'status':'running','started':now(),'api_pairs':0,'invalid_pairs':0,'reader_transactions':0,'writer_commits':0,'errors':[],'seconds':args.seconds,'stable_release_approved':False}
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
   state['original_sha256']=hashlib.sha256(ddl.encode()).hexdigest();(out/'clone.sql').write_text(clone);c.execute(clone,prepare=False)
   c.execute('SET jit=off');c.execute('SET vexdb.ef_search=100')
   def cases(parity=None):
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
   c.execute('DROP FUNCTION vexdb_hybrid.'+NAME+SIG);assert invoke(c,'search',base())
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
