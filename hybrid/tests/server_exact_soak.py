"""Isolated concurrent-read/token-update consistency test; no capacity claim."""
from pathlib import Path
import sys,json,time,threading,uuid
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks'),str(ROOT/'diagnostics')]
import psycopg
from psycopg import sql
from sift_concurrency import settings,write_json
from hybrid_client import search
from hybrid_client.server_exact import install_server_exact,search_server_exact,PLANS
from original_exact_trial import equivalent


def main():
    cfg=settings();db='vexdb_release_'+uuid.uuid4().hex[:12];out=ROOT/'release-artifacts/0.2.0rc1/soak.json'
    state={'status':'running','database':db,'seconds_requested':120,'scope':'4 readers, 1 token-only writer, repeatable-read score/rank equivalence; synthetic 3D fixture; not production throughput','reader_transactions':0,'writer_transactions':0,'errors':[]}
    write_json(out,state);created=False;stop=threading.Event();lock=threading.Lock()
    try:
        with psycopg.connect(**cfg,dbname='postgres',autocommit=True) as c:
            c.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(db)));created=True
        with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
            c.execute("CREATE EXTENSION vexdb_lite VERSION '1.11'");c.execute("ALTER EXTENSION vexdb_lite UPDATE TO '1.12'")
            c.execute('SELECT vexdb_hybrid.init_corpus(3)')
            for i in range(1,241):c.execute("INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding) VALUES(%s,'release',%s,%s::floatvector)",(i,['common','release']+['repeat']*(i%5),json.dumps([1.,i*.001,.1])))
            install_server_exact(c);state['postgres']=c.execute('SELECT version()').fetchone()[0]
        def reader(worker):
            try:
                with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
                    c.execute("SET default_transaction_isolation='repeatable read'");c.execute('SET jit=off');c.execute('SET vexdb.ef_search=100');c.execute('SET statement_timeout=10000')
                    while not stop.is_set():
                        with c.transaction():
                            ref=search(c,'[1,.08,.1]',['common','release','cycling'])
                            for plan in PLANS:equivalent(ref,search_server_exact(c,'[1,.08,.1]',['common','release','cycling'],access=plan))
                        with lock:state['reader_transactions']+=1
            except BaseException as exc:
                with lock:state['errors'].append({'reader':worker,'error':repr(exc)})
                stop.set()
        def writer():
            try:
                with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
                    i=0;c.execute('SET statement_timeout=10000')
                    while not stop.is_set():
                        c.execute('UPDATE vexdb_hybrid.docs SET tokens=%s WHERE doc_id=%s',(['common','release']+['cycling']*(i%4+1),i%20+1));i+=1
                        with lock:state['writer_transactions']+=1
                        stop.wait(.01)
            except BaseException as exc:
                with lock:state['errors'].append({'writer':True,'error':repr(exc)})
                stop.set()
        threads=[threading.Thread(target=reader,args=(i,)) for i in range(4)]+[threading.Thread(target=writer)]
        start=time.monotonic()
        for t in threads:t.start()
        while time.monotonic()-start<120 and not stop.wait(2):
            with lock:write_json(out,state)
        stop.set()
        for t in threads:t.join(timeout=30)
        assert not any(t.is_alive() for t in threads),'worker did not exit'
        state['elapsed_seconds']=time.monotonic()-start
        assert not state['errors'],state['errors']
        assert state['reader_transactions']>=100 and state['writer_transactions']>=100
        state['status']='passed'
    except BaseException as exc:
        state.update(status='failed',error=repr(exc));raise
    finally:
        stop.set()
        if created:
            with psycopg.connect(**cfg,dbname='postgres',autocommit=True) as c:c.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(db)))
            state['cleanup']='own fixture database dropped'
        write_json(out,state)
    print(json.dumps(state))


if __name__=='__main__':main()
