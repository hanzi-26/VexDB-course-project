"""Independent BM25 reference, DML, rollback and dump/restore for impact recall."""
from collections import Counter
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import psycopg
from psycopg import sql
from hybrid_client.impact import install_impact,uninstall_impact,search_impact,inspect_impact,ImpactOptions
from sift_concurrency import settings,write_json


def audit(c):
    bad=c.execute('SELECT count(*) FROM vexdb_hybrid.postings p JOIN vexdb_hybrid.docs d USING(doc_id) '
        'WHERE p.impact_doc_len<>d.doc_len OR abs(p.impact_norm-1.2*(.25+.75*d.doc_len/'
        '(SELECT anchor_avgdl FROM vexdb_hybrid.impact_settings)))>1e-10').fetchone()[0]
    assert bad==0
    total=c.execute('SELECT count(*),coalesce(sum(doc_len),0) FROM vexdb_hybrid.docs').fetchone()
    assert total==c.execute('SELECT n,total_len FROM vexdb_hybrid.bm25_corpus_stats').fetchone()
    assert c.execute('SELECT count(*) FROM vexdb_hybrid.bm25_term_stats s FULL JOIN '
        '(SELECT term,count(*) AS df FROM vexdb_hybrid.postings GROUP BY term) p USING(term) '
        'WHERE s.df IS DISTINCT FROM p.df').fetchone()[0]==0


def verify(c,terms):
    opts=ImpactOptions(ann_candidates=10,lexical_candidates=8,max_terms=3,per_term=8,text_weight=.5,fusion='rrf')
    rows=inspect_impact(c,'[1,0,0]',terms,options=opts)
    n,length=c.execute('SELECT n,total_len FROM vexdb_hybrid.bm25_corpus_stats').fetchone()
    df=dict(c.execute('SELECT term,df FROM vexdb_hybrid.bm25_term_stats WHERE term=ANY(%s)',(sorted(set(terms)),)).fetchall())
    for d,distance,bm,ann,lex,score,reads in rows:
        assert reads<=opts.max_terms*(opts.per_term+1)
        if lex:
            tokens,dl=c.execute('SELECT tokens,doc_len FROM vexdb_hybrid.docs WHERE doc_id=%s',(d,)).fetchone()
            tf=Counter(tokens);avg=length/n
            expected=sum(math.log(1+(n-v+.5)/(v+.5))*tf[t]*2.2/(tf[t]+1.2*(.25+.75*dl/avg)) for t,v in sorted(df.items()))
            assert abs(expected-bm)<1e-10,(d,bm,expected)
    assert [r[0] for r in rows[:10]]==search_impact(c,'[1,0,0]',terms,options=opts)
    return rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-id',default='20261203');args=parser.parse_args()
    if not args.run_id.replace('_','').isalnum():raise ValueError('invalid run id')
    cfg=settings();db='vexdb_impact_validation_'+args.run_id;restored=db+'_restore'
    out=ROOT/'diagnostics/results'/('impact-validation-'+args.run_id);out.mkdir(exist_ok=True)
    state={'status':'running','checks':{}};write_json(out/'summary.json',state)
    try:
        with psycopg.connect(**cfg,dbname='postgres',autocommit=True) as admin:
            for name in (db,restored):
                admin.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))
        with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
            c.execute("CREATE EXTENSION vexdb_lite VERSION '1.11'")
            c.execute("ALTER EXTENSION vexdb_lite UPDATE TO '1.12'")
            c.execute('SELECT vexdb_hybrid.init_corpus(3)')
            for i in range(1,25):
                vec='[0.8,0.6,0]' if i==24 else json.dumps([1.,i*.01,0.])
                words=['ZX900','timeout','timeout'] if i==24 else ['common','doc'+str(i)]
                c.execute('INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding) VALUES(%s,%s,%s,%s::floatvector)',(i,'document '+str(i),words,vec))
            try:
                with c.transaction():
                    install_impact(c)
                    raise RuntimeError('intentional installation rollback')
            except RuntimeError:pass
            assert c.execute("SELECT to_regclass('vexdb_hybrid.impact_settings')").fetchone()[0] is None
            install_impact(c);state['checks']['atomic_install']=True
            for statement in ('SET jit=off','SET plan_cache_mode=force_generic_plan','SET enable_seqscan=off','SET vexdb.ef_search=100'):
                c.execute(statement)
            audit(c)
            rows=verify(c,['ZX900','timeout']);assert any(r[0]==24 and r[4] and not r[3] for r in rows)
            assert 24 in [r[0] for r in rows[:10]]
            state['checks']['independent_lexical_rescue']=True
            for terms in ([],['__missing__'],['timeout'],['timeout','timeout','ZX900'],['ZX900']+[f'long_{i}' for i in range(30)]):verify(c,terms)
            state['checks']['exact_bm25_and_duplicate_empty_terms']=True
            c.execute("INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding) VALUES(25,'new',ARRAY['ZX900','new'],'[.9,.4,0]')")
            c.execute("UPDATE vexdb_hybrid.docs SET tokens=ARRAY['ZX900','new','new','new'] WHERE doc_id=25")
            audit(c);verify(c,['ZX900','new'])
            try:
                with c.transaction():
                    c.execute("UPDATE vexdb_hybrid.docs SET tokens=ARRAY['rollback'] WHERE doc_id=25")
                    raise RuntimeError('intentional write rollback')
            except RuntimeError:pass
            assert not c.execute("SELECT 1 FROM vexdb_hybrid.postings WHERE term='rollback'").fetchone()
            c.execute('DELETE FROM vexdb_hybrid.docs WHERE doc_id=25');audit(c)
            state['checks']['insert_update_delete_rollback']=True
        dump=subprocess.run(['docker','exec','vexdb-hybrid-pg18','pg_dump','-U','postgres','-Fc','-d',db],check=True,capture_output=True).stdout
        with psycopg.connect(**cfg,dbname=restored,autocommit=True) as c:
            c.execute("CREATE EXTENSION vexdb_lite VERSION '1.11'");c.execute("ALTER EXTENSION vexdb_lite UPDATE TO '1.12'")
        subprocess.run(['docker','exec','-i','vexdb-hybrid-pg18','pg_restore','-U','postgres','--exit-on-error','-d',restored],input=dump,check=True,capture_output=True)
        with psycopg.connect(**cfg,dbname=restored,autocommit=True) as c:
            audit(c);verify(c,['ZX900','timeout'])
            c.execute("INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding) VALUES(26,'restored',ARRAY['ZX900'],'[.9,.4,0]')")
            audit(c);state['checks']['dump_restore_and_postrestore_write']=True
            c.execute('TRUNCATE vexdb_hybrid.docs CASCADE');audit(c)
            assert search_impact(c,'[1,0,0]',['ZX900'])==[]
            c.execute("INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding) VALUES(1,'after truncate',ARRAY['ZX900'],'[1,0,0]')")
            audit(c);state['checks']['truncate_and_reinsert']=True
            uninstall_impact(c)
            c.execute("INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding) VALUES(2,'after uninstall',ARRAY['ZX900'],'[1,0,0]')")
            assert c.execute("SELECT tf FROM vexdb_hybrid.postings WHERE doc_id=2 AND term='ZX900'").fetchone()==(1,)
            state['checks']['reversible_uninstall_and_write']=True
        state['status']='passed';write_json(out/'summary.json',state);print(json.dumps(state))
    except BaseException as exc:
        state.update(status='failed',error=repr(exc));write_json(out/'summary.json',state);raise


if __name__=='__main__':main()
