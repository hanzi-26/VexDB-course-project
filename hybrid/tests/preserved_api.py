"""Read-only integration checks against the existing dedicated impact fixture."""
from collections import Counter
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import psycopg
from sift_concurrency import settings
from hybrid_client.preserved import PreservedOptions,inspect_preserved,search_preserved
from hybrid_client.preserved_optimized import inspect_preserved_optimized


def main():
    checks=0
    with psycopg.connect(**settings(),dbname='vexdb_impact_validation_20261203_v2',autocommit=True) as c:
        c.execute('SET default_transaction_read_only=on')
        c.execute('SET enable_seqscan=off');c.execute('SET vexdb.ef_search=100')
        # This fixture was truncated by the old lifecycle test; use the frozen
        # NFCorpus development database for nontrivial candidate-set assertions.
    with psycopg.connect(**settings(),dbname='vexdb_impact_nfcorpus_20261203',autocommit=True) as c:
        c.execute('SET default_transaction_read_only=on');c.execute('SET jit=off')
        c.execute('SET enable_seqscan=off');c.execute('SET vexdb.ef_search=100')
        vector=c.execute('SELECT embedding::text FROM vexdb_hybrid.docs ORDER BY doc_id LIMIT 1').fetchone()[0]
        for source in ('exact','impact'):
            for terms in ([],['__missing__'],['cancer'],['cancer','cancer','treatment']):
                opts=PreservedOptions(ann_candidates=10,lexical_candidates=10,lexical_source=source)
                rows=inspect_preserved(c,vector,terms,options=opts,exclude_doc_id=1)
                assert len({r[0] for r in rows})==len(rows) and all(r[0]!=1 for r in rows)
                ann={r[0] for r in rows if r[3]};lex={r[0] for r in rows if r[4]}
                assert {r[0] for r in rows}==ann|lex
                expected_ann=[d for d, in c.execute('SELECT doc_id FROM vexdb_hybrid.docs ORDER BY embedding <=> %s::floatvector LIMIT 11',(vector,)).fetchall() if d!=1][:10]
                assert ann==set(expected_ann)
                if source=='exact':
                    expected_lex=[d for d, in c.execute('SELECT doc_id FROM vexdb_hybrid.bm25_search(%s,11)',(sorted(set(terms)),)).fetchall() if d!=1][:10]
                    assert lex==set(expected_lex)
                for r in rows:
                    expected=(.5/(60+r[6]) if r[6] else 0)+(.5/(60+r[7]) if r[7] else 0)
                    assert abs(expected-r[5])<1e-12
                assert [r[0] for r in rows[:10]]==search_preserved(c,vector,terms,options=opts,exclude_doc_id=1)
                cross=inspect_preserved(c,vector,terms,options=PreservedOptions(10,10,source,'cross_rrf'),exclude_doc_id=1)
                assert {r[0] for r in cross}==ann|lex
                for path in ('point','batch'):
                    optimized=inspect_preserved_optimized(c,vector,terms,options=PreservedOptions(10,10,source,'cross_rrf'),exclude_doc_id=1,scoring_path=path)
                    assert optimized==cross,(source,terms,path)
                n,total=c.execute('SELECT n,total_len FROM vexdb_hybrid.bm25_corpus_stats').fetchone()
                dfs=dict(c.execute('SELECT term,df FROM vexdb_hybrid.bm25_term_stats WHERE term=ANY(%s)',(sorted(set(terms)),)).fetchall())
                for r in cross:
                    toks,dl=c.execute('SELECT tokens,doc_len FROM vexdb_hybrid.docs WHERE doc_id=%s',(r[0],)).fetchone()
                    counts=Counter(toks)
                    expected=sum(math.log(1+(n-df+.5)/(df+.5))*counts[t]*2.2/(counts[t]+1.2*(.25+.75*dl/(total/n))) for t,df in dfs.items())
                    assert abs(expected-r[2])<1e-10
                checks+=1
    # Security fixture changes are rolled back, separate from benchmark corpora.
    with psycopg.connect(**settings(),dbname='vexdb_impact_validation_20261203_v2',autocommit=True) as c:
        c.execute('BEGIN')
        try:
            c.execute('CREATE ROLE preserved_fixture_reader NOLOGIN')
            c.execute('GRANT USAGE ON SCHEMA public,vexdb_hybrid TO preserved_fixture_reader')
            c.execute('GRANT SELECT ON ALL TABLES IN SCHEMA vexdb_hybrid TO preserved_fixture_reader')
            for doc in range(101,125):
                c.execute("INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding) VALUES(%s,'security',ARRAY['preserved_security'],'[1,0,0]')",(doc,))
            c.execute('ALTER TABLE vexdb_hybrid.docs ENABLE ROW LEVEL SECURITY')
            c.execute('CREATE POLICY preserved_even_only ON vexdb_hybrid.docs USING(doc_id%2=0)')
            c.execute('SET LOCAL ROLE preserved_fixture_reader')
            for source in ('exact','impact'):
                for fusion in ('rrf','cross_rrf'):
                    rows=inspect_preserved(c,'[1,0,0]',['preserved_security'],options=PreservedOptions(10,10,source,fusion))
                    assert rows and all(r[0]%2==0 for r in rows)
                    for path in ('point','batch'):
                        optimized=inspect_preserved_optimized(c,'[1,0,0]',['preserved_security'],options=PreservedOptions(10,10,source,fusion),scoring_path=path)
                        assert optimized==rows
                    checks+=1
        finally:
            c.execute('ROLLBACK')
    print(json.dumps({'status':'passed','cases':checks,'checks':['independent branch preservation','RRF missing branch contributes zero','same pool cross scoring','score reuse and batch access preserve all scores/ranks/IDs','independent full BM25 score verification','empty/OOV/duplicate terms','self exclusion','Top10 and inspection agree','nonowner RLS for all four paths (fixture transaction rolled back)']}))


if __name__=='__main__':main()
