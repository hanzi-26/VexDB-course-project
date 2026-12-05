"""RLS, transactional visibility and reanchor checks on the v2 fixture only."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks')]
import psycopg
from hybrid_client.impact import search_impact,search_lexical,impact_status,ImpactOptions
from sift_concurrency import settings,write_json


def main():
    cfg=settings();db='vexdb_impact_validation_20261203_v2';checks={}
    with psycopg.connect(**cfg,dbname=db,autocommit=True) as c:
        c.execute('BEGIN')
        try:
            c.execute("INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding) VALUES(27,'uncommitted',ARRAY['ZX900'],'[1,0,0]')")
            with psycopg.connect(**cfg,dbname=db,autocommit=True) as other:
                assert other.execute('SELECT count(*) FROM vexdb_hybrid.postings WHERE doc_id=27').fetchone()[0]==0
                assert other.execute('SELECT count(*) FROM vexdb_hybrid.docs WHERE doc_id=27').fetchone()[0]==0
            assert c.execute('SELECT count(*) FROM vexdb_hybrid.postings WHERE doc_id=27').fetchone()[0]==1
        finally:c.execute('ROLLBACK')
        checks['uncommitted_postings_invisible']=True
        c.execute('BEGIN')
        try:
            c.execute('CREATE ROLE impact_fixture_reader NOLOGIN')
            c.execute('GRANT USAGE ON SCHEMA public,vexdb_hybrid TO impact_fixture_reader')
            c.execute('GRANT SELECT ON ALL TABLES IN SCHEMA vexdb_hybrid TO impact_fixture_reader')
            c.execute('ALTER TABLE vexdb_hybrid.docs ENABLE ROW LEVEL SECURITY')
            c.execute('CREATE POLICY impact_even_only ON vexdb_hybrid.docs USING(doc_id%2=0)')
            c.execute('SET LOCAL ROLE impact_fixture_reader')
            opts=ImpactOptions(ann_candidates=20,lexical_candidates=8,text_weight=.3,fusion='rrf')
            hits=search_impact(c,'[1,0,0]',['ZX900','common'],options=opts)
            lexical=search_lexical(c,['ZX900','common'],options=opts)
            assert len(hits)==10 and all(d%2==0 for d in hits)
            assert all(d%2==0 for d in lexical)
        finally:c.execute('ROLLBACK')
        checks['nonowner_rls_hybrid_and_lexical']=True
        before=impact_status(c)
        c.execute('BEGIN')
        try:
            c.execute((ROOT/'hybrid_client/sql/impact_reanchor.sql').read_text(),prepare=False)
            after=impact_status(c)
            assert abs(after['anchor_ratio']-1)<1e-12
            assert c.execute('SELECT count(*) FROM vexdb_hybrid.postings p JOIN vexdb_hybrid.docs d USING(doc_id) '
                'WHERE abs(p.impact_norm-1.2*(.25+.75*d.doc_len/(SELECT anchor_avgdl FROM vexdb_hybrid.impact_settings)))>1e-10').fetchone()[0]==0
        finally:c.execute('ROLLBACK')
        assert before==impact_status(c)
        checks['atomic_reanchor_and_rollback']=True
        c.execute('BEGIN')
        try:
            c.execute((ROOT/'hybrid_client/sql/impact_uninstall.sql').read_text(),prepare=False)
            c.execute('CREATE ROLE impact_migration_writer NOLOGIN')
            c.execute('GRANT USAGE ON SCHEMA public,vexdb_hybrid TO impact_migration_writer')
            c.execute('GRANT SELECT,INSERT,UPDATE,DELETE ON ALL TABLES IN SCHEMA vexdb_hybrid TO impact_migration_writer')
            c.execute((ROOT/'hybrid_client/sql/impact_install.sql').read_text(),prepare=False)
            c.execute('SET LOCAL ROLE impact_migration_writer')
            c.execute("INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding) VALUES(28,'ordinary writer',ARRAY['ZX900','writer'],'[1,0,0]')")
            c.execute('RESET ROLE')
            assert c.execute('SELECT impact_doc_len FROM vexdb_hybrid.postings WHERE doc_id=28 LIMIT 1').fetchone()[0]==2
        finally:c.execute('ROLLBACK')
        checks['existing_nonowner_writer_after_migration']=True
    target=ROOT/'diagnostics/results/impact-validation-20261203_v2/security.json'
    write_json(target,{'status':'passed','checks':checks});print(json.dumps({'status':'passed','checks':checks}))


if __name__=='__main__':main()
