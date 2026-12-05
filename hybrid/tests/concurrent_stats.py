"""Check transactional corpus statistics under concurrent committed writes."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import uuid

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
import psycopg
from psycopg import sql
from evaluate import ROOT, connection_args

settings=connection_args(SimpleNamespace(host="127.0.0.1",port=15433,user="postgres",env_file=ROOT/".vexdb-pg18.env"))
database="vexdb_stats_check_"+uuid.uuid4().hex[:12]
with psycopg.connect(**settings,dbname="postgres",autocommit=True) as conn:
    conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))
try:
    with psycopg.connect(**settings,dbname=database) as conn:
        conn.execute("CREATE EXTENSION vexdb_lite")
        conn.execute("SELECT vexdb_hybrid.init_corpus(3)")
    def writer(number):
        with psycopg.connect(**settings,dbname=database,autocommit=True) as conn:
            for batch in range(5):
                start=number*100+batch*10+1
                with conn.transaction():
                    conn.execute("""
                        INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding)
                        SELECT n, 'generated', ARRAY['shared','shared', %s], '[1,0,0]'::floatvector
                        FROM generate_series(%s::integer,%s::integer) n
                        """,(f"worker{number}",start,start+9))
                    conn.execute("UPDATE vexdb_hybrid.docs SET tokens=ARRAY['changed','shared'] WHERE doc_id=%s",(start,))
                    conn.execute("DELETE FROM vexdb_hybrid.docs WHERE doc_id=%s",(start+1,))
            with conn.transaction(force_rollback=True):
                conn.execute("DELETE FROM vexdb_hybrid.docs WHERE doc_id BETWEEN %s AND %s",(number*100+1,number*100+100))
        return True
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(writer,range(4)))
    with psycopg.connect(**settings,dbname=database) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        corpus=conn.execute("""
            SELECT (SELECT n FROM vexdb_hybrid.bm25_corpus_stats),
                   (SELECT total_len FROM vexdb_hybrid.bm25_corpus_stats),
                   count(*),sum(doc_len) FROM vexdb_hybrid.docs
            """).fetchone()
        assert corpus[:2]==corpus[2:],corpus
        mismatch=conn.execute("""
            SELECT count(*) FROM vexdb_hybrid.bm25_term_stats s FULL JOIN
            (SELECT term,count(*) AS df FROM vexdb_hybrid.postings GROUP BY term) p USING(term)
            WHERE s.df IS DISTINCT FROM p.df
            """).fetchone()[0]
        assert mismatch==0
        print(json.dumps({"writers":4,"committed_batches":20,"documents":corpus[2],"term_mismatches":mismatch}))
finally:
    with psycopg.connect(**settings,dbname="postgres",autocommit=True) as conn:
        conn.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(database)))
