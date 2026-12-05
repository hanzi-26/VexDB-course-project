"""Create isolated physical clones for reproducible 1.9/1.10 comparisons."""

import json
import psycopg
from psycopg import sql

from evaluate import HERE, ROOT, connection_args
from types import SimpleNamespace

args=SimpleNamespace(host="127.0.0.1",port=15433,user="postgres",env_file=ROOT/".vexdb-pg18.env")
settings=connection_args(args)
for name in ("nfcorpus","quora","trec-covid"):
    base=json.loads((HERE/"results/local-1.8/beir-local"/name/"summary.json").read_text())
    target="vexdb_review110_"+name.replace("-","_")
    with psycopg.connect(**settings,dbname="postgres",autocommit=True) as conn:
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname=%s",(target,)).fetchone():
            conn.execute(sql.SQL("CREATE DATABASE {} WITH TEMPLATE {} STRATEGY FILE_COPY").format(
                sql.Identifier(target),sql.Identifier(base["database"])))
    with psycopg.connect(**settings,dbname=target,autocommit=True) as conn:
        ref=(ROOT/"../vexdb_pg/sql/vexdb_lite--1.8--1.9.sql").read_text()
        ref=ref.replace("CREATE FUNCTION", "CREATE OR REPLACE FUNCTION",1).replace(
            "vexdb_hybrid.bounded_search(", "vexdb_hybrid.bounded_search_reference(",1).replace("@extschema@","public")
        conn.execute(ref)
        conn.execute("ALTER EXTENSION vexdb_lite UPDATE TO '1.10'")
    print(target,flush=True)
