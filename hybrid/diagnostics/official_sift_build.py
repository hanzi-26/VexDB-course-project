"""Create a new isolated SIFT-1M fixture. Existing databases are never replaced."""

import retry_fixture as f
import h5py
import psycopg
from vector_benchmark import copy_vectors
from sift_concurrency import DATA

if __name__ == "__main__":
    cfg = dict(f.config("fiqa"), dbname="postgres")
    with h5py.File(DATA) as h, psycopg.connect(**cfg, autocommit=True) as c:
        c.execute("LOAD 'vexdb_lite'")
        if c.execute("show vexdb.retry_distances").fetchone() != ("off",) or h[
            "train"
        ].shape != (1000000, 128):
            raise RuntimeError("Unexpected server or input")
        c.execute("CREATE DATABASE retry_sift TEMPLATE template0")
        cfg["dbname"] = "retry_sift"
        with psycopg.connect(**cfg, autocommit=True) as db:
            db.execute("CREATE EXTENSION vexdb_lite")
            db.execute(
                "CREATE TABLE vectors(id bigint PRIMARY KEY,embedding floatvector(128))"
            )
            copy_vectors(db, h["train"])
            db.execute("SET maintenance_work_mem='3GB'")
            db.execute("SET max_parallel_maintenance_workers=0")
            db.execute(
                "CREATE INDEX vectors_graph ON vectors USING vexdb_graph(embedding floatvector_l2_ops) WITH(m=16,ef_construction=128,parallel_workers=0)"
            )
            db.execute("ANALYZE vectors")
            print(
                db.execute(
                    "select count(*),pg_relation_size('vectors_graph') from vectors"
                ).fetchone()
            )
