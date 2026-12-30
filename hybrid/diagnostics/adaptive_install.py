"""Add/remove a function-scoped budget on the verified fixed 101-row scorer."""

import sys
import psycopg
import retry_fixture as f
from hybrid_client.balanced import _DDL

SIG = "vexdb_hybrid.search_balanced(public.floatvector,text[],bigint)"


def configure(c, enable):
    if c.execute("SHOW vexdb.retry_budget").fetchone() != ("0",):
        raise RuntimeError("Expected default demand zero")
    body, config = c.execute(
        "SELECT prosrc,proconfig FROM pg_proc WHERE oid=%s::regprocedure", (SIG,)
    ).fetchone()
    if body.strip() != _DDL.split("AS $$", 1)[1].rsplit("$$;", 1)[0].strip():
        raise RuntimeError("Expected unmodified RC2 search_balanced")
    if any(
        x.startswith("vexdb.retry_budget=") and x != "vexdb.retry_budget=101"
        for x in config
    ):
        raise RuntimeError("Existing custom budget")
    c.execute(
        "ALTER FUNCTION "
        + SIG
        + (" SET vexdb.retry_budget=101" if enable else " RESET vexdb.retry_budget")
    )


if __name__ == "__main__":
    if sys.argv[1:] not in (["enable"], ["disable"]):
        sys.exit("Specify enable or disable")
    for ds in f.DATASETS:
        with psycopg.connect(**f.config(ds)) as c:
            configure(c, sys.argv[1] == "enable")
        print(ds, sys.argv[1])
