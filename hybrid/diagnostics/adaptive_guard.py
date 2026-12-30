"""Probe budget restoration on exceptions, ineligible scans and transaction end."""

import psycopg
import retry_trial as t


def check(ds):
    _, qs, _ = t.fixture.inputs(ds)
    q = (*qs[0], None)
    for locked, readonly in [(False, True), (True, False), (True, True)]:
        with psycopg.connect(**t.fixture.config(ds), autocommit=True) as c:
            t.setup(c, "off", locked=locked, readonly=readonly)
            c.execute("SET LOCAL vexdb.retry_distances='auto'")
            c.execute("SAVEPOINT probe")
            try:
                c.execute("SELECT * FROM vexdb_hybrid.search_balanced(NULL,NULL,NULL)")
            except psycopg.errors.InvalidParameterValue:
                c.execute("ROLLBACK TO SAVEPOINT probe")
            else:
                raise AssertionError("invalid vector accepted")
            assert c.execute("SHOW vexdb.retry_budget").fetchone() == ("0",)
            t.trial.call(c, "balanced", q)
            assert (t.telemetry(c)["slot_bytes"] > 0) == (locked and readonly)
            c.execute("ROLLBACK")
            assert c.execute("SHOW vexdb.retry_distances").fetchone() == ("off",)
            assert c.execute("SHOW vexdb.retry_budget").fetchone() == ("0",)
    print(ds, "pass")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    for ds in t.fixture.DATASETS:
        check(ds)
