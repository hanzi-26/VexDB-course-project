-- Administrative maintenance for legacy local hybrid upgrades.
-- Corpus data tables must be independently dumped, as with tables created
-- by init_corpus after extension installation. This only changes extension
-- membership; no table or data is dropped. Run as the extension/table owner.
DO $$
DECLARE
    relation_name text;
    relation_oid regclass;
BEGIN
    FOREACH relation_name IN ARRAY ARRAY[
        'vexdb_hybrid.docs','vexdb_hybrid.postings',
        'vexdb_hybrid.bm25_corpus_stats','vexdb_hybrid.bm25_term_stats'
    ] LOOP
        relation_oid := to_regclass(relation_name);
        IF relation_oid IS NOT NULL AND EXISTS (
            SELECT 1 FROM pg_depend d
            JOIN pg_extension e ON e.oid=d.refobjid
            WHERE d.classid='pg_class'::regclass AND d.objid=relation_oid
              AND d.refclassid='pg_extension'::regclass
              AND d.deptype='e' AND e.extname='vexdb_lite'
        ) THEN
            EXECUTE format('ALTER EXTENSION vexdb_lite DROP TABLE %s',relation_oid);
        END IF;
    END LOOP;
END;
$$;
