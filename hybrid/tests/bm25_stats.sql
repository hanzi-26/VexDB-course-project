\set ON_ERROR_STOP on
BEGIN;
SELECT vexdb_hybrid.init_corpus(3);

CREATE FUNCTION pg_temp.assert_bm25_stats() RETURNS void LANGUAGE plpgsql AS $$
BEGIN
    ASSERT (SELECT (s.n, s.total_len) = (SELECT count(*), coalesce(sum(doc_len), 0) FROM vexdb_hybrid.docs)
            FROM vexdb_hybrid.bm25_corpus_stats s);
    ASSERT NOT EXISTS (
        SELECT FROM vexdb_hybrid.bm25_term_stats s
        FULL JOIN (SELECT term, count(*) AS df FROM vexdb_hybrid.postings GROUP BY term) p USING (term)
        WHERE s.df IS DISTINCT FROM p.df
    );
END;
$$;
SELECT pg_temp.assert_bm25_stats();

INSERT INTO vexdb_hybrid.docs (doc_id, content, tokens, embedding) VALUES
    (1, 'ORA-00942', ARRAY['ora','ora'], '[1,0,0]'),
    (2, 'ORA-00942', ARRAY['ora','one'], '[0,1,0]'),
    (3, 'empty', ARRAY[]::text[], '[0,0,1]');
SELECT pg_temp.assert_bm25_stats();
SAVEPOINT before_changes;

UPDATE vexdb_hybrid.docs SET tokens = ARRAY['new', 'new'] WHERE doc_id <= 2;
UPDATE vexdb_hybrid.docs SET content = 'unused' WHERE doc_id = 3;
DELETE FROM vexdb_hybrid.docs WHERE doc_id IN (1, 3);
INSERT INTO vexdb_hybrid.docs (doc_id, content, tokens, embedding) VALUES
    (2, 'upsert', ARRAY['upsert'], '[0,1,0]'),
    (4, 'upsert', ARRAY['upsert','upsert'], '[0,0,1]')
ON CONFLICT (doc_id) DO UPDATE SET tokens = excluded.tokens;
SELECT pg_temp.assert_bm25_stats();

ROLLBACK TO before_changes;
SELECT pg_temp.assert_bm25_stats();
TRUNCATE vexdb_hybrid.docs CASCADE;
SELECT pg_temp.assert_bm25_stats();
INSERT INTO vexdb_hybrid.docs (doc_id, content, tokens, embedding)
VALUES (1, 'refill', ARRAY['refill'], '[1,0,0]');
SELECT pg_temp.assert_bm25_stats();
ROLLBACK;
