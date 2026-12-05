\set ON_ERROR_STOP on
BEGIN;
SELECT vexdb_hybrid.init_corpus(3);
INSERT INTO vexdb_hybrid.docs (doc_id, content, tokens, embedding, category) VALUES
    (1, 'ORA-00942 对象不可见', ARRAY['ora', '00942'], '[0,1,0]', 'db'),
    (2, 'ORA-00904 列名无效', ARRAY['ora', '00904'], '[1,0,0]', 'db'),
    (3, 'ORA-00942 其他租户', ARRAY['ora', '00942'], '[1,0,0]', 'other');

DO $$
BEGIN
    ASSERT vexdb_hybrid.identifier_terms('ＯＲＡ－００９４２ RTX 4070 Ti PostgreSQL 18.7.') =
        ARRAY['18.7', 'ora-00942', 'rtx4070ti'];
    ASSERT vexdb_hybrid.identifier_terms('圆周率是 3.14，2026 年') = ARRAY[]::text[];
    ASSERT vexdb_hybrid.identifier_terms('v3.11.9 和 PostgreSQL 18.7') = ARRAY['18.7', '3.11.9'];
    ASSERT (SELECT doc_id = 1 AND route = 'identifier_hybrid'
            FROM vexdb_hybrid.routed_search('ora-00942怎么查', ARRAY['ora','00942'], '[1,0,0]', 1, 'db'));
    ASSERT (SELECT doc_id = 2 AND route = 'vector_no_identifier_match'
            FROM vexdb_hybrid.routed_search('ORA-00999', ARRAY['ora','00999'], '[1,0,0]', 1, 'db'));
END;
$$;

SAVEPOINT without_postings;
ALTER TABLE vexdb_hybrid.postings RENAME TO postings_hidden;
DO $$
BEGIN
    ASSERT (SELECT doc_id = 2 AND route = 'vector' AND bm25_score IS NULL
            FROM vexdb_hybrid.routed_search('普通问题', ARRAY['普通','问题'], '[1,0,0]', 1, 'db'));
END;
$$;
ROLLBACK TO without_postings;

UPDATE vexdb_hybrid.docs SET content = 'ORA-00123' WHERE doc_id = 1;
DO $$
BEGIN
    ASSERT (SELECT route = 'vector_no_identifier_match'
            FROM vexdb_hybrid.routed_search('ORA-00942', ARRAY['ora'], '[1,0,0]', 1, 'db'));
END;
$$;

INSERT INTO vexdb_hybrid.docs (doc_id, content, tokens, embedding, category)
SELECT id, CASE WHEN id <= 35 THEN 'TOPIC-20 LIMIT-21' ELSE 'LIMIT-21' END,
       ARRAY['topic'], '[0,1,0]', 'db'
FROM generate_series(4, 260) AS g(id);
DO $$
BEGIN
    ASSERT (SELECT route = 'vector_common_identifier' AND bm25_score IS NULL
            FROM vexdb_hybrid.routed_search('TOPIC-20', ARRAY['topic'], '[1,0,0]', 1, 'db'));
    ASSERT (SELECT route = 'vector_common_identifier'
            FROM vexdb_hybrid.routed_search('LIMIT-21', ARRAY['limit'], '[1,0,0]', 1, 'db'));
    ASSERT (SELECT doc_id = 1 AND route = 'identifier_hybrid'
            FROM vexdb_hybrid.routed_search('TOPIC-20 ORA-00123', ARRAY['ora','00123'], '[1,0,0]', 1, 'db'));
    ASSERT (SELECT route = 'vector_no_identifier_match'
            FROM vexdb_hybrid.routed_search('TOPIC-20', ARRAY['topic'], '[1,0,0]', 1, 'other'));
END;
$$;
ROLLBACK;
