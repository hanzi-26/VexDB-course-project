\set ON_ERROR_STOP on
BEGIN;
CREATE EXTENSION vexdb_lite VERSION '1.2';
CREATE TABLE legacy_vectors (doc_id bigint, embedding floatvector(3));
INSERT INTO legacy_vectors VALUES (1, '[1,0,0]'), (2, '[0,1,0]');
CREATE INDEX legacy_vector_idx ON legacy_vectors USING vexdb_graph (embedding floatvector_cosine_ops);

ALTER EXTENSION vexdb_lite UPDATE TO '1.3';
SET LOCAL enable_seqscan = off;
DO $$
BEGIN
    ASSERT (SELECT extversion FROM pg_extension WHERE extname = 'vexdb_lite') = '1.3';
    ASSERT (SELECT doc_id FROM legacy_vectors ORDER BY embedding <=> '[1,0,0]'::floatvector LIMIT 1) = 1;
END;
$$;
SELECT vexdb_hybrid.init_corpus(3);
INSERT INTO vexdb_hybrid.docs (doc_id, content, tokens, embedding)
VALUES (1, '关键词', ARRAY['关键词'], '[1,0,0]');
DO $$
BEGIN
    ASSERT (SELECT doc_id FROM vexdb_hybrid.hybrid_search(ARRAY['关键词'], '[1,0,0]')) = 1;
END;
$$;
ALTER EXTENSION vexdb_lite UPDATE TO '1.4';
DO $$
BEGIN
    ASSERT (SELECT extversion FROM pg_extension WHERE extname = 'vexdb_lite') = '1.4';
    ASSERT (SELECT doc_id FROM legacy_vectors ORDER BY embedding <=> '[1,0,0]'::floatvector LIMIT 1) = 1;
    ASSERT (SELECT doc_id FROM vexdb_hybrid.hybrid_search_weighted(ARRAY['关键词'], '[1,0,0]', 0.1)) = 1;
END;
$$;
ALTER EXTENSION vexdb_lite UPDATE TO '1.5';
DO $$
BEGIN
    ASSERT to_regclass('vexdb_hybrid.docs_identifiers_idx') IS NOT NULL;
    ASSERT (SELECT route FROM vexdb_hybrid.routed_search('普通问题', NULL, '[1,0,0]')) = 'vector';
END;
$$;
INSERT INTO vexdb_hybrid.docs (doc_id, content, tokens, embedding, category) VALUES
    (2, 'COVID-19 prevention', ARRAY['covid', 'prevent', 'prevent'], '[1,0,0]', 'test'),
    (3, 'COVID-19 diagnosis', ARRAY['diagnosi'], '[0,1,0]', 'test'),
    (4, 'COVID-19 external', ARRAY['covid', 'prevent'], '[0,0,1]', 'other');
CREATE TEMP TABLE old_lexical AS
SELECT * FROM vexdb_hybrid.identifier_bm25(ARRAY['covid-19'], ARRAY['covid','prevent'], 10, 'test');
ALTER EXTENSION vexdb_lite UPDATE TO '1.6';
DO $$
BEGIN
    ASSERT (SELECT extversion FROM pg_extension WHERE extname = 'vexdb_lite') = '1.6';
    ASSERT (SELECT count(*) FROM old_lexical) = 2;
    ASSERT (SELECT score FROM old_lexical WHERE doc_id = 3) = 0;
    ASSERT NOT EXISTS (
        SELECT FROM old_lexical o
        FULL JOIN vexdb_hybrid.identifier_bm25(ARRAY['covid-19'], ARRAY['covid','prevent'], 10, 'test') n
            USING (doc_id)
        WHERE o.score IS DISTINCT FROM n.score
    );
    ASSERT (SELECT doc_id FROM vexdb_hybrid.routed_search('COVID-19 prevention',
        ARRAY['covid','prevent'], '[1,0,0]', 1, 'test')) = 2;
END;
$$;
ALTER EXTENSION vexdb_lite UPDATE TO '1.7';
DO $$
BEGIN
    ASSERT (SELECT extversion FROM pg_extension WHERE extname = 'vexdb_lite') = '1.7';
    ASSERT (SELECT doc_id FROM vexdb_hybrid.routed_search('COVID-19 prevention',
        ARRAY['covid','prevent'], '[1,0,0]', 1, 'test')) = 2;
END;
$$;
CREATE TEMP TABLE old_bm25 AS
SELECT * FROM vexdb_hybrid.bm25_search(ARRAY['covid', 'prevent', 'prevent'], 10, 'test');
ALTER EXTENSION vexdb_lite UPDATE TO '1.8';
DO $$
BEGIN
    ASSERT (SELECT extversion FROM pg_extension WHERE extname = 'vexdb_lite') = '1.8';
    ASSERT NOT EXISTS (
        SELECT FROM old_lexical o
        FULL JOIN vexdb_hybrid.identifier_bm25(ARRAY['covid-19'], ARRAY['covid','prevent'], 10, 'test') n
            USING (doc_id)
        WHERE o.score IS DISTINCT FROM n.score
    );
    ASSERT NOT EXISTS (
        SELECT FROM old_bm25 o
        FULL JOIN vexdb_hybrid.bm25_search(ARRAY['covid','prevent','prevent'], 10, 'test') n
            USING (doc_id)
        WHERE o.bm25_score IS DISTINCT FROM n.bm25_score
    );
END;
$$;
ALTER EXTENSION vexdb_lite UPDATE TO '1.9';
DO $$
BEGIN
    ASSERT (SELECT extversion FROM pg_extension WHERE extname = 'vexdb_lite') = '1.9';
    ASSERT (SELECT count(*) FROM vexdb_hybrid.bounded_search(
        ARRAY['covid'], '[1,0,0]', 3, 3)) = 3;
END;
$$;
CREATE TEMP TABLE bounded_before_110 AS
SELECT * FROM vexdb_hybrid.bounded_search(ARRAY['covid','prevent'], '[1,0,0]', 3, 3);
ALTER EXTENSION vexdb_lite UPDATE TO '1.10';
DO $$
BEGIN
    ASSERT (SELECT extversion FROM pg_extension WHERE extname = 'vexdb_lite') = '1.10';
    ASSERT NOT EXISTS (
        SELECT FROM bounded_before_110 o
        FULL JOIN vexdb_hybrid.bounded_search(ARRAY['covid','prevent'], '[1,0,0]', 3, 3) n USING (doc_id)
        WHERE o.bm25_score IS DISTINCT FROM n.bm25_score
           OR o.hybrid_score IS DISTINCT FROM n.hybrid_score
    );
END;
$$;
ALTER EXTENSION vexdb_lite UPDATE TO '1.11';
DO $$
BEGIN
    ASSERT (SELECT extversion FROM pg_extension WHERE extname='vexdb_lite')='1.11';
    ASSERT NOT EXISTS (
        SELECT FROM bounded_before_110 o
        FULL JOIN vexdb_hybrid.bounded_search_forward(ARRAY['covid','prevent'], '[1,0,0]',3,3) n USING(doc_id)
        WHERE o.bm25_score IS DISTINCT FROM n.bm25_score
    );
END;
$$;
ROLLBACK;
