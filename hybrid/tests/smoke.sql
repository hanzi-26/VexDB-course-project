\set ON_ERROR_STOP on
BEGIN;
SELECT vexdb_hybrid.init_corpus(3);
DO $$
BEGIN
    ASSERT (SELECT count(*) FROM vexdb_hybrid.bm25_search(ARRAY['none'])) = 0;
END;
$$;

INSERT INTO vexdb_hybrid.docs (doc_id, content, tokens, embedding, category) VALUES
    (1, '错误码权限排查', ARRAY['ora-00942', 'ora-00942', '权限'], '[0.8,0.2,0]', 'db'),
    (2, '错误码索引', ARRAY['ora-00942'], '[0,1,0]', 'db'),
    (3, '对象可见性', ARRAY['对象', '可见性'], '[1,0,0]', 'db'),
    (4, '其他类别', ARRAY['ora-00942', '其他'], '[1,0,0]', 'other');

-- This setting forces the three-row example down the index path for verification.
SET LOCAL enable_seqscan = off;
EXPLAIN (COSTS OFF) SELECT doc_id FROM vexdb_hybrid.docs
ORDER BY embedding <=> '[1,0,0]'::floatvector LIMIT 2;

DO $$
DECLARE
    ids bigint[];
    shared_score double precision;
    expected double precision;
BEGIN
    -- Filtered legacy queries may choose the category B-tree in 1.12.
    -- Verify the graph path with an actual unfiltered vector query instead.
    PERFORM doc_id FROM vexdb_hybrid.docs
    ORDER BY embedding <=> '[1,0,0]'::floatvector LIMIT 2;
    ASSERT (vexdb_last_search_info()::jsonb->>'route') = 'graph',
           'unfiltered vector query should use vexdb_graph';
    expected := ln(1.0 + (4 - 3 + 0.5) / (3 + 0.5)) * 4.4
                / (2 + 1.2 * (0.25 + 0.75 * 3 / 2.0));
    ASSERT (SELECT abs(bm25_score - expected) < 1e-12
            FROM vexdb_hybrid.bm25_search(ARRAY['ora-00942', 'ora-00942'], 10, 'db')
            WHERE doc_id = 1), 'BM25 formula or corpus statistics disagree';

    SELECT array_agg(doc_id ORDER BY hybrid_score DESC, doc_id)
    INTO ids
    FROM vexdb_hybrid.hybrid_search(ARRAY['ora-00942'], '[1,0,0]', 3, 2, 2, 'rrf', 'db');
    ASSERT ids = ARRAY[1,2,3]::bigint[],
           'RRF must keep both single-route hits and rank the common hit first';

    SELECT hybrid_score INTO shared_score
    FROM vexdb_hybrid.hybrid_search(ARRAY['权限'], '[1,0,0]', 3, 2, 2, 'linear', 'db')
    WHERE doc_id = 1;
    ASSERT abs(shared_score - 0.388057) < 0.00001,
           'singleton BM25 normalization or linear vector contribution disagrees';

    ASSERT (SELECT count(*) FROM vexdb_hybrid.hybrid_search(ARRAY[]::text[], '[1,0,0]', 3, 2, 2, 'rrf', 'db')
            WHERE text_rank IS NOT NULL) = 0;
END;
$$;

SAVEPOINT before_update;
UPDATE vexdb_hybrid.docs
SET content = '新关键词', tokens = ARRAY['新关键词'], embedding = '[0,1,0]'
WHERE doc_id = 1;
DELETE FROM vexdb_hybrid.docs WHERE doc_id = 2;
DO $$
BEGIN
    ASSERT (SELECT count(*) FROM vexdb_hybrid.bm25_search(ARRAY['ora-00942'], 10, 'db')) = 0;
    ASSERT (SELECT doc_id FROM vexdb_hybrid.bm25_search(ARRAY['新关键词'])) = 1;
    ASSERT (SELECT doc_id FROM vexdb_hybrid.hybrid_search(NULL, '[1,0,0]', 1, 2, 2, 'rrf', 'db')) = 3;
END;
$$;
ROLLBACK TO before_update;
DO $$
BEGIN
    ASSERT (SELECT count(*) FROM vexdb_hybrid.bm25_search(ARRAY['ora-00942'], 10, 'db')) = 2;
    ASSERT (SELECT count(*) FROM vexdb_hybrid.bm25_search(ARRAY['新关键词'])) = 0;
    ASSERT (SELECT embedding::text FROM vexdb_hybrid.docs WHERE doc_id=1) = '[0.8,0.2,0]';
END;
$$;

SELECT doc_id, text_rank, vector_rank, round(hybrid_score::numeric, 6) AS score
FROM vexdb_hybrid.hybrid_search(ARRAY['ora-00942'], '[1,0,0]', 3, 2, 2, 'rrf', 'db');
ROLLBACK;
