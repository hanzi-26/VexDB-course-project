\set ON_ERROR_STOP on
BEGIN;
SELECT vexdb_hybrid.init_corpus(3);
INSERT INTO vexdb_hybrid.docs (doc_id, content, tokens, embedding, category) VALUES
    (1, '向量首选', ARRAY['其他'], '[1,0,0]', 'db'),
    (2, '双路命中', ARRAY['错误码', '其他'], '[0.8,0.2,0]', 'db'),
    (3, '关键词首选', ARRAY['错误码'], '[0,1,0]', 'db'),
    (4, '过滤排除', ARRAY['错误码'], '[1,0,0]', 'other');

DO $$
DECLARE
    ids bigint[];
BEGIN
    SELECT array_agg(doc_id ORDER BY hybrid_score DESC, doc_id) INTO ids
    FROM vexdb_hybrid.hybrid_search_weighted(ARRAY['错误码'], '[1,0,0]', 0.05, 3, 2, 2, 10, 'db');
    ASSERT ids = ARRAY[1,2,3]::bigint[], 'Weighted RRF should preserve the clear vector hit';
    ASSERT (
        SELECT abs(hybrid_score - (0.05 / 12 + 0.95 / 12)) < 1e-12
        FROM vexdb_hybrid.hybrid_search_weighted(ARRAY['错误码'], '[1,0,0]', 0.05, 3, 2, 2, 10, 'db')
        WHERE doc_id = 2
    ), 'Expected both weighted contributions';
    ASSERT (
        SELECT count(*) = 0
        FROM vexdb_hybrid.hybrid_search_weighted(ARRAY['错误码'], '[1,0,0]', 0.5, 3, 2, 2, 60, 'db') AS w
        FULL JOIN vexdb_hybrid.hybrid_search(ARRAY['错误码'], '[1,0,0]', 3, 2, 2, 'rrf', 'db') AS o USING (doc_id)
        WHERE w.hybrid_score IS NULL OR o.hybrid_score IS NULL
           OR abs(w.hybrid_score * 2 - o.hybrid_score) > 1e-12
    ), 'Equal weights should reproduce original RRF ranking and half its score';

    BEGIN
        PERFORM vexdb_hybrid.hybrid_search_weighted(ARRAY['错误码'], '[1,0,0]', 1.1);
        RAISE EXCEPTION 'Out-of-range weight was accepted';
    EXCEPTION WHEN invalid_parameter_value THEN
        NULL;
    END;
END;
$$;
ROLLBACK;
