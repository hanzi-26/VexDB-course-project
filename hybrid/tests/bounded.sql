\set ON_ERROR_STOP on
BEGIN;
SELECT vexdb_hybrid.init_corpus(3);
INSERT INTO vexdb_hybrid.docs(doc_id, content, tokens, embedding, category) VALUES
(1, 'first', ARRAY['rare','shared'], '[1,0,0]', 'a'),
(2, 'second', ARRAY['shared'], '[0,1,0]', 'a'),
(3, 'third', ARRAY['other'], '[0,0,1]', 'b');
SET LOCAL enable_seqscan = off;
DO $$
BEGIN
    ASSERT (SELECT count(*) FROM vexdb_hybrid.bounded_search(ARRAY['rare'], '[1,0,0]', 3, 3)) = 3;
    ASSERT NOT EXISTS (
        SELECT FROM vexdb_hybrid.bounded_search(ARRAY['rare','shared'], '[1,0,0]', 3, 3) b
        JOIN vexdb_hybrid.bm25_search(ARRAY['rare','shared'], 3) r USING (doc_id)
        WHERE abs(b.bm25_score-r.bm25_score) > 1e-12
    );
    ASSERT (SELECT doc_id FROM vexdb_hybrid.bounded_search(NULL, '[1,0,0]', 1, 2, 0)) = 1;
    ASSERT (SELECT doc_id FROM vexdb_hybrid.bounded_search(ARRAY['rare'], '[1,0,0]', 1, 2, 0, 0, 'linear')) = 1;
    ASSERT (SELECT array_agg(doc_id) FROM vexdb_hybrid.bounded_search(
        ARRAY['rare'], '[1,0,0]', 3, 3, 512, .2, 'rrf', 'b')) = ARRAY[3::bigint];
    -- Lexical expansion can recover a document missing from a one-row ANN window.
    ASSERT (SELECT doc_id FROM vexdb_hybrid.bounded_search(ARRAY['rare'], '[0,1,0]', 1, 1, 1, .9)) = 1;
    BEGIN
        PERFORM * FROM vexdb_hybrid.bounded_search(NULL, '[1,0,0]', 1, 1, -1);
        RAISE EXCEPTION 'invalid budget accepted';
    EXCEPTION WHEN invalid_parameter_value THEN NULL;
    END;
END;
$$;
ROLLBACK;
