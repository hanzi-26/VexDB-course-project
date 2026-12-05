\set ON_ERROR_STOP on
BEGIN;
SELECT vexdb_hybrid.init_corpus(3);
INSERT INTO vexdb_hybrid.docs(doc_id, content, tokens, embedding)
SELECT n, 'generated', ARRAY['common', CASE WHEN n%7=0 THEN 'rare' ELSE 'other' END], '[1,0,0]'
FROM generate_series(1,100) n;
-- The candidate set never exceeds the ANN window plus the posting budget.
DO $$
DECLARE
    budget integer;
    size integer;
BEGIN
    FOREACH budget IN ARRAY ARRAY[0,1,16,32,128] LOOP
        SELECT count(*) INTO size FROM vexdb_hybrid.bounded_search(
            ARRAY['common','rare','other'], '[1,0,0]', 100, 100, budget);
        ASSERT size <= 100 + budget;
        ASSERT NOT EXISTS (
            SELECT FROM vexdb_hybrid.bounded_search(
                ARRAY['common','rare','other'], '[1,0,0]', 100, 100, budget) b
            JOIN vexdb_hybrid.bm25_search(ARRAY['common','rare','other'],100) r USING(doc_id)
            WHERE abs(b.bm25_score-r.bm25_score)>1e-12
        );
    END LOOP;
END;
$$;
ROLLBACK;
