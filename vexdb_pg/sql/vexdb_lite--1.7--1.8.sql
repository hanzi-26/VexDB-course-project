CREATE FUNCTION vexdb_hybrid.sync_bm25_stats() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
    changes text;
    empty_terms text[];
BEGIN
    -- Transition tables let bulk writes update each counter once per statement.
    CASE TG_OP
        WHEN 'INSERT' THEN
            changes := 'SELECT tokens, doc_len, 1 AS sign FROM new_docs';
        WHEN 'DELETE' THEN
            changes := 'SELECT tokens, doc_len, -1 AS sign FROM old_docs';
        WHEN 'UPDATE' THEN
            changes := '
                SELECT o.tokens, o.doc_len, -1 AS sign
                FROM old_docs o JOIN new_docs n USING (doc_id)
                WHERE o.tokens IS DISTINCT FROM n.tokens
                UNION ALL
                SELECT n.tokens, n.doc_len, 1 AS sign
                FROM old_docs o JOIN new_docs n USING (doc_id)
                WHERE o.tokens IS DISTINCT FROM n.tokens';
        WHEN 'TRUNCATE' THEN
            UPDATE vexdb_hybrid.bm25_corpus_stats SET n = 0, total_len = 0;
            DELETE FROM vexdb_hybrid.bm25_term_stats;
            RETURN NULL;
    END CASE;

    EXECUTE '
        WITH delta AS (
            SELECT sum(sign) AS n, sum(doc_len::bigint * sign)::bigint AS total_len
            FROM (' || changes || ') d
        )
        UPDATE vexdb_hybrid.bm25_corpus_stats s
        SET n = s.n + d.n, total_len = s.total_len + d.total_len
        FROM delta d WHERE d.n <> 0 OR d.total_len <> 0';

    EXECUTE '
        WITH deltas AS (
            SELECT t.term, sum(d.sign) AS df
            FROM (' || changes || ') d
            CROSS JOIN LATERAL (SELECT DISTINCT term FROM unnest(d.tokens) AS tok(term)) t
            GROUP BY t.term HAVING sum(d.sign) <> 0
        ), applied AS (
            INSERT INTO vexdb_hybrid.bm25_term_stats AS s(term, df)
            SELECT term, df FROM deltas ORDER BY term
            ON CONFLICT (term) DO UPDATE SET df = s.df + excluded.df
            RETURNING term, df
        )
        SELECT array_agg(term) FROM applied WHERE df = 0'
    INTO empty_terms;

    IF empty_terms IS NOT NULL THEN
        DELETE FROM vexdb_hybrid.bm25_term_stats WHERE term = ANY(empty_terms) AND df = 0;
    END IF;
    RETURN NULL;
END;
$$;

CREATE FUNCTION vexdb_hybrid.init_bm25_stats() RETURNS void
LANGUAGE plpgsql AS $$
BEGIN
    LOCK TABLE vexdb_hybrid.docs IN SHARE ROW EXCLUSIVE MODE;
    CREATE TABLE vexdb_hybrid.bm25_corpus_stats (
        singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
        n bigint NOT NULL,
        total_len bigint NOT NULL
    );
    INSERT INTO vexdb_hybrid.bm25_corpus_stats (n, total_len)
    SELECT count(*), coalesce(sum(doc_len), 0) FROM vexdb_hybrid.docs;

    CREATE TABLE vexdb_hybrid.bm25_term_stats (
        term text PRIMARY KEY,
        df bigint NOT NULL
    );
    INSERT INTO vexdb_hybrid.bm25_term_stats (term, df)
    SELECT term, count(*) FROM vexdb_hybrid.postings GROUP BY term;

    CREATE TRIGGER sync_bm25_stats_insert AFTER INSERT ON vexdb_hybrid.docs
        REFERENCING NEW TABLE AS new_docs FOR EACH STATEMENT
        EXECUTE FUNCTION vexdb_hybrid.sync_bm25_stats();
    CREATE TRIGGER sync_bm25_stats_update AFTER UPDATE ON vexdb_hybrid.docs
        REFERENCING OLD TABLE AS old_docs NEW TABLE AS new_docs FOR EACH STATEMENT
        EXECUTE FUNCTION vexdb_hybrid.sync_bm25_stats();
    CREATE TRIGGER sync_bm25_stats_delete AFTER DELETE ON vexdb_hybrid.docs
        REFERENCING OLD TABLE AS old_docs FOR EACH STATEMENT
        EXECUTE FUNCTION vexdb_hybrid.sync_bm25_stats();
    CREATE TRIGGER sync_bm25_stats_truncate AFTER TRUNCATE ON vexdb_hybrid.docs
        FOR EACH STATEMENT EXECUTE FUNCTION vexdb_hybrid.sync_bm25_stats();
END;
$$;

DO $$
BEGIN
    IF to_regclass('vexdb_hybrid.docs') IS NOT NULL THEN
        PERFORM vexdb_hybrid.init_bm25_stats();
    END IF;
END;
$$;

CREATE OR REPLACE FUNCTION vexdb_hybrid.init_corpus(dimensions integer) RETURNS void
LANGUAGE plpgsql STRICT AS $$
BEGIN
    EXECUTE format($ddl$
        CREATE TABLE vexdb_hybrid.docs (
            doc_id bigint PRIMARY KEY,
            content text NOT NULL,
            tokens text[] NOT NULL CHECK (
                coalesce(array_ndims(tokens), 1) = 1
                AND array_position(tokens, NULL) IS NULL
                AND array_position(tokens, '') IS NULL
            ),
            embedding @extschema@.floatvector(%s) NOT NULL
                CHECK (@extschema@.vector_norm(embedding) > 0),
            category text,
            doc_len integer GENERATED ALWAYS AS (cardinality(tokens)) STORED
        )
    $ddl$, dimensions);

    CREATE TABLE vexdb_hybrid.postings (
        term text NOT NULL,
        doc_id bigint NOT NULL REFERENCES vexdb_hybrid.docs ON DELETE CASCADE,
        tf integer NOT NULL CHECK (tf > 0),
        PRIMARY KEY (term, doc_id)
    );
    CREATE INDEX postings_doc_id_idx ON vexdb_hybrid.postings (doc_id);
    CREATE INDEX docs_embedding_idx ON vexdb_hybrid.docs
        USING vexdb_graph (embedding @extschema@.floatvector_cosine_ops);
    CREATE INDEX docs_identifiers_idx ON vexdb_hybrid.docs
        USING gin (vexdb_hybrid.identifier_terms(content));
    CREATE TRIGGER sync_postings
        AFTER INSERT OR UPDATE OF doc_id, tokens ON vexdb_hybrid.docs
        FOR EACH ROW EXECUTE FUNCTION vexdb_hybrid.sync_postings();
    PERFORM vexdb_hybrid.init_bm25_stats();
END;
$$;

CREATE OR REPLACE FUNCTION vexdb_hybrid.identifier_bm25(
    identifiers text[], query_terms text[], candidate_limit integer, category_filter text
) RETURNS TABLE (doc_id bigint, score double precision)
LANGUAGE sql STABLE AS $$
    WITH matched AS MATERIALIZED (
        SELECT d.doc_id, d.doc_len
        FROM vexdb_hybrid.docs d
        WHERE vexdb_hybrid.identifier_terms(d.content) && identifiers
          AND (category_filter IS NULL OR d.category = category_filter)
    ), terms AS (
        SELECT DISTINCT term FROM unnest(query_terms) t(term)
        WHERE term IS NOT NULL AND term <> ''
    ), hits AS MATERIALIZED (
        SELECT m.doc_id, m.doc_len, p.term, p.tf
        FROM matched m
        JOIN vexdb_hybrid.postings p ON p.doc_id = m.doc_id
        JOIN terms t ON t.term = p.term
    ), statistics AS MATERIALIZED (
        SELECT f.term, (c.total_len::numeric / c.n)::double precision AS avgdl,
               ln(1.0 + (c.n - f.df + 0.5) / (f.df + 0.5))::double precision AS idf
        FROM (SELECT DISTINCT h.term FROM hits h) hit_terms
        JOIN vexdb_hybrid.bm25_term_stats f USING (term)
        CROSS JOIN vexdb_hybrid.bm25_corpus_stats c
        WHERE c.n > 0
    ), contributions AS (
        SELECT h.doc_id, h.term,
               s.idf * (h.tf * 2.2) / (h.tf + 1.2 * (0.25 + 0.75 * h.doc_len / s.avgdl)) AS value
        FROM hits h JOIN statistics s ON s.term = h.term
        UNION ALL
        -- Preserve exact matches with no lexical tokens without a second doc join.
        SELECT m.doc_id, NULL::text, 0::double precision FROM matched m
    )
    SELECT c.doc_id, sum(c.value ORDER BY c.term NULLS LAST) AS score
    FROM contributions c
    GROUP BY c.doc_id
    ORDER BY score DESC, c.doc_id
    LIMIT candidate_limit;
$$;

CREATE OR REPLACE FUNCTION vexdb_hybrid.bm25_search(
    query_terms text[],
    top_k integer DEFAULT 10,
    category_filter text DEFAULT NULL
) RETURNS TABLE (doc_id bigint, bm25_score double precision)
LANGUAGE plpgsql STABLE AS $$
BEGIN
    IF top_k IS NULL OR top_k < 1 THEN
        RAISE EXCEPTION 'top_k must be positive' USING ERRCODE = '22023';
    END IF;

    RETURN QUERY
    WITH terms AS (
        SELECT DISTINCT token FROM unnest(query_terms) AS t(token)
        WHERE token IS NOT NULL AND token <> ''
    ), hits AS MATERIALIZED (
        SELECT p.doc_id, p.term, p.tf
        FROM terms AS t JOIN vexdb_hybrid.postings AS p ON p.term = t.token
    ), corpus AS (
        SELECT n, (total_len::numeric / n)::double precision AS avgdl
        FROM vexdb_hybrid.bm25_corpus_stats WHERE n > 0
    )
    SELECT h.doc_id,
           sum(ln(1.0 + (c.n - s.df + 0.5) / (s.df + 0.5))::double precision
               * (h.tf * 2.2) / (h.tf + 1.2 * (0.25 + 0.75 * d.doc_len / c.avgdl))
               ORDER BY h.term) AS score
    FROM hits AS h
    JOIN vexdb_hybrid.bm25_term_stats AS s ON s.term = h.term
    JOIN vexdb_hybrid.docs AS d ON d.doc_id = h.doc_id
    CROSS JOIN corpus AS c
    WHERE category_filter IS NULL OR d.category = category_filter
    GROUP BY h.doc_id
    ORDER BY score DESC, h.doc_id
    LIMIT top_k;
END;
$$;
