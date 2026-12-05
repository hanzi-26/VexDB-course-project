CREATE SCHEMA vexdb_hybrid;

CREATE FUNCTION vexdb_hybrid.sync_postings() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'UPDATE' THEN
        IF NEW.doc_id <> OLD.doc_id THEN
            RAISE EXCEPTION 'doc_id is immutable' USING ERRCODE = '22023';
        END IF;
        IF NEW.tokens = OLD.tokens THEN
            RETURN NEW;
        END IF;
        DELETE FROM vexdb_hybrid.postings AS p WHERE p.doc_id = OLD.doc_id;
    END IF;

    INSERT INTO vexdb_hybrid.postings (term, doc_id, tf)
    SELECT token, NEW.doc_id, count(*)::integer
    FROM unnest(NEW.tokens) AS t(token)
    GROUP BY token;
    RETURN NEW;
END;
$$;

-- Corpus tables are created at runtime so regular PostgreSQL dumps own their data.
CREATE FUNCTION vexdb_hybrid.init_corpus(dimensions integer) RETURNS void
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
    CREATE TRIGGER sync_postings
        AFTER INSERT OR UPDATE OF doc_id, tokens ON vexdb_hybrid.docs
        FOR EACH ROW EXECUTE FUNCTION vexdb_hybrid.sync_postings();
END;
$$;

CREATE FUNCTION vexdb_hybrid.bm25_search(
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
    ), term_stats AS (
        SELECT h.term, count(*) AS df FROM hits AS h GROUP BY h.term
    ), corpus AS (
        SELECT count(*) AS n, avg(d.doc_len)::double precision AS avgdl
        FROM vexdb_hybrid.docs AS d
        HAVING count(*) > 0
    )
    SELECT h.doc_id,
           sum(ln(1.0 + (c.n - s.df + 0.5) / (s.df + 0.5))::double precision
               * (h.tf * 2.2) / (h.tf + 1.2 * (0.25 + 0.75 * d.doc_len / c.avgdl))
               ORDER BY h.term) AS score
    FROM hits AS h
    JOIN term_stats AS s ON s.term = h.term
    JOIN vexdb_hybrid.docs AS d ON d.doc_id = h.doc_id
    CROSS JOIN corpus AS c
    WHERE category_filter IS NULL OR d.category = category_filter
    GROUP BY h.doc_id
    ORDER BY score DESC, h.doc_id
    LIMIT top_k;
END;
$$;

CREATE FUNCTION vexdb_hybrid.hybrid_search(
    query_terms text[],
    query_vector @extschema@.floatvector,
    top_k integer DEFAULT 10,
    k_text integer DEFAULT 50,
    k_vec integer DEFAULT 50,
    fusion text DEFAULT 'rrf',
    category_filter text DEFAULT NULL
) RETURNS TABLE (
    doc_id bigint, bm25_score double precision, vector_distance double precision,
    text_rank bigint, vector_rank bigint, text_contribution double precision,
    vector_contribution double precision, hybrid_score double precision
)
LANGUAGE plpgsql STABLE AS $$
BEGIN
    IF top_k IS NULL OR k_text IS NULL OR k_vec IS NULL
       OR least(top_k, k_text, k_vec) < 1 THEN
        RAISE EXCEPTION 'top_k, k_text and k_vec must be positive' USING ERRCODE = '22023';
    END IF;
    IF fusion IS NULL OR fusion NOT IN ('rrf', 'linear') THEN
        RAISE EXCEPTION 'fusion must be rrf or linear' USING ERRCODE = '22023';
    END IF;
    IF query_vector IS NULL OR @extschema@.vector_norm(query_vector) <= 0 THEN
        RAISE EXCEPTION 'query_vector must be nonzero' USING ERRCODE = '22023';
    END IF;

    RETURN QUERY
    WITH text_hits AS (
        SELECT b.doc_id, b.bm25_score,
               row_number() OVER (ORDER BY b.bm25_score DESC, b.doc_id) AS rank,
               min(b.bm25_score) OVER () AS min_score,
               max(b.bm25_score) OVER () AS max_score
        FROM vexdb_hybrid.bm25_search(query_terms, k_text, category_filter) AS b
    ), vector_candidates AS MATERIALIZED (
        SELECT d.doc_id, d.embedding OPERATOR(@extschema@.<=>) query_vector AS distance
        FROM vexdb_hybrid.docs AS d
        WHERE category_filter IS NULL OR d.category = category_filter
        ORDER BY distance
        LIMIT k_vec
    ), vector_hits AS (
        SELECT v.doc_id, v.distance,
               row_number() OVER (ORDER BY v.distance, v.doc_id) AS rank
        FROM vector_candidates AS v
    ), contributions AS (
        SELECT coalesce(t.doc_id, v.doc_id) AS id, t.bm25_score, v.distance,
               t.rank AS trank, v.rank AS vrank,
               CASE fusion
                   WHEN 'rrf' THEN coalesce(1.0::double precision / (60 + t.rank), 0)
                   ELSE coalesce(0.6 * (t.bm25_score - t.min_score)
                                 / nullif(t.max_score - t.min_score, 0), 0)
               END AS tscore,
               CASE fusion
                   WHEN 'rrf' THEN coalesce(1.0::double precision / (60 + v.rank), 0)
                   ELSE coalesce(0.4 * (1.0 - v.distance), 0)
               END AS vscore
        FROM text_hits AS t FULL JOIN vector_hits AS v ON v.doc_id = t.doc_id
    )
    SELECT c.id, c.bm25_score, c.distance, c.trank, c.vrank,
           c.tscore, c.vscore, c.tscore + c.vscore AS score
    FROM contributions AS c
    ORDER BY score DESC, c.id
    LIMIT top_k;
END;
$$;
