-- Opt-in impact-ordered posting access path, on an initialized 1.12 corpus.
-- Run the entire file in one transaction. Backfill/index build locks writes.
-- An immutable avgdl anchor orders candidates only; final BM25 uses live stats.
LOCK TABLE vexdb_hybrid.docs IN SHARE ROW EXCLUSIVE MODE;
LOCK TABLE vexdb_hybrid.postings IN SHARE ROW EXCLUSIVE MODE;

CREATE TABLE vexdb_hybrid.impact_settings (
 singleton boolean PRIMARY KEY DEFAULT true CHECK(singleton),
 anchor_avgdl double precision NOT NULL CHECK(anchor_avgdl>0),
 format_version integer NOT NULL DEFAULT 1 CHECK(format_version=1)
);
INSERT INTO vexdb_hybrid.impact_settings(anchor_avgdl)
SELECT greatest(1.,total_len::float8/nullif(n,0)) FROM vexdb_hybrid.bm25_corpus_stats;
-- Preserve existing aggregate-stat readers/writers' access to the new anchor.
-- No broader privileges than SELECT on the existing corpus statistics.
DO $$
DECLARE reader record; target_role text;
BEGIN
 FOR reader IN
  SELECT a.grantee FROM pg_class c CROSS JOIN LATERAL
   aclexplode(coalesce(c.relacl,acldefault('r',c.relowner))) a
  WHERE c.oid='vexdb_hybrid.bm25_corpus_stats'::regclass AND a.privilege_type='SELECT'
 LOOP
  target_role:=CASE WHEN reader.grantee=0 THEN 'PUBLIC' ELSE quote_ident(pg_get_userbyid(reader.grantee)) END;
  EXECUTE 'GRANT SELECT ON vexdb_hybrid.impact_settings TO '||target_role;
 END LOOP;
END;
$$;

ALTER TABLE vexdb_hybrid.postings ADD COLUMN impact_doc_len integer;
ALTER TABLE vexdb_hybrid.postings ADD COLUMN impact_norm double precision;
UPDATE vexdb_hybrid.postings p
SET impact_doc_len=d.doc_len,impact_norm=1.2*(.25+.75*d.doc_len/s.anchor_avgdl)
FROM vexdb_hybrid.docs d CROSS JOIN vexdb_hybrid.impact_settings s
WHERE d.doc_id=p.doc_id;
ALTER TABLE vexdb_hybrid.postings ALTER COLUMN impact_doc_len SET NOT NULL;
ALTER TABLE vexdb_hybrid.postings ALTER COLUMN impact_norm SET NOT NULL;
ALTER TABLE vexdb_hybrid.postings ADD CONSTRAINT impact_length_positive CHECK(impact_doc_len>0);
ALTER TABLE vexdb_hybrid.postings ADD CONSTRAINT impact_norm_positive CHECK(impact_norm>0);
ALTER TABLE vexdb_hybrid.postings ADD COLUMN impact_value double precision
 GENERATED ALWAYS AS (tf*2.2/(tf+impact_norm)) STORED;
CREATE INDEX postings_impact_idx ON vexdb_hybrid.postings
 (term,impact_value DESC,doc_id) INCLUDE(tf,impact_doc_len);
-- Replace the old doc-only helper, retaining its FK/delete access prefix.
-- Full query-term point scoring can now avoid posting heap visits as well.
DROP INDEX vexdb_hybrid.postings_doc_id_idx;
CREATE INDEX postings_doc_id_idx ON vexdb_hybrid.postings
 (doc_id,term) INCLUDE(tf,impact_doc_len);

-- Compute document normalization once per document write, not once per token.
-- Keep upstream/local sync_postings unchanged for a reversible uninstall.
CREATE FUNCTION vexdb_hybrid.sync_impact_postings() RETURNS trigger
LANGUAGE plpgsql SET search_path=pg_catalog,public AS $$
DECLARE norm double precision;
BEGIN
 IF TG_OP='UPDATE' THEN
  IF NEW.doc_id<>OLD.doc_id THEN
   RAISE EXCEPTION 'doc_id is immutable' USING ERRCODE='22023';
  END IF;
  IF NEW.tokens=OLD.tokens THEN RETURN NEW; END IF;
  DELETE FROM vexdb_hybrid.postings WHERE doc_id=OLD.doc_id;
 END IF;
 SELECT 1.2*(.25+.75*NEW.doc_len/s.anchor_avgdl) INTO STRICT norm
 FROM vexdb_hybrid.impact_settings s;
 INSERT INTO vexdb_hybrid.postings(term,doc_id,tf,impact_doc_len,impact_norm)
 SELECT token,NEW.doc_id,count(*)::integer,NEW.doc_len,norm
 FROM unnest(NEW.tokens) tok(token) GROUP BY token;
 RETURN NEW;
END;
$$;
DROP TRIGGER sync_postings ON vexdb_hybrid.docs;
CREATE TRIGGER sync_postings AFTER INSERT OR UPDATE OF doc_id,tokens
 ON vexdb_hybrid.docs FOR EACH ROW EXECUTE FUNCTION vexdb_hybrid.sync_impact_postings();

COMMENT ON INDEX vexdb_hybrid.postings_impact_idx IS
'Approximate bounded lexical candidate generation. Anchor-normalized impacts; exact final BM25 uses current avgdl. Not exact WAND/Seismic.';
