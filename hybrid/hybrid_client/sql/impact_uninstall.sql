-- Transactional rollback of the optional access path; corpus data is retained.
LOCK TABLE vexdb_hybrid.docs IN SHARE ROW EXCLUSIVE MODE;
LOCK TABLE vexdb_hybrid.postings IN SHARE ROW EXCLUSIVE MODE;
DROP TRIGGER sync_postings ON vexdb_hybrid.docs;
CREATE TRIGGER sync_postings AFTER INSERT OR UPDATE OF doc_id,tokens
 ON vexdb_hybrid.docs FOR EACH ROW EXECUTE FUNCTION vexdb_hybrid.sync_postings();
DROP FUNCTION vexdb_hybrid.sync_impact_postings();
DROP INDEX vexdb_hybrid.postings_impact_idx;
DROP INDEX vexdb_hybrid.postings_doc_id_idx;
CREATE INDEX postings_doc_id_idx ON vexdb_hybrid.postings(doc_id);
ALTER TABLE vexdb_hybrid.postings DROP COLUMN impact_value;
ALTER TABLE vexdb_hybrid.postings DROP COLUMN impact_norm;
ALTER TABLE vexdb_hybrid.postings DROP COLUMN impact_doc_len;
DROP TABLE vexdb_hybrid.impact_settings;
