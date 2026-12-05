-- Explicit maintenance, in one transaction. Does not truncate any postings.
LOCK TABLE vexdb_hybrid.docs IN SHARE ROW EXCLUSIVE MODE;
LOCK TABLE vexdb_hybrid.postings IN SHARE ROW EXCLUSIVE MODE;
UPDATE vexdb_hybrid.impact_settings SET anchor_avgdl=
 (SELECT greatest(1.,total_len::float8/nullif(n,0)) FROM vexdb_hybrid.bm25_corpus_stats);
UPDATE vexdb_hybrid.postings SET impact_norm=1.2*(.25+.75*impact_doc_len/
 (SELECT anchor_avgdl FROM vexdb_hybrid.impact_settings));
