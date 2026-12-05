"""Single-statement ANN100 and bounded BM25 scoring, without native changes."""
from pathlib import Path

_TEMPLATE=(Path(__file__).parent/'sql/window_fused.sql').read_text()
_POINT="""
 SELECT c.doc_id,coalesce(sum(t.idf*(p.tf*2.2)/
 (p.tf+1.2*(0.25+0.75*c.doc_len/t.avgdl)) ORDER BY t.term),0)::float8 AS bm25
 FROM candidates c CROSS JOIN terms t
 LEFT JOIN LATERAL (
 SELECT p.tf FROM vexdb_hybrid.postings p
 WHERE p.term=t.term AND p.doc_id=c.doc_id LIMIT 1
 ) p ON true GROUP BY c.doc_id
"""
_FORWARD="""
 SELECT c.doc_id,coalesce(sum(t.idf*(h.tf*2.2)/
 (h.tf+1.2*(0.25+0.75*c.doc_len/t.avgdl)) ORDER BY t.term),0)::float8 AS bm25
 FROM candidates c CROSS JOIN LATERAL (
 SELECT token,count(*)::integer AS tf FROM unnest(c.tokens) tok(token)
 WHERE token IN (SELECT term FROM terms) GROUP BY token
 ) h JOIN terms t ON t.term=h.token GROUP BY c.doc_id
"""
STATEMENTS={name:_TEMPLATE.replace('/* LEXICAL_SCORE */',body)
            for name,body in [('point',_POINT),('forward',_FORWARD)]}


def scored_window(connection,vector,terms,depth=100,exclude=None):
    """Return all ANN100 candidates and fused scores; only `depth` get BM25.

    Unscored candidates retain dense contribution with zero BM25. This does
    not add independent lexical recall. Terms must use the corpus tokenizer.
    """
    if depth not in (20,50,100):
        raise ValueError('depth must be 20, 50 or 100')
    return connection.execute(STATEMENTS['forward' if len(terms)>=24 else 'point'],
        dict(vector=vector,terms=terms,depth=depth,exclude=exclude),prepare=True).fetchall()
