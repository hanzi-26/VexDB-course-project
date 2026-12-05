"""Bounded independent lexical recall on VexDB, with atomic posting maintenance.

Optional schema installation is explicit and reversible. This is approximate
impact-ordered retrieval, not exact WAND and not a reproduction of Seismic.
"""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

_DIR=Path(__file__).parent/'sql'
_TEMPLATE=(_DIR/'impact_search.sql').read_text()
_POINT='''
 SELECT l.doc_id,coalesce(sum(t.idf*(p.tf*2.2)/
 (p.tf+1.2*(.25+.75*p.impact_doc_len/t.avgdl)) ORDER BY t.term),0)::float8 AS bm25
 FROM lexical_candidates l CROSS JOIN all_terms t
 JOIN LATERAL (
  SELECT p.tf,p.impact_doc_len FROM vexdb_hybrid.postings p
  WHERE p.term=t.term AND p.doc_id=l.doc_id LIMIT 1
 ) p ON true
 GROUP BY l.doc_id
'''
_FORWARD='''
 SELECT l.doc_id,coalesce(sum(t.idf*(h.tf*2.2)/
 (h.tf+1.2*(.25+.75*d.doc_len/t.avgdl)) ORDER BY t.term),0)::float8 AS bm25
 FROM lexical_candidates l JOIN vexdb_hybrid.docs d USING(doc_id)
 CROSS JOIN LATERAL (
  SELECT token,count(*)::integer AS tf FROM unnest(d.tokens) tok(token)
  WHERE token IN (SELECT term FROM all_terms) GROUP BY token
 ) h JOIN all_terms t ON t.term=h.token GROUP BY l.doc_id
'''
_TEMPLATES={name:_TEMPLATE.replace('/* LEXICAL_SCORE */',body)
            for name,body in (('point',_POINT),('forward',_FORWARD))}
_SQL={name:template.replace('/* OUTPUT */','SELECT doc_id FROM fused ORDER BY score DESC,distance,doc_id LIMIT 10')
      for name,template in _TEMPLATES.items()}
_DETAILS={name:template.replace('/* OUTPUT */',
 'SELECT doc_id,distance,bm25,ann_hit,lexical_hit,score,'
 '(SELECT count(*) FROM impact_hits) AS posting_rows '
 'FROM fused ORDER BY score DESC,distance,doc_id') for name,template in _TEMPLATES.items()}
_LEXICAL={name:template.replace('/* OUTPUT */',
 'SELECT l.doc_id FROM lexical_scores l JOIN vexdb_hybrid.docs d USING(doc_id) '
 'ORDER BY l.bm25 DESC,l.doc_id LIMIT 10') for name,template in _TEMPLATES.items()}


@dataclass(frozen=True)
class ImpactOptions:
    ann_candidates: int=40
    lexical_candidates: int=20
    max_terms: int=8
    per_term: int=16
    text_weight: float=.1
    fusion: str='cosine'
    rrf_k: int=60

    def __post_init__(self):
        counts=(self.ann_candidates,self.lexical_candidates,self.max_terms,self.per_term,self.rrf_k)
        if any(type(v) is not int for v in counts):raise ValueError('budgets must be integers')
        if not 10<=self.ann_candidates<=200 or not 1<=self.lexical_candidates<=100:
            raise ValueError('invalid candidate budget')
        if not 1<=self.max_terms<=16 or not 1<=self.per_term<=64 or self.max_terms*(self.per_term+1)>1024:
            raise ValueError('candidate posting budget exceeds 1024 returned rows')
        if self.fusion not in ('cosine','rrf') or not 1<=self.rrf_k<=1000:
            raise ValueError('invalid fusion')
        if not isfinite(self.text_weight) or not 0<self.text_weight<1:
            raise ValueError('weight must be between zero and one')


def install_impact(connection):
    """One transactional migration on an initialized corpus; takes write locks.

    Call during a maintenance window or on a replica. This does not update the
    extension version or change its native library. Reinstallation is an error.
    """
    with connection.transaction():connection.execute((_DIR/'impact_install.sql').read_text(),prepare=False)


def uninstall_impact(connection):
    with connection.transaction():connection.execute((_DIR/'impact_uninstall.sql').read_text(),prepare=False)


def _parameters(vector,terms,options,exclude):
    return dict(vector=vector,terms=sorted(set(terms)),exclude=exclude,
        ann=options.ann_candidates,fetch=options.ann_candidates+1,
        lexical=options.lexical_candidates,max_terms=options.max_terms,
        per_term_fetch=options.per_term+1,weight=options.text_weight,
        fusion=options.fusion,rrf_k=options.rrf_k)


def search_impact(connection,vector,terms,*,options=None,exclude_doc_id=None):
    """One SQL call returning Top10 internal IDs. Session ef is caller managed.

    vector is a pre-encoded floatvector string; terms use the corpus tokenizer.
    A sparse score is evaluated only for lexical candidates. Zero contribution
    for the rest is not an evaluated BM25 zero. No category filtering; for RLS,
    docs visibility is enforced before final ranking, with global statistics.
    Caller controls statement_timeout; database errors are not silently hidden.
    """
    options=options or ImpactOptions()
    params=_parameters(vector,terms,options,exclude_doc_id)
    return [r[0] for r in connection.execute(_SQL['forward' if len(params['terms'])>=24 else 'point'],params,prepare=True).fetchall()]


def inspect_impact(connection,vector,terms,*,options=None,exclude_doc_id=None):
    """Untimed diagnostics: entire union pool and measured posting rows."""
    options=options or ImpactOptions()
    params=_parameters(vector,terms,options,exclude_doc_id)
    return connection.execute(_DETAILS['forward' if len(params['terms'])>=24 else 'point'],params,prepare=True).fetchall()


def search_lexical(connection,terms,*,options=None,exclude_doc_id=None):
    """Approximate lexical-only baseline: bounded candidates, full BM25 scores."""
    options=options or ImpactOptions()
    params=_parameters('[1]',terms,options,exclude_doc_id)
    return [r[0] for r in connection.execute(_LEXICAL['forward' if len(params['terms'])>=24 else 'point'],params,prepare=True).fetchall()]


def impact_status(connection):
    """Cheap operational metadata. Anchor drift affects approximate recall."""
    row=connection.execute('SELECT s.anchor_avgdl,g.total_len::float8/nullif(g.n,0),'
        "pg_relation_size('vexdb_hybrid.postings_impact_idx'),i.indisvalid,"
        "pg_relation_size('vexdb_hybrid.postings_doc_id_idx') "
        'FROM vexdb_hybrid.impact_settings s CROSS JOIN vexdb_hybrid.bm25_corpus_stats g '
        "CROSS JOIN pg_index i WHERE i.indexrelid='vexdb_hybrid.postings_impact_idx'::regclass").fetchone()
    return dict(anchor_avgdl=row[0],current_avgdl=row[1],anchor_ratio=row[1]/row[0] if row[1] is not None else None,
                index_bytes=row[2],index_valid=row[3],covering_helper_bytes=row[4])
