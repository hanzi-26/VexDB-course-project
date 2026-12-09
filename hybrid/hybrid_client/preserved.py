"""Independent retrieval with explicit, preserved per-branch budgets.

No schema changes. Caller owns ef_search, timeout and snapshot. Exact lexical
retrieval needs the existing bm25_search API; impact needs install_impact.
"""
from dataclasses import dataclass
from math import isfinite
from .impact import _TEMPLATE, _POINT


@dataclass(frozen=True)
class PreservedOptions:
    ann_candidates: int = 100
    lexical_candidates: int = 100
    lexical_source: str = 'exact'
    fusion: str = 'rrf'
    text_weight: float = .5
    rrf_k: int = 60
    max_terms: int = 12
    per_term: int = 32

    def __post_init__(self):
        for name in ('ann_candidates', 'lexical_candidates', 'rrf_k', 'max_terms', 'per_term'):
            if type(getattr(self, name)) is not int:
                raise ValueError(name + ' must be an integer')
        if not 10 <= self.ann_candidates <= 2000 or not 1 <= self.lexical_candidates <= 2000:
            raise ValueError('invalid candidate budget')
        if not 1 <= self.rrf_k <= 1000 or not 1 <= self.max_terms <= 16 or not 1 <= self.per_term <= 64:
            raise ValueError('invalid retrieval parameter')
        if self.lexical_source not in ('exact', 'impact') or self.fusion not in ('rrf', 'cross_rrf'):
            raise ValueError('invalid retrieval or fusion mode')
        if not isfinite(self.text_weight) or not 0 <= self.text_weight <= 1:
            raise ValueError('invalid text weight')


def statement(options):
    prefix = _TEMPLATE.split(', cross_scored AS MATERIALIZED')[0]
    if options.lexical_source == 'exact':
        prefix = prefix.split(', selected_terms AS MATERIALIZED')[0] + ''', lexical_scores AS MATERIALIZED (
 SELECT b.doc_id,b.bm25_score AS bm25
 FROM vexdb_hybrid.bm25_search(%(terms)s::text[],%(lex_fetch)s) b
 JOIN vexdb_hybrid.docs d USING(doc_id)
 WHERE %(exclude)s::bigint IS NULL OR b.doc_id<>%(exclude)s::bigint
 ORDER BY b.bm25_score DESC,b.doc_id LIMIT %(lexical)s
)'''
    else:
        prefix = prefix.replace('/* LEXICAL_SCORE */', _POINT)
    prefix += ''', lexical AS MATERIALIZED (
 SELECT l.*,row_number() OVER(ORDER BY bm25 DESC,doc_id) AS lexical_rank
 FROM lexical_scores l JOIN vexdb_hybrid.docs d USING(doc_id)
 ORDER BY bm25 DESC,doc_id LIMIT %(lexical)s
), pool AS MATERIALIZED (
 SELECT doc_id FROM dense UNION SELECT doc_id FROM lexical
)'''
    if options.fusion == 'rrf':
        # Keep branch ranks; lexical-only documents do not receive dense credit.
        return prefix + ''', dr AS MATERIALIZED (
 SELECT *,row_number() OVER(ORDER BY distance,doc_id) AS dense_rank FROM dense
), ranked AS (
 SELECT p.doc_id,a.distance,l.bm25,a.doc_id IS NOT NULL AS ann_hit,
 l.doc_id IS NOT NULL AS lexical_hit,a.dense_rank,l.lexical_rank
 FROM pool p LEFT JOIN dr a USING(doc_id) LEFT JOIN lexical l USING(doc_id)
), fused AS (
 SELECT *,coalesce((1.-%(weight)s::float8)/(%(rrf_k)s+dense_rank),0.)
 +coalesce(%(weight)s::float8/(%(rrf_k)s+lexical_rank),0.) AS score FROM ranked
)
'''
    # Evaluate BOTH scores for every member of exactly the same union pool.
    full = _POINT.replace('lexical_candidates l', 'pool l')
    return prefix + ''', complete_bm AS MATERIALIZED (
''' + full + '''), scored AS MATERIALIZED (
 SELECT p.doc_id,coalesce(a.distance,d.embedding <=> %(vector)s::floatvector) AS distance,
 coalesce(b.bm25,0.) AS bm25,a.doc_id IS NOT NULL AS ann_hit,l.doc_id IS NOT NULL AS lexical_hit
 FROM pool p JOIN vexdb_hybrid.docs d USING(doc_id)
 LEFT JOIN dense a USING(doc_id) LEFT JOIN lexical l USING(doc_id)
 LEFT JOIN complete_bm b USING(doc_id)
), ranked AS (
 SELECT *,row_number() OVER(ORDER BY distance,doc_id) AS dense_rank,
 row_number() OVER(ORDER BY bm25 DESC,doc_id) AS lexical_rank FROM scored
), fused AS (
 SELECT *,(1.-%(weight)s::float8)/(%(rrf_k)s+dense_rank)
 +%(weight)s::float8/(%(rrf_k)s+lexical_rank) AS score FROM ranked
)
'''


def parameters(vector, terms, options, exclude):
    if isinstance(terms, (str, bytes)):
        raise ValueError('terms must be a token sequence')
    terms = sorted(set(terms))
    if any(not isinstance(t, str) or not t for t in terms):
        raise ValueError('terms must contain nonempty strings')
    return dict(vector=vector, terms=terms, exclude=exclude,
                ann=options.ann_candidates, fetch=options.ann_candidates+1,
                lexical=options.lexical_candidates, lex_fetch=options.lexical_candidates+1,
                max_terms=options.max_terms, per_term_fetch=options.per_term+1,
                weight=options.text_weight, rrf_k=options.rrf_k)


def inspect_preserved(connection, vector, terms, *, options=None, exclude_doc_id=None):
    """Untimed union diagnostics: IDs, scores, membership, branch ranks."""
    options = options or PreservedOptions()
    sql = statement(options) + 'SELECT doc_id,distance,bm25,ann_hit,lexical_hit,score,dense_rank,lexical_rank FROM fused ORDER BY score DESC,doc_id'
    return connection.execute(sql, parameters(vector, terms, options, exclude_doc_id), prepare=True).fetchall()


def search_preserved(connection, vector, terms, *, options=None, exclude_doc_id=None):
    """One SQL round trip, Top10 IDs only; no embedding inference included."""
    options = options or PreservedOptions()
    sql = statement(options) + 'SELECT doc_id FROM fused ORDER BY score DESC,doc_id LIMIT 10'
    return [r[0] for r in connection.execute(sql, parameters(vector, terms, options, exclude_doc_id), prepare=True).fetchall()]
