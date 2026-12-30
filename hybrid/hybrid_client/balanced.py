"""Opt-in fixed 1.12 balanced scorer. Independent of generic-plan approvals."""
from dataclasses import dataclass
from pathlib import Path
from .plan_cache import PlanCachePolicy, _inputs, _install_checked
from .search import SearchHit, SearchOptions, search

_DIR = Path(__file__).parent / 'sql'
_QUERY = (_DIR / 'balanced_query.sql').read_text()
# Ignore point misses in the aggregate. The outer left join restores zeros.
_POINT = """CROSS JOIN terms t
    CROSS JOIN LATERAL (
        SELECT p.tf FROM vexdb_hybrid.postings p
        WHERE p.term=t.term AND p.doc_id=c.doc_id LIMIT 1
    ) h"""
_FORWARD = """CROSS JOIN LATERAL (
        SELECT tok.token,count(*)::integer AS tf FROM unnest(c.tokens) tok(token)
        WHERE tok.token IN (SELECT t.term FROM terms t) GROUP BY tok.token
    ) h JOIN terms t ON t.term=h.token"""
# Only package constants enter the template. All request values remain bound.
_DDL = (_DIR / 'balanced_install.sql').read_text().format(
    forward=_QUERY.format(tokens=', d.tokens', access=_FORWARD, path='forward'),
    point=_QUERY.format(tokens='', access=_POINT, path='point'),
)
_FIXED = SearchOptions(top_k=10, vector_candidates=100, bm25_candidates=50,
                       text_weight=0.3, scoring_path='auto')


@dataclass(frozen=True)
class BalancedPolicy:
    """Independent approval. The older plan-cache policy cannot authorize this SQL."""
    approved_contexts: frozenset[str] = frozenset()

    def __post_init__(self):
        ids = PlanCachePolicy(self.approved_contexts).approved_contexts
        object.__setattr__(self, 'approved_contexts', ids)


def install_balanced(connection):
    """Install both static branches in one invoker function, checking 1.12."""
    _install_checked(connection, _DDL)


def uninstall_balanced(connection):
    with connection.transaction():
        connection.execute('DROP FUNCTION IF EXISTS vexdb_hybrid.search_balanced'
                           '(public.floatvector,text[],bigint)')


def search_balanced(connection, query_vector, query_terms=None, *, policy=None,
                    context_id=None, options=None, category=None, exclude_doc_id=None):
    """Use the original API once for all unapproved or non-default requests."""
    if policy is not None and not isinstance(policy, BalancedPolicy):
        raise ValueError('invalid balanced policy')
    if context_id is not None and (not isinstance(context_id, str) or not context_id):
        raise ValueError('invalid context ID')
    if (policy is None or context_id not in policy.approved_contexts
            or category is not None or (options or SearchOptions()) != _FIXED):
        return search(connection, query_vector, query_terms, options=options,
                      category=category, exclude_doc_id=exclude_doc_id)
    vector, terms = _inputs(query_vector, query_terms)
    rows = connection.execute(
        'SELECT * FROM vexdb_hybrid.search_balanced(%s::floatvector,%s::text[],%s::bigint)',
        (vector, terms, exclude_doc_id), prepare=True).fetchall()
    return [SearchHit(*row) for row in rows]
