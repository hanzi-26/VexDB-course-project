"""Opt-in original-score plan reuse, with an explicit deployment allowlist.

Context IDs identify caller-calibrated corpus/configuration revisions. They are
not authorization or live concurrency detection. The default always uses search.
"""
from dataclasses import dataclass
from pathlib import Path
import json
from math import isfinite
from .search import search,SearchOptions,SearchHit

_SQL=(Path(__file__).parent/'sql/plan_cache_install.sql').read_text()
_BODY=_SQL.split('AS $$',1)[1].rsplit('$$;',1)[0].strip()
_SIG='(public.floatvector,text[],integer,integer,integer,double precision,text,bigint,text)'


@dataclass(frozen=True)
class PlanCachePolicy:
    approved_contexts: frozenset[str]=frozenset()

    def __post_init__(self):
        values=self.approved_contexts
        if isinstance(values,(str,bytes)):raise ValueError('approved_contexts must be a collection of IDs')
        values=frozenset(values)
        if any(not isinstance(x,str) or not x for x in values):raise ValueError('invalid context ID')
        object.__setattr__(self,'approved_contexts',values)


def install_plan_cache(connection):
    """Atomically add an invoker function; reject unknown server/API contracts."""
    _install_checked(connection, _SQL)


def _install_checked(connection, ddl):
    with connection.transaction():
        version=int(connection.execute('SHOW server_version_num').fetchone()[0])
        if not 180000<=version<190000:raise ValueError('plan reuse is validated only on PostgreSQL18')
        row=connection.execute("SELECT e.extversion,p.prosrc,p.provolatile,p.prosecdef,p.proconfig FROM pg_extension e CROSS JOIN pg_proc p WHERE e.extname='vexdb_lite' AND p.oid=to_regprocedure(%s)",('vexdb_hybrid.search'+_SIG,)).fetchone()
        expected_config={'search_path=pg_catalog, public','plan_cache_mode=force_custom_plan'}
        if not row or row[0]!='1.12' or row[1].strip()!=_BODY or row[2]!='s' or row[3] or set(row[4] or [])!=expected_config:
            raise ValueError('require the unmodified public-schema 1.12 original search contract')
        connection.execute(ddl,prepare=False)


def uninstall_plan_cache(connection):
    """Remove only the optional function; dependencies cause an explicit error."""
    with connection.transaction():
        connection.execute('DROP FUNCTION IF EXISTS vexdb_hybrid.search_plan_cached'+_SIG)


def plan_cache_decision(*,policy=None,context_id=None,options=None,category=None):
    if policy is not None and not isinstance(policy,PlanCachePolicy):raise ValueError('invalid plan-cache policy')
    if context_id is not None and (not isinstance(context_id,str) or not context_id):raise ValueError('invalid context ID')
    if policy is None or context_id not in policy.approved_contexts:return 'original_unapproved_context'
    if category is not None:return 'original_filtered_request'
    if (options or SearchOptions())!=SearchOptions():return 'original_unvalidated_options'
    return 'plan_cached'


def search_with_plan_cache(connection,query_vector,query_terms=None,*,policy=None,context_id=None,
                           options=None,category=None,exclude_doc_id=None):
    """Reuse plans only for explicitly approved, unfiltered default contracts.

    Missing/unknown contexts, filters or different options call the original API
    once, before input copying. Errors propagate; there is no retry fallback.
    """
    if plan_cache_decision(policy=policy,context_id=context_id,options=options,category=category)!='plan_cached':
        return search(connection,query_vector,query_terms,options=options,category=category,exclude_doc_id=exclude_doc_id)
    options=options or SearchOptions()
    query_vector,terms=_inputs(query_vector,query_terms)
    params=(query_vector,terms,options.top_k,options.vector_candidates,options.bm25_candidates,options.text_weight,category,exclude_doc_id,options.scoring_path)
    return [SearchHit(*r) for r in connection.execute('SELECT * FROM vexdb_hybrid.search_plan_cached(%s::floatvector,%s::text[],%s,%s,%s,%s,%s,%s,%s)',params,prepare=True).fetchall()]


def _inputs(query_vector,query_terms):
    if not isinstance(query_vector,str):
        values=query_vector.tolist() if hasattr(query_vector,'tolist') else list(query_vector)
        if not values or not all(isfinite(x) for x in values) or not any(x!=0 for x in values):raise ValueError('invalid vector')
        query_vector=json.dumps(values,allow_nan=False)
    if isinstance(query_terms,(str,bytes)):raise ValueError('query_terms must be a token sequence')
    terms=list(query_terms or [])
    if any(not isinstance(t,str) or not t for t in terms):raise ValueError('invalid term')
    return query_vector,terms
