"""Opt-in retrieval budgets. Does not change the default 1.12 API.

Configure ef_search once on a dedicated connection, outside a transaction
pooler's statement scope. The search call itself uses one SQL statement.
No new index, model, extension function or native library is installed.
"""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from .window_sql import _POINT, _FORWARD

_TEMPLATE = (Path(__file__).parent / 'sql/budget.sql').read_text()
_SQL = {name: _TEMPLATE.replace('/* LEXICAL_SCORE */', body)
        for name, body in (('point', _POINT), ('forward', _FORWARD))}


@dataclass(frozen=True)
class RetrievalBudget:
    ef_search: int = 100
    candidates: int = 40
    text_weight: float = .1
    normalization: str = 'window'

    def __post_init__(self):
        if (type(self.ef_search) is not int or type(self.candidates) is not int
                or not 10 <= self.candidates <= 2000
                or not self.candidates <= self.ef_search <= 65535):
            raise ValueError('require 10 <= candidates <= ef_search <= 65535')
        if not isfinite(self.text_weight) or not 0 < self.text_weight <= 1:
            raise ValueError('text_weight must be in (0, 1]')
        if self.normalization not in ('window', 'saturated_cosine'):
            raise ValueError('unknown normalization')


def configure_budget(connection, budget):
    """Session setting; callers sharing connections must restore it themselves."""
    connection.execute("SELECT set_config('vexdb.ef_search', %s, false)",
                       (str(budget.ef_search),))


def search_budget(connection, query_vector, query_terms, *, budget=None,
                  exclude_doc_id=None):
    """Return ten internal document IDs, using the corpus tokenizer's terms.

    This experimental API accepts a pre-encoded floatvector string, with the
    same dimension as the corpus. No independent lexical candidate expansion.
    Statistics are corpus-global. Business filters use the existing search API.
    Reduced ANN budgets are approximate; relevance non-regression needs data.
    """
    budget = budget or RetrievalBudget()
    terms = sorted(set(query_terms))
    rows = connection.execute(_SQL['forward' if len(terms) >= 24 else 'point'],
        dict(vector=query_vector, terms=terms, exclude=exclude_doc_id,
             candidates=budget.candidates, fetch=budget.candidates + 1,
             alpha=budget.text_weight, normalization=budget.normalization),
        prepare=True).fetchall()
    return [r[0] for r in rows]
