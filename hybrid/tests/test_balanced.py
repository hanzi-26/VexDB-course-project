"""Proof that specialization has independent approval and one-call behavior."""
from pathlib import Path
import sys
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hybrid_client.balanced as api
from hybrid_client import SearchOptions


def main():
    policy = api.BalancedPolicy({'test'})
    approved = dict(policy=policy, context_id='test')
    conn = Mock()
    conn.execute.return_value.fetchall.return_value = []
    tokens = ['same', 'same']
    with patch.object(api, 'search', return_value='original') as original:
        cases = [{}, {'policy': policy}, dict(approved, context_id='unknown'),
                 dict(approved, category=''), dict(approved, policy=api.BalancedPolicy())]
        for changed in (dict(top_k=9), dict(vector_candidates=101), dict(bm25_candidates=49),
                        dict(text_weight=.25), dict(scoring_path='forward')):
            cases.append(dict(approved, options=SearchOptions(**changed)))
        for kw in cases:
            before = original.call_count
            assert api.search_balanced(conn, '[1,0]', tokens, **kw) == 'original'
            assert original.call_count == before+1
            assert original.call_args.args[2] is tokens
        conn.execute.assert_not_called()
        for vec, terms, kw in [([0,0], tokens, approved), ([float('inf')], tokens, approved),
                               ([1], 'raw', approved), ([1], [''], approved),
                               ([1], tokens, dict(approved, policy=api.PlanCachePolicy({'test'}))),
                               ([1], tokens, dict(approved, context_id=''))]:
            try:
                api.search_balanced(conn, vec, terms, **kw)
            except ValueError:
                pass
            else:
                raise AssertionError('invalid input accepted')
        conn.execute.assert_not_called()
        assert api.search_balanced(conn, [1,0], tokens, exclude_doc_id=9, **approved) == []
        assert conn.execute.call_count == 1
        assert conn.execute.call_args.args[1] == ('[1, 0]', tokens, 9)
        conn.execute.side_effect = RuntimeError('error')
        try:
            api.search_balanced(conn, '[1,0]', tokens, **approved)
        except RuntimeError:
            pass
        else:
            raise AssertionError('SQL error swallowed')
        assert original.call_count == len(cases) and conn.execute.call_count == 2
    print('balanced policy, fallback, validation and error propagation passed')


if __name__ == '__main__':
    main()
