"""One-query field parity demo using libpq environment variables.

Use an isolated test database with 1.12 and an initialized, populated corpus.
The transaction rolls back its own function. A name collision fails closed.
"""
import argparse
from dataclasses import asdict
import json
import psycopg

from hybrid_client import search
from hybrid_client.balanced import BalancedPolicy, install_balanced, search_balanced


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vector', required=True, help='vector literal matching corpus dimension')
    parser.add_argument('--terms', default='[]', help='JSON token array')
    parser.add_argument('--exclude', type=int)
    args = parser.parse_args()
    terms = json.loads(args.terms)
    if not isinstance(terms, list):
        parser.error('--terms must be a JSON array')
    with psycopg.connect('', autocommit=True) as conn:
        with conn.transaction(force_rollback=True):
            conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ')
            conn.execute('SET LOCAL vexdb.ef_search=100')
            install_balanced(conn)
            before = search(conn, args.vector, terms, exclude_doc_id=args.exclude)
            after = search_balanced(conn, args.vector, terms, exclude_doc_id=args.exclude,
                                    policy=BalancedPolicy({'demo'}), context_id='demo')
            if not before:
                raise RuntimeError('no rows returned, use a populated corpus')
            if before != after:
                raise RuntimeError('returned fields differ from original search')
    print(json.dumps(dict(fields_match=True, hits=[asdict(x) for x in after]), indent=2))


if __name__ == '__main__':
    main()
