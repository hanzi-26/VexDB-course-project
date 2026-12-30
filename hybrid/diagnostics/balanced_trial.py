"""Paired installed-client replay. Keep raw timings and identical query schedules."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import sys
from threading import Barrier, Event
from time import perf_counter as clock
import uuid

import hybrid_client
from hybrid_client import search
from hybrid_client.balanced import (BalancedPolicy, install_balanced,
                                    search_balanced, uninstall_balanced)
from hybrid_client.plan_cache import (PlanCachePolicy, install_plan_cache,
                                      search_with_plan_cache, uninstall_plan_cache)
import optimize_hybrid as opt
from budget_trial import split_queries
from preserved_trial import configure
from standard_metrics import quality
from sift_concurrency import settings, write_json
import numpy as np
import psycopg
from psycopg import sql

ROOT = Path(__file__).resolve().parents[1]
CALLS = {
    'original': (search, {}),
    'cached': (search_with_plan_cache, dict(policy=PlanCachePolicy({'trial'}), context_id='trial')),
    'balanced': (search_balanced, dict(policy=BalancedPolicy({'trial'}), context_id='trial')),
}


def call(c, method, query):
    _, terms, vec, exclude = query
    fn, kwargs = CALLS[method]
    return fn(c, vec, terms, exclude_doc_id=exclude, **kwargs)


def measure(cfg, qs, ref, clients, method, repeat, seconds, requests, prefix, *,
            setup=configure, execute=call):
    # Fixed-count arms have identical queries. Timed arms loop this schedule.
    rng = np.random.default_rng(20261213 + repeat)
    schedule = []
    while len(schedule) < requests:
        schedule.extend(rng.permutation(len(qs)).tolist())
    schedule = schedule[:requests]
    sync = {}
    start = Barrier(clients, action=lambda: sync.update(t=clock()))
    ready = Barrier(clients)
    stop = Event()
    samples = []

    def sample():
        with psycopg.connect(**cfg, autocommit=True) as c:
            while not stop.wait(.25):
                if 't' in sync:
                    rows = c.execute("""SELECT coalesce(wait_event_type,'CPU/active'),count(*)
                        FROM pg_stat_activity WHERE application_name=%s AND state='active'
                        GROUP BY 1""", (prefix,)).fetchall()
                    samples.append((clock()-sync['t'],dict(rows)))

    def worker(w):
        try:
            with psycopg.connect(**cfg, autocommit=True, application_name=prefix) as c:
                setup(c)
                ready.wait(timeout=90)
                for j in range(32):
                    execute(c, method, qs[schedule[(w+j*clients) % requests]])
                start.wait(timeout=90)
                t0 = sync['t']
                rows = []
                idx = w
                while True:
                    if seconds:
                        if clock()-t0 >= seconds:
                            break
                    elif idx >= requests:
                        break
                    q = qs[schedule[idx % requests]]
                    begin = clock()
                    ids = tuple(h.doc_id for h in execute(c, method, q))
                    end = clock()
                    if ids != ref[q[0]]:
                        raise AssertionError((q[0], method, ids, ref[q[0]]))
                    rows.append((w, q[0], begin-t0, (end-begin)*1000))
                    idx += clients
                return rows, end-t0
        except BaseException:
            ready.abort()
            start.abort()
            raise

    with ThreadPoolExecutor(max_workers=clients+1) as pool:
        observer = pool.submit(sample) if seconds else None
        try:
            parts = list(pool.map(worker, range(clients)))
        finally:
            stop.set()
            if observer:
                observer.result()
    wall = max(t for _, t in parts)
    raw = [row for rows, _ in parts for row in rows]
    return dict(start_monotonic=sync['t'], wall=wall, requests=len(raw), qps=len(raw)/wall, samples=samples,
                **percentiles(raw)), raw


def percentiles(raw):
    return dict(zip(('p50','p95','p99'), np.percentile([x[3] for x in raw], [50,95,99]).tolist()))


def evaluate(cfg, dataset, ids, qs, labels, args, state, save):
    excluded = {d:i+1 for i,d in enumerate(ids)}
    queries = [(*q, excluded.get(q[0])) for q in qs]
    ref = {}
    values = []
    with psycopg.connect(**cfg, autocommit=True) as c:
        with c.transaction():
            install_plan_cache(c)
            install_balanced(c)
        try:
            with psycopg.connect(**cfg, autocommit=True) as check:
                configure(check)
                for q in queries:
                    baseline = call(check, 'original', q)
                    for mode in ('cached','balanced'):
                        if baseline != call(check, mode, q):
                            raise AssertionError((dataset, q[0], mode))
                    ref[q[0]] = tuple(h.doc_id for h in baseline)
                    values.append(quality([ids[h.doc_id-1] for h in baseline], labels[q[0]]))
            ndcg, recall = np.mean(values, axis=0)
            state['quality'][dataset] = dict(count=len(ref), ndcg=float(ndcg), recall=float(recall))
            save()
            for clients in args.clients:
                order = ['original','balanced'] if args.pair else list(CALLS)
                for r in range(len(order)):
                    for mode in order[r:]+order[:r]:
                        name = f'{dataset}-{clients}-{r}-{mode}'
                        metrics, raw = measure(cfg, queries, ref, clients, mode, r,
                                               args.seconds, args.requests, 'trial_'+name)
                        file = name+'.json'
                        (args.output/file).write_text(json.dumps(raw))
                        state['runs'].append(dict(dataset=dataset, clients=clients, repeat=r,
                                                  method=mode, raw=file, **metrics))
                        save()
                        print(name, *(round(metrics[k],2) for k in ('qps','p50','p95','p99')), flush=True)
        finally:
            with c.transaction():
                uninstall_balanced(c)
                uninstall_plan_cache(c)
            state['cleaned'].append(dataset)
            save()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', choices=(*opt.BENCHMARKS,'scifact'),
                        default=[*opt.BENCHMARKS,'scifact'])
    parser.add_argument('--clients', nargs='+', type=int, default=[1,16])
    parser.add_argument('--seconds', type=int, default=0)
    parser.add_argument('--requests', type=int, default=512)
    parser.add_argument('--pair', action='store_true', help='Two orders of original vs balanced')
    args = parser.parse_args()
    if not 1 <= min(args.clients) <= max(args.clients) <= args.requests or args.seconds < 0:
        parser.error('invalid workload size')
    lock = (ROOT/'baselines/runner.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    args.output.mkdir(parents=True, exist_ok=False)
    state = dict(status='running', module=hybrid_client.__file__, version=hybrid_client.__version__,
                 seconds=args.seconds, pair=args.pair, schedule_length=args.requests, warm_per_worker=32,
                 quality={}, runs=[], cleaned=[])
    def save():
        write_json(args.output/'summary.json', state)
    save()
    cfg = settings()
    for dataset in args.datasets:
        if dataset == 'scifact':
            from access_cost_trial import build_scifact
            db = 'balanced_' + uuid.uuid4().hex[:10]
            with psycopg.connect(**cfg, dbname='postgres', autocommit=True) as admin:
                admin.execute(sql.SQL('CREATE DATABASE {} TEMPLATE template0').format(sql.Identifier(db)))
                try:
                    _,_,ids,qs,labels,_ = build_scifact(cfg, db)
                    evaluate(dict(cfg, dbname=db), dataset, ids, qs, labels, args, state, save)
                finally:
                    admin.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(db)))
        else:
            db = 'vexdb_impact_'+dataset.replace('-', '_')+'_20261203'
            ids,qs,labels,_ = opt.inputs(dataset)
            evaluate(dict(cfg, dbname=db), dataset, ids, split_queries(qs)[1], labels, args, state, save)
    state['status'] = 'complete'
    save()


if __name__ == '__main__':
    main()
