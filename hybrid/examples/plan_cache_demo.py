"""Installed-package demo; libpq PGHOST/PGPORT/PGUSER/PGPASSWORD/PGDATABASE env."""
import argparse,json
from dataclasses import asdict
import psycopg
from hybrid_client.plan_cache import install_plan_cache,uninstall_plan_cache,PlanCachePolicy,plan_cache_decision,search_with_plan_cache

p=argparse.ArgumentParser()
p.add_argument('action',choices=('install','uninstall','query'))
p.add_argument('--vector',help='vector literal matching the existing corpus dimension')
p.add_argument('--terms',default='[]',help='JSON token array')
p.add_argument('--context')
p.add_argument('--approved-context',action='append',default=[],help='operator-calibrated deployment ID; defaults to no approvals')
args=p.parse_args()
with psycopg.connect('',autocommit=True) as conn:
 if args.action=='install':install_plan_cache(conn);print('optional function installed')
 elif args.action=='uninstall':uninstall_plan_cache(conn);print('optional function uninstalled')
 else:
  if not args.vector:p.error('--vector required for query')
  policy=PlanCachePolicy(frozenset(args.approved_context))
  decision=plan_cache_decision(policy=policy,context_id=args.context)
  hits=search_with_plan_cache(conn,args.vector,json.loads(args.terms),policy=policy,context_id=args.context)
  print(json.dumps({'decision':decision,'hits':[asdict(x) for x in hits]}))
