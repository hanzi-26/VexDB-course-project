"""Verify frozen package payload and that its policy always preserves fallback."""
import json,sys,hashlib
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
import hybrid_client
import hybrid_client.guarded as guard


def main():
 manifest=json.loads((ROOT/('FROZEN-'+hybrid_client.__version__+'.json')).read_text())
 assert manifest['version']==hybrid_client.__version__
 for p,h in manifest['package_payload_sha256'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
 profile=manifest['deployment_profile'];assert profile['backend']=='original'
 assert manifest['production_plan_cache_allowlist']==[]
 from hybrid_client.balanced import BalancedPolicy
 assert manifest['production_balanced_allowlist']==[]
 assert not BalancedPolicy().approved_contexts
 contexts=manifest['plan_cache_performance_rejections']+[{'dataset':'unknown','clients':32}]
 calls=0
 marker=object()
 with patch.object(guard,'search',return_value=marker) as original,patch.object(guard,'search_original_exact',side_effect=AssertionError('optimized path executed')):
  for context in contexts:
   for category in (None,'even'):
    tokens=['common','rare'];before=original.call_count
    assert guard.search_guarded(None,'[1,.1,.1]',tokens,profile=profile,category=category) is marker
    assert original.call_count==before+1 and original.call_args.args[2] is tokens
    calls+=1
  original.side_effect=RuntimeError('database error')
  try:guard.search_guarded(None,'[1,.1,.1]',[],profile=profile)
  except RuntimeError:pass
  else:raise AssertionError('database error hidden')
 print(json.dumps({'status':'passed','fallback_cases':calls,'all_payload_hashes_match':True,'default':'original','database_errors_propagated':True}))


if __name__=='__main__':main()
