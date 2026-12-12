"""Public opt-in contract and fallback safety, without a database."""
from pathlib import Path
import sys
from unittest.mock import Mock,patch
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
import hybrid_client.plan_cache as pc
from hybrid_client import SearchOptions


def main():
 policy=pc.PlanCachePolicy({'calibrated-revision:16-readers'})
 c=Mock();c.execute.return_value.fetchall.return_value=[]
 with patch.object(pc,'search',return_value='original') as old:
  for kw in ({},{'policy':policy},{'policy':policy,'context_id':'unknown'}, {'policy':policy,'context_id':'calibrated-revision:16-readers','category':'x'}, {'policy':policy,'context_id':'calibrated-revision:16-readers','options':SearchOptions(top_k=1)}):
   tokens=['x'];assert pc.search_with_plan_cache(c,'[1,0,0]',tokens,**kw)=='original';assert old.call_args.args[2] is tokens
  c.execute.assert_not_called()
  assert pc.search_with_plan_cache(c,'[1,0,0]',['x'],policy=policy,context_id='calibrated-revision:16-readers')==[]
  assert c.execute.call_count==1
  for terms in ('text',[None],['']):
   before=c.execute.call_count
   try:pc.search_with_plan_cache(c,'[1,0,0]',terms,policy=policy,context_id='calibrated-revision:16-readers')
   except ValueError:pass
   else:raise AssertionError('invalid tokens')
   assert c.execute.call_count==before
  c.execute.side_effect=RuntimeError('SQL error');before=old.call_count
  try:pc.search_with_plan_cache(c,'[1,0,0]',[],policy=policy,context_id='calibrated-revision:16-readers')
  except RuntimeError:pass
  else:raise AssertionError('SQL error hidden')
  assert old.call_count==before
 print('public plan-cache context approval, fallback, validation and no-retry contracts passed')


if __name__=='__main__':main()
