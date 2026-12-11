"""Routing safety contracts without a live database."""
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from hybrid_client import SearchOptions
import hybrid_client.guarded as guard


def main():
    opts=SearchOptions();profile={'version':1,'options':asdict(opts),'backend':'routed','access_policy':{'short':'term_batch'}}
    legacy=object();routed=object()
    with patch.object(guard,'search',return_value=legacy) as old,patch.object(guard,'search_original_exact',return_value=routed) as new:
        assert guard.search_guarded(None,'[1,0,0]',['a'],profile=profile) is routed
        assert new.call_args.kwargs['access']=='term_batch'
        for p in (None,{},dict(profile,version=2),dict(profile,backend='original'),dict(profile,options={}),dict(profile,access_policy={'short':'unknown'})):
            assert guard.search_guarded(None,'[1,0,0]',['a'],profile=p) is legacy
        assert guard.search_guarded(None,'[1,0,0]',[str(i) for i in range(10)],profile=profile) is legacy
        assert guard.search_guarded(None,'[1,0,0]',['a'],profile=profile,category='x') is legacy
        assert guard.search_guarded(None,'[1,0,0]',['a'],profile=profile,options=SearchOptions(text_weight=.5)) is legacy
        for terms in ('text',b'text',[None],['']):
            before=old.call_count+new.call_count
            try:guard.search_guarded(None,'[1,0,0]',terms,profile=profile)
            except ValueError:pass
            else:raise AssertionError('bad tokens')
            assert before==old.call_count+new.call_count
        tokens=['a']
        with patch.object(guard,'asdict',side_effect=AssertionError('fallback rebuilt options')):
            assert guard.search_guarded(None,'[1,0,0]',tokens,profile=dict(profile,backend='original')) is legacy
            assert old.call_args.args[2] is tokens
        old.side_effect=RuntimeError('database failed')
        try:guard.search_guarded(None,'[1,0,0]',[],profile=None)
        except RuntimeError:pass
        else:raise AssertionError('database error hidden')
    print('guard routing safety: matching contract, version/options/filter/unseen-bin fallback, invalid input, error propagation passed')


if __name__=='__main__':main()
