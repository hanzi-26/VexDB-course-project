"""Regression: a suspended host must not receive an uninterrupted-soak pass."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'diagnostics'))
from load_accounting import ClockCheck,accounting

c=ClockCheck(1000.,20.)
assert c.sample(1060.,80.)
assert not c.sample(4660.,140.)  # wall advanced during sleep, active clock did not
assert not ClockCheck(100.,10.).sample(90.,11.)  # backward wall-clock adjustment
assert accounting(100,80,78,2,10)['unsent']==10
assert accounting(100,80,78,2,20)['failure_fraction_of_attempted']==.22
assert accounting(10,0,0,0,0)['failure_fraction_of_attempted'] is None
try:accounting(10,8,7,0,0)
except ValueError:pass
else:raise AssertionError('Lost request was accepted')
print('Clock divergence and success/error/rejection/unsent accounting passed.')
