import inspect
import os
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(here.parent / 'iteration_3'))
import run_fold as baseline
seed, fold, variant = sys.argv[1:]
training = baseline.training
original = training.arrays
def windows(frame, variant):
    x, y, idx = original(frame, variant)
    keep = idx >= frame.index[2] + 19
    return x[keep], y[keep], idx[keep]
training.arrays = windows
code = inspect.getsource(training.trained).replace('set_random_seed(2026)', f'set_random_seed({int(seed)})')
exec(compile(code, training.__file__, 'exec'), vars(training))
baseline.OUT = here / 'folds' / seed / 'results'
baseline.MODELS = here / 'folds' / seed / 'models'
for path in (baseline.OUT, baseline.MODELS):
    path.mkdir(parents=True, exist_ok=True)
baseline.fit_fold(int(fold)-1, variant)
