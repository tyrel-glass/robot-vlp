"""Fit and score one fold/variant using iteration 2's repaired model."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "iteration_2"))

import evaluate_iteration as prior
import fit_iteration as training

OUT = HERE / "results"
MODELS = HERE / "models"


def fit_fold(test, variant):
    val = (test + 1) % 10
    fit = [i for i in range(10) if i not in (test, val)]
    assert len(set(fit + [test, val])) == 10
    calibration = prior.calibrate([prior.runs[i] for i in fit])
    prepared = {i: prior.apply(prior.runs[i], calibration) for i in fit + [val]}
    label = f"loro_b32_e222_fold_{test+1:02d}_{variant}"
    history = OUT / f"{label}_history.csv"
    model_path = MODELS / f"{label}.keras"
    if model_path.exists() != history.exists():
        raise RuntimeError(f"Incomplete checkpoint/history pair for {label}")
    training.OUT, training.models = OUT, MODELS
    print(f"Starting {label}", flush=True)
    start = time.monotonic()
    model = training.trained(fit, val, variant, label, prepared)
    frame = prior.initialized(prior.apply(prior.runs[test], calibration))
    x, _, ix = training.arrays(frame, variant)
    position, heading = model.predict(x, batch_size=32, verbose=0)
    pose = prior.np.column_stack([position, prior.np.arctan2(heading[:, 0], heading[:, 1])])
    trace = prior.record(frame, pose, ix, test + 1, f"LSTM {variant}")
    trace[["x_m", "y_m", "heading_rad"]] = pose
    destination = OUT / f"{label}_trace.csv"
    temporary = destination.with_suffix(".tmp")
    trace.to_csv(temporary, index=False)
    temporary.replace(destination)
    print(json.dumps(dict(label=label, seconds=round(time.monotonic()-start, 1))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", type=int, choices=range(1, 11))
    parser.add_argument("variant", choices=["full", "incremental"])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    lock_dir = HERE / ".fit_locks"
    lock_dir.mkdir(exist_ok=True)
    with (lock_dir / f"{args.fold:02d}_{args.variant}.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        fit_fold(args.fold - 1, args.variant)
