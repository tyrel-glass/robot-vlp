"""Run a bounded number of independent CPU fits and retain individual logs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent

def run(job):
    fold, variant = job
    label = f"fold_{fold:02d}_{variant}"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(HERE / ".mpl"),
               TF_NUM_INTRAOP_THREADS="2", TF_NUM_INTEROP_THREADS="2")
    with (HERE / "logs" / f"{label}.log").open("a") as log:
        result = subprocess.run([sys.executable, "-u", "run_fold.py", str(fold), variant],
                                cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT)
    print(label, result.returncode, flush=True)
    return result.returncode

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--skip-first", action="store_true")
    args = parser.parse_args()
    (HERE / "logs").mkdir(exist_ok=True)
    jobs = [(fold, variant) for fold in range(1, 11) for variant in ("full", "incremental")]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        failures = sum(code != 0 for code in pool.map(run, jobs[args.skip_first:]))
    sys.exit(bool(failures))
