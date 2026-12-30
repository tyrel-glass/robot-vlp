from concurrent.futures import ThreadPoolExecutor
from itertools import product
import os
from pathlib import Path
import subprocess
import sys

def run(job):
    label = "_".join(job)
    seed, fold, variant = job
    trace = Path("folds") / seed / "results" / f"loro_b32_e222_fold_{int(fold):02d}_{variant}_trace.csv"
    if trace.is_file():
        return 0
    with (Path("fold_logs") / (label + ".log")).open("w") as log:
        result = subprocess.run([sys.executable, "-B", "fold.py", *job], stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, "MPLCONFIGDIR": str(Path(".mpl").resolve())})
    print(label, result.returncode, flush=True)
    return result.returncode

Path("fold_logs").mkdir(exist_ok=True)
jobs = list(product(("2026",), map(str, range(1, 11)),
                    ("full", "incremental", "no_vlp_heading", "vlp_only")))
if "--primary-only" not in sys.argv:
    jobs.extend(product(("2027", "2028"), map(str, range(1, 11)), ("full", "incremental")))
with ThreadPoolExecutor(max_workers=3) as pool:
    failed = sum(status != 0 for status in pool.map(run, jobs))
sys.exit(bool(failed))
