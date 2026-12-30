#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin="$HOME/miniforge3/envs/robot-vlp/bin/python"
export MPLCONFIGDIR="$PWD/.mpl"
while [[ ! -f filter_fold_trace.csv ]] || [[ "$(find folds/2026/results -name '*_trace.csv' | wc -l)" -lt 40 ]]; do
    if grep -q '^Traceback' comparison_filters.log fold_logs/2026*log; then
        echo 'Comparison job failed. See logs.'
        exit 1
    fi
    sleep 15
done
"$python_bin" -B comparison.py replay
for analysis in bias_diagnostic.py capture_matched.py handover.py deployed_capture_check/replay_capture.py refresh_results.py \
                extend_pairs.py check_recovery.py training_drift.py spatial_separation.py reference_check_folds.py; do
    "$python_bin" -B "$analysis"
done
cd manuscript
bash scripts/build_submission_manuscripts.sh
