#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin="$HOME/miniforge3/envs/robot-vlp/bin/python"
export MPLCONFIGDIR="$PWD/.mpl"
while ! test -f held_support.csv || ! test -f recovery_results.csv || ! test -f rss_results.csv || ! test -f initialization_trace.csv || ! test -f grid_replay_trace.csv || ! test -f spatial_fold_trace.csv || [ "$(find folds -name '*_trace.csv' | wc -l)" -lt 60 ] || [ "$(find fits -name '*_replay.csv' | wc -l)" -lt 5 ]; do
    if grep -q '^Traceback' fits/*.log fold_logs/*.log recovery.log grid.log rss.log initialization.log 2>/dev/null; then
        echo 'Training error. See fit logs.'
        exit 1
    fi
    sleep 30
done
while [ ! -f manuscript/build/verification.json ] && [ ! -s draft_build.log ]; do sleep 15; done
"$python_bin" -B integrate.py
cd manuscript
bash scripts/build_submission_manuscripts.sh
