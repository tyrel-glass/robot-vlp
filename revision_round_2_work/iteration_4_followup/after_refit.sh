#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MPLCONFIGDIR="$PWD/.mpl"
python_bin="$HOME/miniforge3/envs/robot-vlp/bin/python"
while [ ! -f fits/incremental_replay.csv ]; do
    if grep -q '^Traceback' fits/incremental.log; then
        exit 1
    fi
    sleep 15
done
"$python_bin" -B recovery.py > recovery.log 2>&1
"$python_bin" -B secondary.py grid > grid.log 2>&1
"$python_bin" -B rss.py > rss.log 2>&1
"$python_bin" -B initialization.py > initialization.log 2>&1
