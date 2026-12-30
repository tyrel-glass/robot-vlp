#!/bin/sh
set -eu
cd "$(dirname "$0")"
python="$HOME/miniforge3/envs/robot-vlp/bin/python"
mkdir -p logs
(sleep 5 && "$python" -B progress.py --watch) >> logs/progress.log 2>&1 &
exec /usr/bin/caffeinate -i "$python" -Bu queue_training.py >>queue.log 2>&1
