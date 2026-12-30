#!/bin/sh
# Read the local queue report only and stop after completion or failure.
set -eu
cd "$(dirname "$0")"
next=$(($(date +%s)+3600))
primary=0
while true; do
  sleep 60
  now=$(date +%s)
  report=$(cat PROGRESS.md)
  phase=$(printf '%s\n' "$report" | sed -n '4p')
  title="LSTM rerun progress"
  done_flag=0
  case "$phase" in
    Verified*|Failed*|"Queue stopped"*) done_flag=1 ;;
    *) if [ -s PRIMARY.md ] && [ "$primary" -eq 0 ]; then
          primary=1
          title="Ten-run comparison ready"
       elif [ "$now" -lt "$next" ]; then
          continue
       fi ;;
  esac
  eta=$(printf '%s\n' "$report" | sed -n 's/^.*Approximate finish /Estimated finish /p')
  /usr/bin/osascript -e 'on run argv' -e 'display notification (item 1 of argv) with title (item 2 of argv)' -e 'end run' "$phase $eta" "$title"
  date
  printf '%s\n' "$phase $eta"
  if [ "$done_flag" -eq 1 ]; then exit 0; fi
  next=$((now+3600))
done
