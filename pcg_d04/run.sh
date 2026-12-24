#!/bin/sh
set -eu
cd "$(dirname "$0")"
pids=""
for i in 0 1 2 3
do
  ../pcg_pilot/.venv/bin/python -u run.py "$i" > "run_$i.log" 2>&1 &
  pids="$pids $!"
done
failed=0
for p in $pids
do
  wait "$p" || failed=1
done
tail -n 4 run_*.log
exit "$failed"
