#!/bin/sh
set -eu
cd "$(dirname "$0")"
pids=""
for a in 'train 0 2' 'train 1 2' 'validation 0 1' 'test 0 1'
do
  set -- $a
  ../pcg_pilot/.venv/bin/python -u formal.py "$@" > "formal_$1_$2.log" 2>&1 &
  pids="$pids $!"
done
failure=0
for pid in $pids
do
  wait "$pid" || failure=1
done
tail -n 3 formal_*.log
exit "$failure"
