#!/bin/sh
set -eu
cd "$(dirname "$0")"
PY=../pcg_pilot/.venv/bin/python
count=4
pids=""
for i in 0 1 2 3
do
    "$PY" -u evaluate.py --shard "$i" --total "$count" > "eval_$i.log" 2>&1 &
    pids="$pids $!"
done
failed=0
for pid in $pids
do
    wait "$pid" || failed=1
done
if [ "$failed" != 0 ]; then
    tail -n 12 eval_*.log
    exit 1
fi
"$PY" summarize.py --parts "$count"
