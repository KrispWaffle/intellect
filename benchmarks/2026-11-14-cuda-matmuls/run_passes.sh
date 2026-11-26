#!/bin/sh
# run_passes.sh <name>...: one pass of matmuls.cpp per name, with SWEEP_ARGS
# (default --set all), written to <name>-plain.csv, <name>-transposed.csv and
# <name>-views.csv and its output to <name>.log. The program takes the machine's locks per row.
# A pass is stopped after PASS_TIMEOUT (default 3h: a pass of --set all times
# for about 20 minutes, the rest is waiting for other jobs' locks). Each pass
# appends its exit code, rows and load to passes.log; exits nonzero if a pass
# fails. INTELLECT names the release build's intellect when it is not on PATH.
INTELLECT=${INTELLECT:-intellect}
PASS_TIMEOUT=${PASS_TIMEOUT:-3h}
cd "$(dirname "$0")"
# Compile once and run that program for every pass, so later edits to the
# source tree cannot change what is measured. A cache of its own holds that
# one program and no other.
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
flock -s /tmp/intellect-quiet.lock "$INTELLECT" --cache-dir "$CACHE" matmuls.cpp --set none --out /dev/null \
  > compile.log 2>&1 || { cat compile.log; exit 1; }
PROGRAM=$(echo "$CACHE"/*/program)
[ -x "$PROGRAM" ] || { echo "expected one compiled program, found: $PROGRAM"; exit 1; }
failed=0
for name in "$@"; do
  rm -f "$name-plain.csv" "$name-transposed.csv" "$name-views.csv"
  timeout "$PASS_TIMEOUT" "$PROGRAM" ${SWEEP_ARGS:---set all} --out "$name" > "$name.log" 2>&1
  status=$?
  [ $status -eq 0 ] || failed=1
  rows=$(cat "$name-plain.csv" "$name-transposed.csv" "$name-views.csv" 2>/dev/null | grep -cv -e '^family,' -e '^view,')
  echo "$name: exit $status rows $rows load $(cut -d' ' -f1-3 /proc/loadavg)" >> passes.log
done
exit $failed
