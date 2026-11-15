#!/bin/sh
# run_passes.sh <name>...: one pass of lanes_sweep.cpp per name, written to
# <name>.csv with its progress in <name>.log. The program takes the machine's
# quiet lock itself, per row, so no pass waits for a quiet machine first.
# Compiles the program once, in a cache of its own, and runs that binary for
# every pass, so later edits to the source tree cannot change what is
# measured. Each pass is stopped after PASS_TIMEOUT (default 120m).
# SWEEP_ARGS replaces the sweep's "--set all", and INTELLECT names the release
# build's intellect when it is not on PATH. Exits nonzero if a pass fails.
INTELLECT=${INTELLECT:-intellect}
cd "$(dirname "$0")"
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
flock -s /tmp/intellect-quiet.lock "$INTELLECT" --cache-dir "$CACHE" lanes_sweep.cpp --set none --out /dev/null > compile.log 2>&1
PROGRAM=$(echo "$CACHE"/*/program)
[ -x "$PROGRAM" ] || { cat compile.log; echo "expected one compiled program, found: $PROGRAM"; exit 1; }
rm -f compile.log
failed=0
for name in "$@"; do
  timeout "${PASS_TIMEOUT:-120m}" "$PROGRAM" ${SWEEP_ARGS:---set all} --out "$name.csv" > "$name.log" 2>&1
  status=$?
  [ $status -eq 0 ] || failed=1
  echo "$name: exit $status rows $(tail -n +2 "$name.csv" 2>/dev/null | wc -l) load $(cut -d' ' -f1-3 /proc/loadavg)" >> passes.log
done
exit $failed
