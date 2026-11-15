#!/bin/sh
# run_passes.sh PASS...: runs reductions.cpp once per named pass, writing
# PASS.csv and PASS.log here and a line to passes.log; exits nonzero if any
# pass fails. SWEEP_ARGS goes to every pass (default: the full `all` set).
# Compiles the program once, in a cache of its own, so later edits to the
# source tree cannot change what is measured. The program takes the
# machine's locks per row, so this waits for nothing. INTELLECT names the
# release build's intellect when it is not on PATH; PASS_TIMEOUT bounds each
# pass (default 3h).
#   INTELLECT=../../build/release/intellect ./run_passes.sh pass1 pass2
INTELLECT=${INTELLECT:-intellect}
[ $# -gt 0 ] || { echo "usage: run_passes.sh PASS..." >&2; exit 2; }
cd "$(dirname "$0")" || exit 1
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
flock -s /tmp/intellect-quiet.lock "$INTELLECT" --cache-dir "$CACHE" reductions.cpp --set none > compile.log 2>&1
PROGRAM=$(echo "$CACHE"/*/program)
[ -x "$PROGRAM" ] || { cat compile.log; echo "expected one compiled program, found: $PROGRAM"; exit 1; }
rm -f compile.log
failed=0
for pass in "$@"; do
  # SWEEP_ARGS splits into words on purpose.
  timeout "${PASS_TIMEOUT:-3h}" "$PROGRAM" $SWEEP_ARGS > "$pass.csv" 2> "$pass.log"
  status=$?
  [ $status -eq 0 ] || failed=1
  echo "$pass: exit $status rows $(tail -n +2 "$pass.csv" | wc -l) load $(cut -d' ' -f1-3 /proc/loadavg)" >> passes.log
done
exit $failed
