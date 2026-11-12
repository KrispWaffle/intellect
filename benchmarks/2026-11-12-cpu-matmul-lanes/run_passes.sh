#!/bin/sh
# run_passes.sh <name>...: one sweep pass per name, written to <name>.csv, each
# started once no other process has used more than 30% of a CPU in three
# checks 10 s apart, or after 15 minutes of waiting. Rows record how busy the
# machine was (other_cpus). Exits nonzero if a pass fails. SWEEP_ARGS replaces
# the sweep's "--set all", and INTELLECT names the release build's intellect
# when it is not on PATH.
INTELLECT=${INTELLECT:-intellect}
cd "$(dirname "$0")"
# Compile once and run that program for every pass, so later edits to the
# source tree cannot change what is measured. A cache of its own holds that
# one program and no other.
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
"$INTELLECT" --cache-dir "$CACHE" lanes_sweep.cpp --set none --out /dev/null > compile.log 2>&1 || { cat compile.log; exit 1; }
PROGRAM=$(echo "$CACHE"/*/program)
[ -x "$PROGRAM" ] || { echo "expected one compiled program, found: $PROGRAM"; exit 1; }
failed=0
busy() { ps -eo pcpu,comm --sort=-pcpu | awk 'NR>1 && $2 != "ps" && $1 > 30 {found=1} END{exit !found}'; }
for name in "$@"; do
  quiet=0; waited=0
  while [ $quiet -lt 3 ] && [ $waited -lt 900 ]; do
    if busy; then quiet=0; else quiet=$((quiet + 1)); fi
    sleep 10; waited=$((waited + 10))
  done
  echo "$name: started after ${waited}s, quiet checks $quiet" >> passes.log
  "$PROGRAM" ${SWEEP_ARGS:---set all} --out "$name.csv" > "$name.log" 2>&1
  status=$?
  [ $status -eq 0 ] || failed=1
  echo "$name: exit $status rows $(wc -l < "$name.csv")" >> passes.log
done
exit $failed
