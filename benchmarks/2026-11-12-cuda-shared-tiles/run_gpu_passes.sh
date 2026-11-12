#!/bin/sh
# run_gpu_passes.sh <name>...: one sweep pass per name, written to <name>.csv,
# each holding the machine's GPU lock so that no other GPU job overlaps it.
# Exits nonzero if a pass fails. INTELLECT names the release build's intellect
# when it is not on PATH.
INTELLECT=${INTELLECT:-intellect}
cd "$(dirname "$0")"
# Compile once and run that program for every pass, so later edits to the
# source tree cannot change what is measured. A cache of its own holds that
# one program and no other.
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
"$INTELLECT" --cache-dir "$CACHE" shared_sweep.cpp --set none --out /dev/null > compile.log 2>&1 || { cat compile.log; exit 1; }
PROGRAM=$(echo "$CACHE"/*/program)
[ -x "$PROGRAM" ] || { echo "expected one compiled program, found: $PROGRAM"; exit 1; }
failed=0
for name in "$@"; do
  flock /tmp/intellect-gpu.lock "$PROGRAM" ${SWEEP_ARGS:---set all} --out "$name.csv" > "$name.log" 2>&1
  status=$?
  [ $status -eq 0 ] || failed=1
  echo "$name: exit $status rows $(wc -l < "$name.csv") load $(cut -d' ' -f1-3 /proc/loadavg)" >> passes.log
done
exit $failed
