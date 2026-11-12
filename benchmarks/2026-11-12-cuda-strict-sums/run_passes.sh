#!/bin/sh
# run_passes.sh: two passes of each program, each holding the machine's GPU
# lock so that no other GPU job overlaps it. Compiles each program once, in a
# cache of its own, and runs that binary for both passes. INTELLECT names the
# release build's intellect when it is not on PATH.
INTELLECT=${INTELLECT:-intellect}
cd "$(dirname "$0")"
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
failed=0
for program in ${PROGRAMS:-strict_sums row_groups}; do
  name=$(echo "$program" | tr _ -)
  for pass in 1 2; do
    flock /tmp/intellect-gpu.lock "$INTELLECT" --cache-dir "$CACHE/$program" "$program.cpp" \
      > "$name-pass$pass.csv" 2> "$name-pass$pass.log"
    status=$?
    [ $status -eq 0 ] || failed=1
    echo "$name pass $pass: exit $status rows $(wc -l < "$name-pass$pass.csv") load $(cut -d' ' -f1-3 /proc/loadavg)" >> passes.log
  done
done
exit $failed
