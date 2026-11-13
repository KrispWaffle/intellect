#!/bin/sh
# run_passes.sh: two passes of reduction_tile.cpp, each holding the machine's
# GPU lock so that no other GPU job overlaps it. Compiles the program once, in
# a cache of its own, and runs that binary for both passes, so later edits to
# the source tree cannot change what is measured. INTELLECT names the release
# build's intellect when it is not on PATH. Before each pass it waits, up to
# QUIET_MINUTES (default 120), until nothing is building or testing.
INTELLECT=${INTELLECT:-intellect}
cd "$(dirname "$0")"
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
busy() { pgrep -af "[c]test|[n]inja|[c]c1plus|[n]vcc|[i]ntellect_|[c]make" > /dev/null; }
flock /tmp/intellect-gpu.lock "$INTELLECT" --cache-dir "$CACHE" reduction_tile.cpp --set none > compile.log 2>&1
PROGRAM=$(echo "$CACHE"/*/program)
[ -x "$PROGRAM" ] || { cat compile.log; echo "expected one compiled program, found: $PROGRAM"; exit 1; }
rm -f compile.log
failed=0
for pass in 1 2; do
  waited=0
  while busy; do
    [ $waited -ge $(( ${QUIET_MINUTES:-120} * 60 )) ] && { echo "tile pass $pass: machine stayed busy" >> passes.log; exit 1; }
    sleep 15; waited=$((waited + 15))
  done
  before=$(cut -d' ' -f1-3 /proc/loadavg)
  flock /tmp/intellect-gpu.lock "$PROGRAM" > "tile-pass$pass.csv" 2> "tile-pass$pass.log"
  status=$?
  [ $status -eq 0 ] || failed=1
  echo "tile pass $pass: exit $status rows $(wc -l < "tile-pass$pass.csv") load before $before after $(cut -d' ' -f1-3 /proc/loadavg) busy during $(busy && echo yes || echo no)" >> passes.log
done
exit $failed
