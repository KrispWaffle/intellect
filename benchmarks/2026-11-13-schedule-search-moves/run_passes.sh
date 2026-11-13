#!/bin/sh
# run_passes.sh: two runs of search_moves.cpp on the CPU and two on the GPU,
# the GPU runs holding the machine's GPU lock so that no other GPU job
# overlaps them. Compiles the program once, in a cache of its own, and runs
# that binary every time, so later edits to the source tree cannot change
# what is measured. INTELLECT names the release build's intellect when it is
# not on PATH. Before each run it waits, up to QUIET_MINUTES (default 120),
# until nothing is building or testing.
INTELLECT=${INTELLECT:-intellect}
cd "$(dirname "$0")"
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
busy() { pgrep -af "[c]test|[n]inja|[c]c1plus|[n]vcc|[i]ntellect_|[c]make" > /dev/null; }
# Without an argument the program prints its usage; the call compiles it.
"$INTELLECT" --cache-dir "$CACHE" search_moves.cpp > compile.log 2>&1
PROGRAM=$(echo "$CACHE"/*/program)
[ -x "$PROGRAM" ] || { cat compile.log; echo "expected one compiled program, found: $PROGRAM"; exit 1; }
rm -f compile.log
failed=0
for run in 1 2; do
  for device in cpu cuda; do
    waited=0
    while busy; do
      [ $waited -ge $(( ${QUIET_MINUTES:-120} * 60 )) ] && { echo "$device run $run: machine stayed busy" >> passes.log; exit 1; }
      sleep 15; waited=$((waited + 15))
    done
    before=$(cut -d' ' -f1-3 /proc/loadavg)
    if [ $device = cuda ]; then
      flock /tmp/intellect-gpu.lock "$PROGRAM" cuda > "cuda-run$run.csv" 2> "cuda-run$run.log"
    else
      "$PROGRAM" cpu > "cpu-run$run.csv" 2> "cpu-run$run.log"
    fi
    status=$?
    [ $status -eq 0 ] || failed=1
    echo "$device run $run: exit $status rows $(wc -l < "$device-run$run.csv") load before $before after $(cut -d' ' -f1-3 /proc/loadavg) busy during $(busy && echo yes || echo no)" >> passes.log
  done
done
exit $failed
