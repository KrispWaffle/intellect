#!/bin/sh
# run_passes.sh: vs_main.cpp built against main (MAIN, that build's intellect)
# and against #304 (HEAD), two passes, each at 16 threads and at 1, the two
# commits alternating which runs first. One-thread runs pin to CPU PIN_CPU (2,
# a performance core on the i7-12700), so both commits time the same core
# type. Each run holds /tmp/intellect-quiet.lock exclusively after announcing
# itself in /tmp/intellect-quiet.wanted, first waits up to 5 minutes for the
# one-minute load to fall below QUIET_LOAD (1.5), failing the run (exit 75)
# if it has not, then takes /tmp/intellect-gpu.lock, and passes.log records
# the load it started at. Each commit's program compiles once, holding the lock
# shared, into a cache of its own.
#   MAIN=/path/to/main/build/release/intellect HEAD=/path/to/304/build/release/intellect ./run_passes.sh
#   python3 compare.py
# Eight runs of about half a minute each.
: "${MAIN:?set MAIN to main's intellect}" "${HEAD:?set HEAD to #304's intellect}"
QUIET_LOAD=${QUIET_LOAD:-1.5}
PIN_CPU=${PIN_CPU:-2}
cd "$(dirname "$0")" || exit 1
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
for side in main head; do
  if [ $side = main ]; then bin=$MAIN; else bin=$HEAD; fi
  mkdir -p "$CACHE/$side"
  flock -s /tmp/intellect-quiet.lock "$bin" --cache-dir "$CACHE/$side" vs_main.cpp --samples 0 > /dev/null || exit 1
done
failed=0
claim() {
  until (set -C; : > /tmp/intellect-quiet.wanted) 2> /dev/null; do
    find /tmp/intellect-quiet.wanted -mmin +45 -delete 2> /dev/null
    sleep 30
  done
}
run() {
  side=$1 threads=$2 name=$1-cpu$2-pass$3
  if [ $side = main ]; then bin=$MAIN; else bin=$HEAD; fi
  pin=
  [ "$threads" = 1 ] && pin="taskset -c $PIN_CPU"
  claim
  (
    trap 'rm -f /tmp/intellect-quiet.wanted' EXIT
    trap 'exit 1' INT TERM
    flock -x /tmp/intellect-quiet.lock sh -c '
      waited=0
      while awk -v max="$1" "{ exit !(\$1 >= max) }" /proc/loadavg; do
        if [ $waited -ge 300 ]; then
          echo "$2: load $(cut -d" " -f1-3 /proc/loadavg) still at or above $1 after $waited s, not measured" >> passes.log
          exit 75
        fi
        sleep 10
        waited=$((waited + 10))
      done
      echo "$2: start load $(cut -d" " -f1-3 /proc/loadavg) after $waited s" >> passes.log
      shift 2
      exec flock -x /tmp/intellect-gpu.lock "$@"' sh "$QUIET_LOAD" "$name" \
      $pin "$bin" --cache-dir "$CACHE/$side" vs_main.cpp --threads "$threads" --out "$name.csv" > "$name.log" 2>&1
  )
  status=$?
  [ $status -eq 0 ] || failed=1
  echo "$name: exit $status rows $(wc -l < "$name.csv") load $(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)" >> passes.log
}
for pass in 1 2; do
  if [ $pass = 1 ]; then order="main head"; else order="head main"; fi
  for threads in 16 1; do
    for side in $order; do run $side $threads $pass; done
  done
done
exit $failed
