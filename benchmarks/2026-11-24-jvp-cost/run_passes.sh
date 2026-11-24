#!/bin/sh
# run_passes.sh: jvp_cost.cpp through a Release intellect, two passes over the
# three rows, each row in its own process, the second pass in reverse order.
# Each run announces itself in /tmp/intellect-quiet.wanted, holds
# /tmp/intellect-quiet.lock exclusively and then /tmp/intellect-gpu.lock, and
# waits up to 5 minutes for the one-minute load to fall below QUIET_LOAD (1.5),
# failing unmeasured (exit 75) if it has not; passes.log records the load.
#   ./run_passes.sh /path/to/build/release/intellect
# Six runs of under ten seconds each, after the wait for a quiet machine.
BIN=${1:?pass the Release intellect}
QUIET_LOAD=${QUIET_LOAD:-1.5}
cd "$(dirname "$0")" || exit 1
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
flock -s /tmp/intellect-quiet.lock "$BIN" --cache-dir "$CACHE" jvp_cost.cpp --compiles 1 --runs 1 > /dev/null || exit 1
failed=0
claim() {
  until (set -C; : > /tmp/intellect-quiet.wanted) 2> /dev/null; do
    find /tmp/intellect-quiet.wanted -mmin +45 -delete 2> /dev/null
    sleep 30
  done
}
run() {
  row=$1 name=$1-pass$2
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
      env CUDA_VISIBLE_DEVICES=-1 "$BIN" --cache-dir "$CACHE" jvp_cost.cpp --compiles 5 --runs 30 --row "$row" \
      > "$name.csv" 2>&1
  )
  status=$?
  [ $status -eq 0 ] || failed=1
  echo "$name: exit $status $(date -u +%FT%TZ)" >> passes.log
}
for row in vjp jvp forward; do run $row 1; done
for row in forward jvp vjp; do run $row 2; done
exit $failed
