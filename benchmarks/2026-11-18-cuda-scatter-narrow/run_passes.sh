#!/bin/sh
# run_passes.sh PASS...: compiles narrow_sweep.cpp once, checks that the walk
# with its add made a multiply fails, then runs one pass per name. Each pass
# waits for a quiet machine (no compiler, cmake, ctest or nvcc, no GPU compute
# process and a 1-minute load below 2.5, three checks 30 s apart) and holds
# the machine's quiet and GPU locks. It writes PASS.csv and PASS.log here and
# a line with the load to passes.log, and exits nonzero if any pass fails.
# INTELLECT names the release build's intellect when it is not on PATH;
# PASS_TIMEOUT bounds each pass (default 30m).
#   ./run_passes.sh pass1 pass2
INTELLECT=${INTELLECT:-intellect}
cd "$(dirname "$0")" || exit 1
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
flock -s /tmp/intellect-quiet.lock "$INTELLECT" --cache-dir "$CACHE" narrow_sweep.cpp --none \
  > compile.log 2>&1 || { cat compile.log; exit 1; }
PROGRAM=$(echo "$CACHE"/*/program)
[ -x "$PROGRAM" ] || { echo "expected one compiled program, found: $PROGRAM"; exit 1; }
flock /tmp/intellect-gpu.lock "$PROGRAM" --samples 1 --reject > /dev/null 2> reject.log
grep -q "cuda_walk: output differs from the host loop" reject.log ||
  { echo "the walk without its add was not rejected:"; cat reject.log; exit 1; }
quiet() {
  ! pgrep -x 'cc1plus|cc1|cmake|ctest|nvcc' > /dev/null &&
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] &&
    awk '{exit !($1 < 2.5)}' /proc/loadavg
}
failed=0
for pass in "$@"; do
  calm=0
  while [ $calm -lt 3 ]; do
    if quiet; then calm=$((calm + 1)); else calm=0; sleep 30; fi
    [ $calm -gt 0 ] && [ $calm -lt 3 ] && sleep 30
  done
  before=$(cut -d' ' -f1-3 /proc/loadavg)
  flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock \
    timeout "${PASS_TIMEOUT:-30m}" "$PROGRAM" > "$pass.csv" 2> "$pass.log"
  status=$?
  [ $status -eq 0 ] || failed=1
  echo "$pass: exit $status rows $(tail -n +2 "$pass.csv" | wc -l) load before $before after $(cut -d' ' -f1-3 /proc/loadavg)" >> passes.log
done
exit $failed
