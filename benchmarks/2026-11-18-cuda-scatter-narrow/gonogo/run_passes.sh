#!/bin/sh
# run_passes.sh PASS...: waits for a quiet machine (no compiler, cmake, ctest
# or nvcc, no GPU compute process, 1-minute load below 2.5, three checks 30 s
# apart), then runs one pass per name under the quiet and GPU locks, writing
# PASS.csv, PASS.log and a line to passes.log with the load before and after.
cd "$(dirname "$0")" || exit 1
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
quiet() {
  ! pgrep -x 'cc1plus|cc1|cmake|ctest|nvcc|ld' > /dev/null &&
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] &&
    awk '{exit !($1 < 2.5)}' /proc/loadavg
}
failed=0
for pass in "$@"; do
  calm=0
  while [ $calm -lt 3 ]; do
    if quiet; then calm=$((calm + 1)); else calm=0; fi
    [ $calm -lt 3 ] && sleep 30
  done
  before=$(cut -d' ' -f1-3 /proc/loadavg)
  flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock \
    timeout 900 ./narrow_gonogo > "$pass.csv" 2> "$pass.log"
  status=$?
  [ $status -eq 0 ] || failed=1
  echo "$pass: exit $status rows $(tail -n +2 "$pass.csv" | wc -l) load before $before after $(cut -d' ' -f1-3 /proc/loadavg) at $(date -Is)" >> passes.log
done
exit $failed
