#!/bin/bash
# Waits for a quiet machine, then runs three interleaved passes of main and branch
# with stage timing off, and the branch with it on, under the exclusive locks.
set -u
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "${1:-$here/passes.txt}")
quiet=0
while [ $quiet -lt 3 ]; do
  busy=$(pgrep -c -x 'ctest|cmake|cc1plus|cicc|ptxas|nvcc' || true)
  load=$(cut -d' ' -f1 /proc/loadavg)
  if [ "$busy" -eq 0 ] && awk -v l="$load" 'BEGIN{exit !(l < 2.5)}'; then quiet=$((quiet + 1)); else quiet=0; fi
  sleep 20
done
flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock bash -c '
  set -e
  cd "$1"
  {
    echo "start $(date -Is) load $(cut -d" " -f1-3 /proc/loadavg)"
    nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader || true
    for pass in 1 2 3; do
      echo "pass $pass"
      for c in "chain 1" "chain 64" "step 3"; do
        echo -n "main   off  "; ./bench-main $c
        echo -n "branch off  "; ./bench-branch $c
        echo -n "branch on   "; ./bench-branch $c on
      done
    done
    echo "end $(date -Is) load $(cut -d" " -f1-3 /proc/loadavg)"
  } > "$2" 2>&1
' run_passes "$here" "$out"
