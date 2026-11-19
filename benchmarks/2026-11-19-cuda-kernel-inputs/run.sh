#!/bin/sh
BEFORE=$(realpath "${BEFORE:?BEFORE names the intellect before the change}")
AFTER=$(realpath "${AFTER:?AFTER names the intellect after the change}")
cd "$(dirname "$0")"
OUT=results.txt
failed=0
flock -s /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock "$BEFORE" kernel_inputs.cpp --rounds 1 --runs 1 --layers 1 --width 64 --rows 64 > /dev/null || exit 1
flock -s /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock "$AFTER" kernel_inputs.cpp --rounds 1 --runs 1 --layers 1 --width 64 --rows 64 > /dev/null || exit 1
{ uptime; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > "$OUT"
for i in 1 2 3; do
  for case in kernel span call; do
    for side in before after; do
      build=$BEFORE; [ $side = after ] && build=$AFTER
      flock -x /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock sh -c '
        echo "== $0 $1 run $2, load $(cut -d" " -f1-3 /proc/loadavg)"
        shift 2
        exec timeout 600 /usr/bin/time -f "peak host memory %M KiB" "$@"' \
        $side $case $i "$build" kernel_inputs.cpp --case $case --rounds 9 --runs 16 \
        >> "$OUT" 2>&1 || { echo "$side $case run $i failed: $?" >> "$OUT"; failed=1; }
    done
  done
done
uptime >> "$OUT"
exit $failed
