#!/bin/sh
BEFORE=$(realpath "${1:?usage: run.sh BEFORE_INTELLECT AFTER_INTELLECT}")
AFTER=$(realpath "${2:?usage: run.sh BEFORE_INTELLECT AFTER_INTELLECT}")
cd "$(dirname "$0")"
failed=0
OUT=results-convs.txt
LOG=$(mktemp)
{ uptime; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > "$OUT"
for pass in 1 2; do
  for shape in "1280 8" "1280 16" "640 32" "320 64"; do
    for kind in f32 f16 bf16; do
      for side in before after; do
        bin=$BEFORE; [ $side = after ] && bin=$AFTER
        printf "%s pass %s: " $side $pass >> "$OUT"
        timeout 600 flock -x /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock "$bin" convs.cpp $kind $shape 15 \
          > "$LOG" 2>&1
        status=$?
        grep -v Warning "$LOG" >> "$OUT"
        [ $status = 0 ] && grep -q "^$kind [0-9]* channels .*: median" "$LOG" || { echo "$side $kind $shape failed: $status" >> "$OUT"; failed=1; }
      done
    done
  done
done
uptime >> "$OUT"
rm -f "$LOG"
exit $failed
