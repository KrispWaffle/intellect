#!/bin/sh
# Usage: BUILD=build/release benchmarks/2026-11-22-cuda-scratch-reuse/run.sh
# Owns /tmp/intellect-quiet.wanted while it runs, and takes
# /tmp/intellect-quiet.lock exclusively and /tmp/intellect-gpu.lock for each
# process; do not wrap it in either lock.
BUILD=$(realpath "${BUILD:?BUILD names a release build directory}")
cd "$(dirname "$0")"
OUT=results-$(hostname).txt
timed() {
  flock -x /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock sh -c '
    echo "== $0, load $(cut -d" " -f1-3 /proc/loadavg)"; exec timeout 600 "$@"' "$@"
}
flock -s /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock \
  "$BUILD/intellect" training_step.cpp --reuse off --steps 2 --width 32 --context 16 > /dev/null || exit 1
until (set -C; : > /tmp/intellect-quiet.wanted) 2>/dev/null; do
  find /tmp/intellect-quiet.wanted -mmin +45 -delete 2>/dev/null
  sleep 1
done
trap 'rm -f /tmp/intellect-quiet.wanted' EXIT
trap 'exit 1' INT TERM
{ uptime; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > "$OUT"
failed=0
for size in 512 1024; do
  timed "kernel_analysis N=$size" "$BUILD/examples/kernel_analysis" --cuda --require --size $size \
    --samples 100 --out "kernel-analysis-$(hostname)-$size" >> "$OUT" 2>&1 || failed=1
done
for i in 1 2 3; do
  for reuse in off on; do
    for shape in "--width 128 --context 64 --layers 2" "--width 256 --context 128 --layers 4"; do
      timed "training step reuse $reuse $shape, process $i" "$BUILD/intellect" training_step.cpp \
        --reuse $reuse --steps 50 $shape >> "$OUT" 2>&1 || failed=1
    done
  done
done
uptime >> "$OUT"
exit $failed
