#!/bin/sh
# Usage: BUILD=build/release benchmarks/2026-11-22-cuda-program-compile/run.sh
# Owns /tmp/intellect-quiet.wanted while it runs, and takes
# /tmp/intellect-quiet.lock exclusively and /tmp/intellect-gpu.lock for each
# timed process; do not wrap it in either lock.
BUILD=$(realpath "${BUILD:?BUILD names a release build directory}")
cd "$(dirname "$0")"
WORK=$(mktemp -d)
OUT=results-$(hostname).txt
cleanup() { rm -rf "$WORK"; rm -f /tmp/intellect-quiet.wanted; }
trap 'rm -rf "$WORK"' EXIT
for c in "train 2" "forward 2" "train 4"; do
  set -- $c
  CUDA_CACHE_PATH="$WORK/driver-cache-dump" flock -s /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock \
    "$BUILD/intellect" program_compile.cpp --dump "$WORK/$1-$2" --case $1 --layers $2 || exit 1
done
until (set -C; : > /tmp/intellect-quiet.wanted) 2>/dev/null; do
  find /tmp/intellect-quiet.wanted -mmin +45 -delete 2>/dev/null
  sleep 1
done
trap cleanup EXIT
trap 'exit 1' INT TERM
{ uptime; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > "$OUT"
failed=0
for i in 1 2 3; do
  for c in train-2 forward-2 train-4; do
    for mode in stages merged; do
      for driver in cold warm; do
        CUDA_CACHE_PATH="$WORK/driver-cache" flock -x /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock sh -c '
          echo "== $0 $1 driver cache $2 process $3, load $(cut -d" " -f1-3 /proc/loadavg)"; shift 3
          exec timeout 600 "$@"' $c $mode $driver $i \
          "$BUILD/intellect" program_compile.cpp --time "$WORK/$c" --mode $mode --ptx-cache "$WORK/ptx-cache" \
          >> "$OUT" 2>&1 || { echo "$c $mode $driver process $i failed" >> "$OUT"; failed=1; }
      done
      rm -rf "$WORK/driver-cache" "$WORK/ptx-cache"
    done
  done
done
uptime >> "$OUT"
exit $failed
