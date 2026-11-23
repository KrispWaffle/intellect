#!/bin/sh
# Usage: BUILD=build/release LABEL=before benchmarks/2026-11-22-cuda-program-compile/library.sh
# Owns /tmp/intellect-quiet.wanted while it runs; do not wrap it in a lock.
BUILD=$(realpath "${BUILD:?BUILD names a release build directory}")
cd "$(dirname "$0")"
WORK=$(mktemp -d)
OUT=library-${LABEL:?LABEL names the build}-$(hostname).txt
trap 'rm -rf "$WORK"' EXIT
flock -s /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock \
  "$BUILD/intellect" program_compile.cpp --dump "$WORK/warmup" --case forward --layers 1 > /dev/null || exit 1
until (set -C; : > /tmp/intellect-quiet.wanted) 2>/dev/null; do
  find /tmp/intellect-quiet.wanted -mmin +45 -delete 2>/dev/null
  sleep 1
done
trap 'rm -rf "$WORK"; rm -f /tmp/intellect-quiet.wanted' EXIT
trap 'exit 1' INT TERM
{ uptime; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > "$OUT"
failed=0
for i in 1 2 3; do
  for c in "train 2" "forward 2" "train 4"; do
    set -- $c
    for driver in cold warm; do
      CUDA_CACHE_PATH="$WORK/driver-cache" flock -x /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock \
        timeout 600 "$BUILD/intellect" program_compile.cpp --dump "$WORK/$1-$2" --case $1 --layers $2 > "$WORK/out" 2>&1 \
        || { cat "$WORK/out" >> "$OUT"; failed=1; }
      echo "$1 layers $2 driver cache $driver process $i: $(grep 'library compile' "$WORK/out")" >> "$OUT"
    done
    rm -rf "$WORK/driver-cache"
  done
done
uptime >> "$OUT"
exit $failed
