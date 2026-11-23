#!/bin/sh
# run.sh BEFORE AFTER: two checkouts with release builds. Runs the Stable
# Diffusion suite program on WebGPU under memtrace.py, twice per checkout,
# alternating, then upload_probe.cpp three times per checkout, into
# results.txt and trace-*.tsv. Takes no lock; run it holding the quiet lock
# exclusively and the GPU lock.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
BEFORE=$(realpath "$1") AFTER=$(realpath "$2")
OUT=$HERE/results.txt
{ uptime; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > "$OUT"
for round in 1 2; do
  for side in before after; do
    dir=$BEFORE; [ $side = after ] && dir=$AFTER
    echo "== diffusion $side round $round" >> "$OUT"
    (cd "$dir" && python3 "$HERE/memtrace.py" "$HERE/trace-$side-$round.tsv" -- \
      build/release/intellect benchmarks/suite/diffusion.cpp --device webgpu 2>/dev/null) >> "$OUT"
  done
done
for round in 1 2 3; do
  for side in before after; do
    dir=$BEFORE; [ $side = after ] && dir=$AFTER
    echo "probe $side round $round: $(cd "$dir" && build/release/intellect "$HERE/upload_probe.cpp" 2>/dev/null)" >> "$OUT"
  done
done
uptime >> "$OUT"
