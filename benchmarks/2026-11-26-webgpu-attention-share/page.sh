#!/bin/bash
# page.sh INTELLECT MODEL_DIR CHROMIUM PAGE_DIR OUT: exports the Stable
# Diffusion page into PAGE_DIR, then runs one Chromium process of two 20-step
# images (benchmarks/2026-11-22-sd-browser/sd.py) and the native example's
# 20-step image, sampling the GPU's used memory every 0.2 s during each.
# Writes OUT (the reports, the GPU memory before and the peak during each
# run). Takes no lock; run it under locked.sh, with nothing else on the GPU.
set -e
INTELLECT=$(realpath "$1") MODEL=$(realpath "$2") CHROMIUM=$3 PAGE=$4 OUT=$5
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/../.."
"$INTELLECT" export examples/webgpu/stable_diffusion.cpp "$MODEL" -o "$PAGE" > /dev/null
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; }
sampled() {
  local before peak=0 pid
  before=$(used)
  "$@" &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    m=$(used); [ "$m" -gt "$peak" ] && peak=$m
    sleep 0.2
  done
  wait $pid
  echo "gpu memory: $before MiB before, $peak MiB peak"
}
{ uptime; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; "$CHROMIUM" --version
  echo "== page"
  sampled python3 benchmarks/2026-11-22-sd-browser/sd.py "$PAGE" "$CHROMIUM" --steps 20 --rounds 2
  echo "== native"
  sampled "$INTELLECT" examples/webgpu/stable_diffusion.cpp "$MODEL" "a photo of an astronaut riding a horse" \
    --webgpu --steps 20 -o "$PAGE/native.png"
  uptime; } > "$OUT" 2>&1
