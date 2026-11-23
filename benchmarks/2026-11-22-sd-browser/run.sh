#!/bin/sh
# run.sh INTELLECT MODEL_DIR CHROMIUM PAGE_DIR: exports the Stable Diffusion
# page into PAGE_DIR, then runs two Chromium processes that each generate two
# 20-step images, into results.txt. Takes no lock; run it holding the quiet
# lock exclusively and the GPU lock.
set -e
INTELLECT=$(realpath "$1") MODEL=$(realpath "$2") CHROMIUM=$3 PAGE=$4
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$HERE/results.txt
cd "$(dirname "$HERE")/.."
"$INTELLECT" export examples/webgpu/stable_diffusion.cpp "$MODEL" -o "$PAGE"
{ uptime; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; "$CHROMIUM" --version; } > "$OUT"
for i in 1 2; do
  echo "== process $i" >> "$OUT"
  python3 "$HERE/sd.py" "$PAGE" "$CHROMIUM" --steps 20 --rounds 2 >> "$OUT"
done
uptime >> "$OUT"
