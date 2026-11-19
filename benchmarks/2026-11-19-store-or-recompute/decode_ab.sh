#!/bin/sh
DEVICE=${1:?usage: decode_ab.sh cpu|cuda MODEL_DIR BEFORE AFTER}
MODEL=$(realpath "${2:?}")
BEFORE=$(realpath "${3:?}")
AFTER=$(realpath "${4:?}")
cd "$(dirname "$0")"
OUT=$(pwd)/decode-$DEVICE.txt
DECODE=../2026-11-17-narrow-weights/decode.cpp
gpu=""; [ "$DEVICE" = cuda ] && gpu="flock /tmp/intellect-gpu.lock"
"$BEFORE" $DECODE --help > /dev/null 2>&1
"$AFTER" $DECODE --help > /dev/null 2>&1
{ uptime; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > "$OUT"
for i in 1 2 3; do
  for side in before after; do
    build=$BEFORE; [ $side = after ] && build=$AFTER
    echo "== $side run $i" >> "$OUT"
    flock -x /tmp/intellect-quiet.lock $gpu timeout 900 "$build" $DECODE "$MODEL" --$DEVICE \
      --context 512 --tokens 32 --rounds 3 >> "$OUT" 2>&1 || echo "$side run $i failed: $?" >> "$OUT"
  done
done
uptime >> "$OUT"
