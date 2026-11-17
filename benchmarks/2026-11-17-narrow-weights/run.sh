#!/bin/sh
# Decodes with bf16 and --f32 weights alternately, 3 processes per side and
# device, into results-DEVICE.txt. DEVICE is cpu or cuda; INTELLECT names the
# release build's intellect. Each process holds the machine's quiet lock
# exclusively, and the GPU lock on CUDA.
DEVICE=${1:?usage: run.sh cpu|cuda MODEL_DIR}
MODEL=${2:?usage: run.sh cpu|cuda MODEL_DIR}
INTELLECT=${INTELLECT:-intellect}
case $INTELLECT in */*) INTELLECT=$(realpath "$INTELLECT") ;; esac
MODEL=$(realpath "$MODEL")
cd "$(dirname "$0")"
OUT=results-$DEVICE.txt
gpu=""; [ "$DEVICE" = cuda ] && gpu="flock /tmp/intellect-gpu.lock"
"$INTELLECT" decode.cpp --help > /dev/null 2>&1
{ uptime; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > "$OUT"
for i in 1 2 3; do
  for side in bf16 f32; do
    flag=""; [ $side = f32 ] && flag=--f32
    echo "== $side run $i" >> "$OUT"
    timeout 900 flock -x /tmp/intellect-quiet.lock $gpu "$INTELLECT" decode.cpp "$MODEL" --$DEVICE $flag \
      --context 512 --tokens 32 --rounds 3 >> "$OUT" 2>&1 || echo "$side run $i failed: $?" >> "$OUT"
  done
done
uptime >> "$OUT"
