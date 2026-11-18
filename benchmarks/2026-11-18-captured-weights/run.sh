#!/bin/sh
DEVICE=${1:?usage: run.sh cpu|cuda MODEL_DIR}
MODEL=${2:?usage: run.sh cpu|cuda MODEL_DIR}
BEFORE=$(realpath "${BEFORE:?BEFORE names the intellect before the change}")
AFTER=$(realpath "${AFTER:?AFTER names the intellect after the change}")
MODEL=$(realpath "$MODEL")
cd "$(dirname "$0")"
DECODE=../2026-11-17-narrow-weights/decode.cpp
OUT=results-$DEVICE.txt
gpu=""; [ "$DEVICE" = cuda ] && gpu="flock /tmp/intellect-gpu.lock"
"$BEFORE" $DECODE --help > /dev/null 2>&1
"$AFTER" $DECODE --help > /dev/null 2>&1
{ uptime; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > "$OUT"
for i in 1 2 3; do
  for weights in bf16 f32; do
    flag=""; [ $weights = f32 ] && flag=--f32
    for side in before after; do
      build=$BEFORE; [ $side = after ] && build=$AFTER
      flock -x /tmp/intellect-quiet.lock $gpu sh -c '
        while pgrep -f "[c]c1plus|[c]test|[n]vcc|[c]make --build|[n]inja" > /dev/null; do sleep 10; done
        echo "== $0 $1 run $2, load $(cut -d" " -f1-3 /proc/loadavg)"
        shift 2
        exec timeout 900 /usr/bin/time -f "peak host memory %M KiB" "$@"' \
        $side $weights $i "$build" $DECODE "$MODEL" --$DEVICE $flag --context 512 --tokens 32 --rounds 3 \
        >> "$OUT" 2>&1 || echo "$side $weights run $i failed: $?" >> "$OUT"
    done
  done
done
uptime >> "$OUT"
