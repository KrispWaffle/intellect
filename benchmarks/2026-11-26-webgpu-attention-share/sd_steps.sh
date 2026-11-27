#!/bin/bash
# sd_steps.sh INTELLECT MODEL_DIR OUT_DIR PASS: runs 5 steps of the Stable
# Diffusion example twice, with the plans main makes and with every attention
# stored (the plans before PR #215), writing each run's stage times to
# OUT_DIR/{fused,stored}-PASS.csv. INTELLECT has stage-times.patch applied.
# Takes no lock; run it under locked.sh.
set -e
I=$1 MODEL=$2 OUT=$3 PASS=$4 HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/../.."
for v in fused stored; do
  rm -f "$OUT/$v-$PASS.csv"
  knob=; [ $v = stored ] && knob=INTELLECT_WEBGPU_STORED_ATTENTION=1
  env $knob INTELLECT_WEBGPU_STAGE_TIMES="$OUT/$v-$PASS.csv" "$I" examples/webgpu/stable_diffusion.cpp "$MODEL" \
    "a photo of an astronaut riding a horse" --webgpu --steps 5 -o "$OUT/$v-$PASS.png" 2>&1 | grep -E "^step"
done
