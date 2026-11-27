#!/bin/bash
# kernels.sh SCALAR VEC4 OUT_DIR PASS [NAME...]: for each attention of
# attention.cpp in turn (or each NAME), three processes one after another:
# SCALAR with the attention stored, SCALAR with it fused up to heads of 512
# and without the split-keys limits (q, k and v loaded as scalars), and VEC4
# fused the same way (loaded as vec4s), so the three share a window of the
# GPU. SCALAR and VEC4 are intellect builds of the branch with
# stage-times.patch applied, VEC4 with vec4.patch too. Appends to
# OUT_DIR/{stored,fused,vec4}-PASS.csv (stage times: the last column is the
# median over every call, a second of warm-up included) and writes the GPU's
# clocks, temperature and power before each process to OUT_DIR/gpu-PASS.txt.
# Takes no lock; run it under locked.sh.
set -e
SCALAR=$1 VEC4=$2 OUT=$3 PASS=$4 HERE=$(cd "$(dirname "$0")" && pwd)
shift 4
NAMES=${*:-$(grep -o '{"[a-z0-9-]*", [0-9]' "$HERE/attention.cpp" | cut -d'"' -f2)}
rm -f "$OUT"/{stored,fused,vec4}-$PASS.{csv,txt} "$OUT/gpu-$PASS.txt"
run() {
  local variant=$1 bin=$2 name=$3; shift 3
  echo "$variant $name $(nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu \
    --format=csv,noheader)" >> "$OUT/gpu-$PASS.txt"
  env "$@" INTELLECT_WEBGPU_STAGE_TIMES="$OUT/$variant-$PASS.csv" "$bin" "$HERE/attention.cpp" "$name" \
    >> "$OUT/$variant-$PASS.txt" 2>/dev/null
}
for name in $NAMES; do
  run stored "$SCALAR" $name INTELLECT_WEBGPU_STORED_ATTENTION=1
  run fused "$SCALAR" $name INTELLECT_WEBGPU_ATTENTION_MAX_HEAD=512
  run vec4 "$VEC4" $name INTELLECT_WEBGPU_ATTENTION_MAX_HEAD=512
done
