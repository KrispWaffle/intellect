#!/bin/bash
# decode.sh SCALAR OUT_DIR PASS: the suite's llm program on WebGPU with
# stage-times.patch, once with the branch's plans and once with every
# attention stored, writing each stage's GPU time to
# OUT_DIR/{fused,stored}-PASS.csv and the results to .txt. Takes no lock;
# run it under locked.sh.
set -e
I=$1 OUT=$2 PASS=$3 HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/../.."
for v in fused stored; do
  rm -f "$OUT/$v-$PASS.csv"
  knob=X=1; [ $v = stored ] && knob=INTELLECT_WEBGPU_STORED_ATTENTION=1
  env $knob INTELLECT_WEBGPU_STAGE_TIMES="$OUT/$v-$PASS.csv" "$I" benchmarks/suite/llm.cpp --device webgpu 2>/dev/null |
    grep '^result' > "$OUT/$v-$PASS.txt"
done
