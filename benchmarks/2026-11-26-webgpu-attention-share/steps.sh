#!/bin/bash
# steps.sh MAIN_TREE TOP_TREE OUT_DIR PASS: whole steps on WebGPU, main
# against the masked-attention branch, taking turns: the suite's diffusion,
# llm and kernels programs, then SmolLM2-360M's chat recomputing every
# position (--no-cache, 48 tokens at temperature 0). Each tree has a release
# build of `intellect` in build/release. Writes OUT_DIR/{main,top}-PASS.txt.
# Takes no lock; run it under locked.sh.
set -e
OUT=$3 PASS=$4
for side in main top; do
  tree=$1; [ $side = top ] && tree=$2
  (cd "$tree"
   for p in diffusion llm kernels; do build/release/intellect benchmarks/suite/$p.cpp --device webgpu 2>/dev/null | grep '^result'; done
   printf 'Tell me a short story about a dragon who learns to cook.\n\n' |
     build/release/intellect examples/webgpu/smollm_chat.cpp ~/models/smollm2-360m --webgpu --temperature 0 \
       --max-tokens 48 --no-cache 2>/dev/null | grep -o '([0-9]* tokens, [0-9.]* tokens/s)'
  ) > "$OUT/$side-$PASS.txt"
done
