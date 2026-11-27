#!/bin/bash
# profiles.sh MAIN_PATCHED TOP_PATCHED MODELS OUT_DIR: per-stage GPU times
# (stage-times.patch) of GPT-2's chat (context 256, one prompt, 48 tokens at
# temperature 0) and of 5 Stable Diffusion steps with CLIP's text encoder, on
# main and on the branch, into OUT_DIR/{gpt2,sd}-{main,top}.csv. Takes no
# lock; run it under locked.sh.
set -e
MAIN=$1 TOP=$2 MODELS=$3 OUT=$4 HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/../.."
for side in main top; do
  bin=$MAIN; [ $side = top ] && bin=$TOP
  rm -f "$OUT/gpt2-$side.csv" "$OUT/sd-$side.csv"
  printf 'Tell me a short story about a dragon who learns to cook.\n\n' |
    INTELLECT_WEBGPU_STAGE_TIMES="$OUT/gpt2-$side.csv" "$bin" examples/webgpu/gpt2_chat.cpp "$MODELS/gpt2" --webgpu \
      --temperature 0 --max-tokens 48 2>/dev/null | grep -o '([0-9]* tokens, [0-9.]* tokens/s)'
  INTELLECT_WEBGPU_STAGE_TIMES="$OUT/sd-$side.csv" "$bin" examples/webgpu/stable_diffusion.cpp "$MODELS/sd-v1-5" \
    "a photo of an astronaut riding a horse" --webgpu --steps 5 -o "$OUT/sd-$side.png" 2>/dev/null | grep -E "^step 5"
done
