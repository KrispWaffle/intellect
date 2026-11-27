#!/bin/bash
# llm_profile.sh INTELLECT OUT_DIR: runs GPT-2 and SmolLM2 chat on WebGPU with
# stage-times.patch applied, one prompt each, and writes each run's stage
# table to OUT_DIR. Takes no lock; run it under locked.sh.
set -e
I=$1 OUT=$2
P="Tell me a short story about a dragon who learns to cook."
run() { name=$1; shift; rm -f "$OUT/$name.csv"; printf '%s\n\n' "$P" | INTELLECT_WEBGPU_STAGE_TIMES="$OUT/$name.csv" "$I" "$@" 2>&1 | grep -E "tokens/s|Compil|context" >&2; }
run gpt2-256 examples/webgpu/gpt2_chat.cpp ~/models/gpt2 --webgpu --temperature 0 --max-tokens 48
run smollm2-360m-cached examples/webgpu/smollm_chat.cpp ~/models/smollm2-360m --webgpu --temperature 0 --max-tokens 48
run smollm2-360m-recompute examples/webgpu/smollm_chat.cpp ~/models/smollm2-360m --webgpu --temperature 0 --max-tokens 48 --no-cache
run smollm2-1.7b-cached examples/webgpu/smollm_chat.cpp ~/models/smollm2-1.7b --webgpu --temperature 0 --max-tokens 48
