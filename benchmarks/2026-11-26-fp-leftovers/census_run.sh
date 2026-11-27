#!/bin/bash
# Runs each real program with INTELLECT_CENSUS=1 (a temporary patch to
# src/compiler/graph.cpp, see README) and keeps its CENSUS lines.
# Usage: census_run.sh OUT_DIR   (from the repository root, Release build)
set -u
out=$1; mkdir -p "$out"
I=build/release/intellect
export INTELLECT_CENSUS=1 INTELLECT_DAWN=${INTELLECT_DAWN:-/home/anja/intellect/build/dawn/libwebgpu_dawn.so}
failed=0
# viz.cpp serves until stopped, so its timeout (124) is its expected exit.
run() {
  name=$1; shift; echo "== $name"
  timeout "${LIMIT:-1500}" "$@" > "$out/$name.log" 2>&1 < "${STDIN:-/dev/null}"
  status=$?
  [ $status -eq 0 ] || { [ $status -eq 124 ] && [ "$name" = basics_viz ]; } || failed=1
  echo "exit $status $(grep -c ^CENSUS "$out/$name.log") graphs"
}
run transformer $I examples/training/transformer.cpp --cuda --steps 3
run spiral $I examples/training/spiral.cpp
run linear_regression $I examples/training/linear_regression.cpp
run emeans $I examples/training/emeans.cpp
run mnist $I examples/training/mnist.cpp
for f in examples/basics/*.cpp; do LIMIT=$([ "$f" = examples/basics/viz.cpp ] && echo 120 || echo 1500) run basics_$(basename $f .cpp) $I $f; done
for p in kernels training llm compile; do run suite_$p $I benchmarks/suite/$p.cpp --device cuda; done
run suite_diffusion $I benchmarks/suite/diffusion.cpp --device webgpu
run gpt2 $I examples/webgpu/gpt2.cpp ~/models/gpt2 --cuda The quick brown fox
printf 'Hello\n' > "$out/hello.txt"
STDIN="$out/hello.txt" run gpt2_chat $I examples/webgpu/gpt2_chat.cpp ~/models/gpt2 --cuda --max-tokens 8
STDIN="$out/hello.txt" run smollm2_360m $I examples/webgpu/smollm_chat.cpp ~/models/smollm2-360m --cuda --max-tokens 8
STDIN="$out/hello.txt" run smollm2_1.7b $I examples/webgpu/smollm_chat.cpp ~/models/smollm2-1.7b --cuda --max-tokens 8
exit $failed
