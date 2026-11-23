#!/bin/sh
# models.sh CHECKOUT MODELS GROUP: CHECKOUT has cap.patch applied and a release
# build; MODELS holds sd-v1-5, gpt2, smollm2-360m and smollm2-1.7b. Counts the
# cap's splits (cap.patch's "EXP cap split" lines) in real WebGPU programs with
# the cap at 7 reads, and appends one line per program to results-models.txt.
# GROUP examples also runs Stable Diffusion and GPT-2 with the cap at 15, and
# compares their stage counts, images and emitted WGSL; GROUP suite runs every
# benchmarks/suite program with --device webgpu; GROUP control plans sweep.cpp,
# whose binding cases must split. Takes no lock; run the examples and suite
# groups holding the quiet lock exclusively and the GPU lock.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
CHECKOUT=$(realpath "$1") MODELS=$(realpath "$2") GROUP=$3
OUT=$HERE/results-models.txt
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$CHECKOUT"
run() { # run NAME CAP COMMAND...: the command's output in $WORK/NAME-CAP.log, then one result line
  name=$1 cap=$2; shift 2
  log=$WORK/$name-$cap.log
  status=0
  INTELLECT_EXP_WGSL_READS=$cap "$@" > "$log" 2>&1 || status=$?
  echo "$name cap=$cap: exit $status, $(grep -c 'EXP cap split' "$log") splits" >> "$OUT"
  [ $status = 0 ] || { tail -5 "$log" >&2; exit 1; }
}
intellect=build/release/intellect
case $GROUP in
examples)
  for cap in 7 15; do
    run sd $cap $intellect examples/webgpu/stable_diffusion.cpp "$MODELS/sd-v1-5" a photo of an astronaut riding a horse \
      --webgpu --steps 6 --seed 1 -o "$WORK/sd-$cap.png"
    grep -E '^generated|^step' "$WORK/sd-$cap.log" | sed "s/^/  /" >> "$OUT"
    run gpt2 $cap $intellect examples/webgpu/gpt2.cpp "$MODELS/gpt2" --webgpu --context 64 Hello
    run gpt2-emit $cap $intellect emit examples/webgpu/gpt2.cpp "$MODELS/gpt2" --webgpu --context 64 Hello
    grep -v 'EXP cap split' "$WORK/gpt2-emit-$cap.log" | grep -v '^Warning' > "$WORK/gpt2-$cap.wgsl"
  done
  cmp -s "$WORK/sd-7.png" "$WORK/sd-15.png" && echo "sd: same PNG with both caps" >> "$OUT" || echo "sd: the PNGs differ" >> "$OUT"
  cmp -s "$WORK/gpt2-7.wgsl" "$WORK/gpt2-15.wgsl" && echo "gpt2: same emitted WGSL with both caps ($(grep -c 'fn kernel' "$WORK/gpt2-7.wgsl") entry points)" >> "$OUT" ||
    echo "gpt2: the emitted WGSL differs" >> "$OUT"
  for model in smollm2-360m smollm2-1.7b; do
    printf 'Hi\n' > "$WORK/prompt"
    run "$model" 7 sh -c 'exec "$0" examples/webgpu/smollm_chat.cpp "$1" --webgpu --context 64 < "$2"' \
      $intellect "$MODELS/$model" "$WORK/prompt"
  done
  ;;
suite)
  for program in kernels training compile llm diffusion; do
    run "suite-$program" 7 $intellect benchmarks/suite/$program.cpp --device webgpu
    grep '^result' "$WORK/suite-$program-7.log" | sed "s/^/  /" >> "$OUT" 2>/dev/null || true
  done
  ;;
control)
  run control 7 $intellect "$HERE/sweep.cpp"
  echo "control: $(grep -c '|' "$WORK/control-7.log") plans" >> "$OUT"
  if ! grep -q 'EXP cap split' "$WORK/control-7.log"; then
    echo "the control printed no split: is cap.patch applied?" >&2
    exit 1
  fi
  ;;
*) echo "GROUP is examples, suite or control" >&2; exit 2 ;;
esac
