#!/bin/sh
# run_example.sh: the documented command, examples/training/transformer.cpp,
# with the switch off, on for the first time and on again, each in a process
# of its own holding /tmp/intellect-quiet.lock exclusively (and the GPU lock
# on CUDA). The example is compiled once beforehand, so no time includes
# compiling the C++ file. Each case starts from empty JIT and schedule caches
# (XDG_CACHE_HOME). INTELLECT names the release build's intellect.
INTELLECT=${INTELLECT:-intellect}
cd "$(dirname "$0")"
EXAMPLE=$(cd ../../examples/training && pwd)/transformer.cpp
WORK=$(mktemp -d) || exit 1
trap 'rm -rf "$WORK"' EXIT
"$INTELLECT" --cache-dir "$WORK/program" "$EXAMPLE" --help > /dev/null 2>&1
PROGRAM=$(echo "$WORK/program"/*/program)
[ -x "$PROGRAM" ] || { echo "expected one compiled program, found: $PROGRAM"; exit 1; }
echo "device,arguments,run,seconds,exit,mean_loss" > example.csv
for device in cpu cuda; do
  for args in "--steps 20 --layers 1" ""; do
    for run in off on-first on-later; do
      [ $run = on-later ] || rm -rf "$WORK/xdg"
      mkdir -p "$WORK/xdg"
      beam=0; [ $run = off ] || beam=2
      gpu=""; [ $device = cuda ] && gpu="flock /tmp/intellect-gpu.lock"
      start=$(date +%s.%N)
      XDG_CACHE_HOME="$WORK/xdg" BEAM=$beam flock -x /tmp/intellect-quiet.lock $gpu "$PROGRAM" --$device $args > "$WORK/out" 2>&1
      status=$?
      end=$(date +%s.%N)
      loss=$(grep "Mean training loss" "$WORK/out" | sed 's/Mean training loss: //')
      echo "$device,${args:-default},$run,$(echo "$end - $start" | bc),$status,$loss" >> example.csv
    done
  done
done
