#!/bin/sh
# usage: run.sh MODEL_DIR WORK_DIR, from the repository root with a debug
# build in build/debug. Writes results.txt next to this script.
set -eu
here=$(dirname "$0")
model=$1
work=$2
run() {
  echo "\$ intellect $here/decode.cpp MODEL_DIR WORK_DIR $1"
  { build/debug/intellect "$here/decode.cpp" "$model" "$work" "$1" 2>&1 && echo "exit 0" || echo "exit $?"; } | grep -v '^Warning: '
  echo
}
{
  run --quantize
  for device in --cpu --cuda --webgpu; do run "$device"; done
} > "$here/results.txt"
