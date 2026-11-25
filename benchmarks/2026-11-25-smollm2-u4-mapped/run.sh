#!/bin/sh
# usage: run.sh MODEL_DIR WORK_DIR, from the repository root with a debug
# build in build/debug. Writes results.txt next to this script and exits
# nonzero if any step failed.
set -eu
here=$(dirname "$0")
model=$1
work=$2
failed=0
run() {
  echo "\$ intellect $here/decode.cpp MODEL_DIR WORK_DIR $1"
  status=0
  out=$(build/debug/intellect "$here/decode.cpp" "$model" "$work" "$1" 2>&1) || status=$?
  printf '%s\n' "$out" | sed '/^Warning: /d'
  echo "exit $status"
  echo
  [ "$status" -eq 0 ] || failed=1
}
{
  run --quantize
  for device in --cpu --cuda --webgpu; do run "$device"; done
} > "$here/results.txt"
exit "$failed"
