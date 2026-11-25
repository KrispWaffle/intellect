#!/bin/bash
# Runs the barrier study's stale-read stress against this tree's Nerve:
# 10,000 calls with Nerve's settings, which must find no stale read, then a
# control without the data cache invalidate at each launch, which must find
# some. Holds the shared quiet lock and the GPU lock.
#   stress.sh <release build dir> <output file>
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
barrier=$here/../2026-11-22-nerve-chain-barrier
build=$(realpath "$1") out=$(realpath -m "$2")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python3 "$barrier/knobs.py" "$root/src/backends/nerve/jit.cpp" "$work/jit_knobs.cpp"
command=$(python3 -c '
import json, sys
for e in json.load(open(sys.argv[1] + "/compile_commands.json")):
    if e["file"].endswith("src/backends/nerve/jit.cpp"): print(e["command"].split(" -o ")[0])
' "$build")
(cd "$build" && $command -o "$work/jit_knobs.o" -c "$work/jit_knobs.cpp")
c++ -O2 -std=c++20 -DINTELLECT_ENABLE_CUDA=1 -DINTELLECT_ENABLE_NERVE=1 -I/usr/local/cuda/include -I"$root/src" \
  "$barrier/stress.cpp" "$work/jit_knobs.o" "$build/libintellect_core.a" -L/usr/local/cuda/lib64 -ldl -lnvrtc -lcuda -lpthread \
  -o "$work/stress"

flock -s /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock bash -c '
  set -eu
  stress=$1
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
  check() {
    want=$1 what=$2
    shift 2
    echo "$what:"
    line=$(env "$@")
    echo "$line"
    found=$(echo "$line" | sed -n "s/.*: \([0-9]*\) stale reads.*/\1/p")
    [ -n "$found" ] || { echo "FAILED: no count"; exit 1; }
    if [ "$want" = none ] && [ "$found" != 0 ]; then echo "FAILED: stale reads"; exit 1; fi
    if [ "$want" = some ] && [ "$found" = 0 ]; then echo "FAILED: the control found none"; exit 1; fi
  }
  check none "Nerve as it is" timeout 3600 "$stress" 10000
  check some "no data cache invalidate at each launch (control)" NERVE_DATA_INVALIDATE=0 timeout 600 "$stress" 500
' run "$work/stress" | tee "$out"
