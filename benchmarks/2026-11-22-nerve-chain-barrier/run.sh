#!/bin/bash
# Records what libcuda and Nerve submit for dependent launches, and runs the
# stale-read stress with Nerve's settings and with each one turned off.
#   run.sh <release build dir> <methods.py> <qmd header> <output dir>
# <methods.py> and <qmd header> are as decode.py takes them: tinygrad's
# runtime/autogen/nv_570.py (or nv_580.py), and clc6c0qmd.h for Ampere or
# clcec0qmd.h for Blackwell. Takes the shared quiet lock and the GPU lock.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
build=$(realpath "$1") methods=$2 header=$3 out=$(realpath -m "$4")
mkdir -p "$out"
flags="-O2 -std=c++20 -DINTELLECT_ENABLE_CUDA=1 -DINTELLECT_ENABLE_NERVE=1 -I/usr/local/cuda/include -I$root/src"
libs="$build/libintellect_core.a -L/usr/local/cuda/lib64 -ldl -lnvrtc -lcuda -lpthread"

g++ -O1 -std=c++20 -shared -fPIC -I"$root/src" "$here/trace.cpp" -o "$out/trace.so" -ldl
gcc -O1 "$here/launches.c" -I/usr/local/cuda/include -lcuda -ldl -o "$out/launches"
c++ $flags "$here/nerve_launches.cpp" $libs -o "$out/nerve_launches"
c++ $flags "$here/same_kernel.cpp" $libs -o "$out/same_kernel"
c++ $flags "$here/../2026-11-22-nerve-launches-and-step/bench.cpp" $libs -o "$out/bench"
"$out/bench" dump mean 4 "$out/mean4"
# The stress links a copy of jit.cpp whose descriptor settings it reads from
# the environment, ahead of the archive, so the archive's own is not used.
python3 "$here/knobs.py" "$root/src/backends/nerve/jit.cpp" "$out/jit_knobs.cpp"
command=$(python3 -c '
import json, sys
for e in json.load(open(sys.argv[1] + "/compile_commands.json")):
    if e["file"].endswith("src/backends/nerve/jit.cpp"): print(e["command"].split(" -o ")[0])
' "$build")
$command -o "$out/jit_knobs.o" -c "$out/jit_knobs.cpp"
c++ $flags "$here/stress.cpp" "$out/jit_knobs.o" $libs -o "$out/stress"

flock -s /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock bash -c '
  set -eu
  out=$1
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
  rm -f "$out"/trace-*.txt
  TRACE_OUT=$out/trace-libcuda.txt LD_PRELOAD=$out/trace.so timeout 60 "$out/launches"
  TRACE_OUT=$out/trace-nerve.txt LD_PRELOAD=$out/trace.so timeout 60 "$out/nerve_launches"
  TRACE_OUT=$out/trace-same-kernel.txt LD_PRELOAD=$out/trace.so timeout 60 "$out/same_kernel" "$out/mean4"
  stress() {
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
  stress none "Nerve as it is" timeout 600 "$out/stress" 2000
  stress some "no data cache invalidate at each launch (control)" NERVE_DATA_INVALIDATE=0 timeout 600 "$out/stress" 500
  stress any "no barrier between launches" NERVE_LINK_MEMBAR=0 timeout 1200 "$out/stress" 10000
  stress none "Nerve as it is, __ldg loads" timeout 600 "$out/stress" 2000 64 ldg
  stress some "no data cache invalidate at each launch, __ldg loads (control)" NERVE_DATA_INVALIDATE=0 timeout 600 "$out/stress" 500 64 ldg
' run "$out" | tee "$out/stress.txt"
for who in libcuda nerve same-kernel; do
  python3 "$here/decode.py" "$out/trace-$who.txt" "$methods" "$header" --summary > "$out/descriptors-$who.txt"
  python3 "$here/decode.py" "$out/trace-$who.txt" "$methods" "$header" > "$out/methods-$who.txt"
done
echo "wrote $out"
