#!/bin/bash
# Runs every probe of this study: variants.cpp linked with knobs.py's copies of
# the base commit's jit.cpp and of device.cpp, each setting under its own hold
# of the exclusive quiet lock and the GPU lock, then the head build's probe.
#   probes.sh <release build dir> <base commit> <output file>
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
build=$(realpath "$1") base=$2 out=$(realpath -m "$3")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
flags="-O2 -std=c++20 -DINTELLECT_ENABLE_CUDA=1 -DINTELLECT_ENABLE_NERVE=1 -I/usr/local/cuda/include -I$root/src"
libs="$build/libintellect_core.a -L/usr/local/cuda/lib64 -ldl -lnvrtc -lcuda -lpthread"
git -C "$root" show "$base:src/backends/nerve/jit.cpp" > "$work/jit.cpp" || exit 1
git -C "$root" show "$base:src/backends/nerve/device.cpp" > "$work/device.cpp" || exit 1
for f in jit device; do
  python3 "$here/knobs.py" "$work/$f.cpp" "$work/${f}_knobs.cpp" || exit 1
  command=$(python3 -c '
import json, sys
for e in json.load(open(sys.argv[1] + "/compile_commands.json")):
    if e["file"].endswith("src/backends/nerve/" + sys.argv[2] + ".cpp"): print(e["command"].split(" -o ")[0])
' "$build" $f)
  (cd "$build" && $command -o "$work/${f}_knobs.o" -c "$work/${f}_knobs.cpp") || exit 1
done
c++ $flags "$here/variants.cpp" "$work/jit_knobs.o" "$work/device_knobs.o" $libs -o "$work/variants-base" || exit 1
c++ $flags "$here/variants.cpp" $libs -o "$work/variants-head" || exit 1

wanted=/tmp/intellect-quiet.wanted
until (set -C; : > "$wanted") 2>/dev/null; do
  find "$wanted" -mmin +45 -delete 2>/dev/null
  sleep 1
done
trap 'rm -f "$wanted"; rm -rf "$work"' EXIT
trap 'exit 1' INT TERM

probe() {
  local build=$1 setting=$2
  shift 2
  flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock bash -c '
    work=$1 build=$2 setting=$3
    shift 3
    echo "== $build ${setting:-as it is}: $* (load $(cut -d" " -f1-3 /proc/loadavg))"
    nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
    env $setting timeout 600 "$work/variants-$build" "$@" || echo "FAILED: exit $?"
  ' probe "$work" "$build" "$setting" "$@" >> "$out" 2>&1
}

: > "$out"
probe base "" probe 64 add spin_16 spin_24 spin_256 straight_1024 jumps_32 marks sum mean mean_64 mean_256
for stages in 8 16 32 48 128; do probe base "" probe $stages marks; done
probe base "VARIANTS_SAME=1" probe 64 marks mean
probe base "VARIANTS_PAD=1" probe 64 add
probe base "VARIANTS_REVERSE=1" probe 64 marks
probe base "VARIANTS_ALONE=nerve" probe 64 marks
probe base "VARIANTS_ALONE=libcuda" probe 64 marks
probe base "VARIANTS_READ_GPU_MEMORY=1" probe 64 marks
probe base "VARIANTS_BLOCKING_SYNC=1" probe 64 marks
probe base "" latency 4096
for setting in NERVE_PCAS=1 NERVE_TEXTURE=1 NERVE_PREFETCH_TYPE=1 NERVE_PREFETCH_EXTRA=8 NERVE_PREFETCH_NONE=1 \
  NERVE_PREFETCH_NEXT=1 "NERVE_PREFETCH_NEXT=1 NERVE_PREFETCH_EXTRA=8" NERVE_CB0_SIZE=6400 NERVE_EXTRA_CBUFS=1 \
  NERVE_INTERIOR_RELEASE=0 NERVE_LINK_MEMBAR=0 NERVE_STRIDE=2048 "NERVE_QMD_BYTES=1024 NERVE_STRIDE=2048" \
  NERVE_BLOCKS_GAP=65536 NERVE_CODE_SEPARATE=1 NERVE_HUGE_FROM=0 NERVE_DEBUGGER=0 NERVE_SUBCONTEXT_SYNC=1 \
  NERVE_PREEMPTION=2 NERVE_TIMESLICE=2048 NERVE_EXCEPTION_MASK=0x3a "NERVE_REG_419E84=1 NERVE_REG_17E2AC=1" \
  NERVE_SW_METHOD07=1 NERVE_TRAP_HANDLER=1 \
  "NERVE_PCAS=1 NERVE_TEXTURE=1 NERVE_PREFETCH_NEXT=1 NERVE_PREFETCH_EXTRA=8 NERVE_CB0_SIZE=6400 NERVE_EXTRA_CBUFS=1 NERVE_INTERIOR_RELEASE=0 NERVE_PREEMPTION=2 NERVE_TIMESLICE=2048 NERVE_EXCEPTION_MASK=0x3a NERVE_REG_419E84=1 NERVE_REG_17E2AC=1 NERVE_SW_METHOD07=1" \
  NERVE_PREFETCH_CB_NEXT=1; do
  probe base "$setting" probe 64 add marks mean
done
probe head "" probe 64 add spin_24 marks mean
cat "$out"
! grep -q FAILED "$out"
