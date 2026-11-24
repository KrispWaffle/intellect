#!/bin/bash
# Builds variants.cpp against a Release libintellect_core.a and runs two
# passes of 64-launch chains of every variant, each pass under the exclusive
# quiet lock and the GPU lock.
#   run.sh <release build dir> <output file> [variant...]
set -u
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
build=$(realpath "$1") out=$(realpath -m "$2")
shift 2
program=$(mktemp -d)/variants
c++ -O2 -std=c++20 -DINTELLECT_ENABLE_CUDA=1 -DINTELLECT_ENABLE_NERVE=1 -I/usr/local/cuda/include -I"$root/src" \
  "$here/variants.cpp" "$build/libintellect_core.a" -L/usr/local/cuda/lib64 -ldl -lnvrtc -lcuda -lpthread -o "$program" || exit 1

wanted=/tmp/intellect-quiet.wanted
until (set -C; : > "$wanted") 2>/dev/null; do
  find "$wanted" -mmin +45 -delete 2>/dev/null
  sleep 1
done
trap 'rm -f "$wanted"' EXIT
trap 'exit 1' INT TERM

: > "$out"
for pass in 1 2; do
  flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock bash -c '
    program=$1 pass=$2
    shift 2
    echo "start pass $pass $(date -Is) load $(cut -d" " -f1-3 /proc/loadavg)"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
    nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
    timeout 600 "$program" 64 "$@" || echo "FAILED: exit $?"
    echo "end pass $pass $(date -Is) load $(cut -d" " -f1-3 /proc/loadavg)"
  ' run "$program" $pass "$@" >> "$out" 2>&1
done
cat "$out"
if grep -q FAILED "$out"; then exit 1; fi
want=$(( 2 * ($# ? $# : $(grep -c '^    {"' "$here/variants.cpp")) ))
got=$(grep -c ' per launch$' "$out")
[ "$got" = "$want" ] || { echo "FAILED: $got of $want results"; exit 1; }
