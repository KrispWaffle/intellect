#!/bin/bash
# Times 64-launch chains of every variant on Nerve and as a libcuda graph, at
# this tree and at a base commit's Nerve launches: two passes, each under the
# exclusive quiet lock and the GPU lock.
#   run.sh <release build dir> <base commit> <output file>
# "base" links the base commit's src/backends/nerve/jit.cpp ahead of the
# build's libintellect_core.a, as passes.sh does.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
build=$(realpath "$1") base=$2 out=$(realpath -m "$3")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
flags="-O2 -std=c++20 -DINTELLECT_ENABLE_CUDA=1 -DINTELLECT_ENABLE_NERVE=1 -I/usr/local/cuda/include -I$root/src"
libs="$build/libintellect_core.a -L/usr/local/cuda/lib64 -ldl -lnvrtc -lcuda -lpthread"
git -C "$root" show "$base:src/backends/nerve/jit.cpp" > "$work/jit-base.cpp" || exit 1
command=$(python3 -c '
import json, sys
for e in json.load(open(sys.argv[1] + "/compile_commands.json")):
    if e["file"].endswith("src/backends/nerve/jit.cpp"): print(e["command"].split(" -o ")[0])
' "$build")
(cd "$build" && $command -o "$work/jit-base.o" -c "$work/jit-base.cpp") || exit 1
c++ $flags "$here/variants.cpp" $libs -o "$work/variants-head" || exit 1
c++ $flags "$here/variants.cpp" "$work/jit-base.o" $libs -o "$work/variants-base" || exit 1

wanted=/tmp/intellect-quiet.wanted
until (set -C; : > "$wanted") 2>/dev/null; do
  find "$wanted" -mmin +45 -delete 2>/dev/null
  sleep 1
done
trap 'rm -f "$wanted"; rm -rf "$work"' EXIT
trap 'exit 1' INT TERM

: > "$out"
for pass in 1 2; do
  for build in base head; do
    flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock bash -c '
      work=$1 pass=$2 build=$3
      echo "start pass $pass $build $(date -Is) load $(cut -d" " -f1-3 /proc/loadavg)"
      nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
      nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
      timeout 900 "$work/variants-$build" 64 || echo "FAILED: exit $?"
      echo "end pass $pass $build $(date -Is) load $(cut -d" " -f1-3 /proc/loadavg)"
    ' run "$work" $pass $build >> "$out" 2>&1
  done
done
cat "$out"
if grep -q FAILED "$out"; then exit 1; fi
want=$((4 * $(grep -c '^    {"' "$here/variants.cpp")))
got=$(grep -c ' per launch$' "$out")
[ "$got" = "$want" ] || { echo "FAILED: $got of $want results"; exit 1; }
