#!/bin/sh
# Runs one timing pass under the exclusive quiet lock, after the verify
# skill's .wanted protocol, and appends its rows to OUT.
#   run_passes.sh stages|split|latency|micro|cuda OUT BASE_INTELLECT OWN_INTELLECT NATIVE_CLANG
# BASE_INTELLECT is a Release intellect of the branch this one stacks on,
# OWN_INTELLECT this branch's, NATIVE_CLANG a script that runs clang
# -march=native, or - to time plain clang only. The cuda pass needs the CUDA
# toolkit in CUDA.
set -eu
PASS=$1 OUT=$(realpath -m "$2") BASE=$(realpath "$3") OWN=$(realpath "$4") NATIVE=$5
[ "$NATIVE" = - ] || NATIVE=$(realpath "$NATIVE")
cd "$(dirname "$0")"
while :; do
  find /tmp/intellect-quiet.wanted -mmin +45 -delete 2>/dev/null || true
  if (set -C; : > /tmp/intellect-quiet.wanted) 2>/dev/null; then break; fi
  sleep 20
done
trap 'rm -f /tmp/intellect-quiet.wanted' EXIT
trap 'exit 1' INT TERM
gpu=""; [ "$PASS" = cuda ] && gpu="flock /tmp/intellect-gpu.lock"
flock /tmp/intellect-quiet.lock $gpu timeout 600 sh -c '
  pass=$1 out=$2 base=$3 own=$4 native=$5
  uptime >> "$out"
  case $pass in
  stages)
    for build in base own; do
      eval exe=\$$build
      for cc in /usr/bin/clang $(echo "$native" | grep -v "^-$"); do
        label="$build-$(basename "$cc")"
        "$exe" stages.cpp --label "$label" --compiler "$cc" --threads 1 --rounds 3 | grep -v "^label" >> "$out"
      done
    done ;;
  split)
    for backend in c llvm; do
      for cc in /usr/bin/clang $(echo "$native" | grep -v "^-$"); do
        "$own" split_math.cpp --compiler "$cc" --backend $backend --label "$(basename "$cc")" | grep -v "^label" >> "$out"
      done
    done ;;
  latency)
    for build in base own; do
      eval exe=\$$build
      cache=$(mktemp -d)
      "$exe" ../2026-11-19-jit-in-memory/jit_latency.cpp --label "$build" --compiler /usr/bin/clang --rounds 3 \
        --cache "$cache" | grep -v "^label" >> "$out"
      rm -rf "$cache"
    done ;;
  micro|cuda)
    bin=$(mktemp -d)
    "$own" print_math.cpp > "$bin/intellect_math.h"
    if [ $pass = micro ]; then
      for cc in clang gcc; do
        for target in "" -march=native; do
          $cc -O2 -fno-fast-math -ffp-contract=off -fno-math-errno -fPIC $target -I"$bin" micro.c -o "$bin/micro" -lm
          "$bin/micro" "$cc${target:+-native}" >> "$out"
        done
      done
    else
      cuda=${CUDA:-/usr/local/cuda}
      cc -O2 cuda_math.c -o "$bin/cuda_math" -I"$cuda/include" -L"$cuda/lib64" -lnvrtc -lcuda -Wl,-rpath,"$cuda/lib64"
      nvidia-smi --query-gpu=name,driver_version --format=csv,noheader >> "$out"
      (cd "$bin" && ./cuda_math) >> "$out"
    fi
    rm -rf "$bin" ;;
  esac
  uptime >> "$out"' sh "$PASS" "$OUT" "$BASE" "$OWN" "$NATIVE"
