#!/bin/sh
# run_passes.sh: two passes of fma_sweep.cpp on the CPU at 16 threads and at
# 1, and two on CUDA. Each run holds the machine's quiet lock exclusively, and
# a CUDA run also the GPU lock, so no build, test or other benchmark overlaps
# it. DEVICES selects cpu, cuda or both. The program compiles once, outside the locks, into a cache of its own.
# INTELLECT names the release build's intellect when it is not on PATH.
INTELLECT=${INTELLECT:-intellect}
cd "$(dirname "$0")"
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
"$INTELLECT" --cache-dir "$CACHE" fma_sweep.cpp --case none > /dev/null || exit 1
failed=0
run() {
  name=$1
  shift
  if [ "$1" = cuda ]; then
    shift
    flock -x /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock \
      "$INTELLECT" --cache-dir "$CACHE" fma_sweep.cpp "$@" --out "$name.csv" > "$name.log" 2>&1
  else
    flock -x /tmp/intellect-quiet.lock \
      "$INTELLECT" --cache-dir "$CACHE" fma_sweep.cpp "$@" --out "$name.csv" > "$name.log" 2>&1
  fi
  status=$?
  [ $status -eq 0 ] || failed=1
  echo "$name: exit $status rows $(wc -l < "$name.csv") load $(cut -d' ' -f1-3 /proc/loadavg)" >> passes.log
}
for pass in 1 2; do
  case " ${DEVICES:-cpu cuda} " in *" cpu "*)
    run "cpu16-pass$pass" --device cpu --threads 16
    run "cpu1-pass$pass" --device cpu --threads 1
  esac
  case " ${DEVICES:-cpu cuda} " in *" cuda "*) run "cuda-pass$pass" cuda --device cuda; esac
done
exit $failed
