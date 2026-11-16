#!/bin/sh
# run_passes.sh: one warm-up run, then two passes of tc_sweep.cpp and
# cublas_ceiling.cu. Everything runs under the machine's quiet lock (held
# exclusively) and the GPU lock, and only while no build, test or other GPU
# process runs; otherwise it exits 75 before timing anything, so a caller can
# retry later. The warm-up fills the driver's compute cache, which a first
# CUDA run finds empty. INTELLECT names the release build's intellect when it
# is not on PATH; CUDA names the toolkit, default /usr/local/cuda.
INTELLECT=${INTELLECT:-intellect}
CUDA=${CUDA:-/usr/local/cuda}
cd "$(dirname "$0")"
quiet() {
  busy=$(pgrep -a 'cmake|ninja|ctest|cc1plus|clang' | grep -v run_passes)
  gpu=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
  [ -z "$busy$gpu" ] || { echo "busy: $busy $gpu" >&2; return 1; }
}
quiet || exit 75
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
"$INTELLECT" --cache-dir "$CACHE" tc_sweep.cpp --case none > /dev/null || exit 1
"$CUDA/bin/nvcc" -O2 -arch=native -o "$CACHE/cublas_ceiling" cublas_ceiling.cu -lcublas || exit 1
exec 8> /tmp/intellect-quiet.lock 9> /tmp/intellect-gpu.lock
flock -x 8 && flock 9 || exit 1
quiet || exit 75
log() {
  echo "$1: exit $2 load $(cut -d' ' -f1-3 /proc/loadavg)" \
    "gpu $(nvidia-smi --query-gpu=clocks.sm,temperature.gpu,power.draw --format=csv,noheader)" >> passes.log
}
"$INTELLECT" --cache-dir "$CACHE" tc_sweep.cpp --samples 1 > /dev/null 2>&1
log warm-up $?
failed=0
for pass in 1 2; do
  "$INTELLECT" --cache-dir "$CACHE" tc_sweep.cpp --out "pass$pass.csv" > "pass$pass.log" 2>&1
  status=$?
  log "tc_sweep pass$pass" $status
  [ $status -eq 0 ] || failed=1
  "$CACHE/cublas_ceiling" > "cublas-pass$pass.csv"
  status=$?
  log "cublas_ceiling pass$pass" $status
  [ $status -eq 0 ] || failed=1
done
exit $failed
