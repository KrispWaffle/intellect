#!/bin/sh
# run_passes.sh PASS...: compiles scatter_kernels.cpp once and runs it once per
# named pass, writing PASS.csv and PASS.log here and a line to passes.log;
# exits nonzero if any pass fails. Each pass holds the machine's quiet and GPU
# locks, so no other build, test or benchmark runs beside it. CUDA names the
# toolkit (default /usr/local/cuda); PASS_TIMEOUT bounds each pass (default 1h).
#   ./run_passes.sh pass1 pass2
CUDA=${CUDA:-/usr/local/cuda}
[ $# -gt 0 ] || { echo "usage: run_passes.sh PASS..." >&2; exit 2; }
cd "$(dirname "$0")" || exit 1
PROGRAM=$(mktemp) || exit 1
trap 'rm -f "$PROGRAM"' EXIT
g++ -O2 -std=c++17 scatter_kernels.cpp -I"$CUDA/include" -L"$CUDA/lib64" -lnvrtc -lcuda \
  -o "$PROGRAM" || exit 1
failed=0
for pass in "$@"; do
  LD_LIBRARY_PATH="$CUDA/lib64:$LD_LIBRARY_PATH" flock /tmp/intellect-quiet.lock \
    flock /tmp/intellect-gpu.lock timeout "${PASS_TIMEOUT:-1h}" "$PROGRAM" \
    > "$pass.csv" 2> "$pass.log"
  status=$?
  [ $status -eq 0 ] || failed=1
  echo "$pass: exit $status rows $(tail -n +2 "$pass.csv" | wc -l) load $(cut -d' ' -f1-3 /proc/loadavg)" >> passes.log
done
exit $failed
