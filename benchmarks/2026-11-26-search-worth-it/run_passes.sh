#!/bin/sh
# run_passes.sh: worth_it.cpp for each workload and backend, and the
# documented command (BEAM=2 examples/training/transformer.cpp), into
# results.csv. Each workload and backend runs, in this order, so that rows
# with the search off and on alternate:
#   off-cold      search off, empty caches
#   on-first      search on, empty caches: it searches every kernel
#   off-warm      search off, the JIT cache off-cold filled
#   on-later      search on, the caches on-first filled: every kernel a hit
#   on-driver     CUDA only: search on, empty JIT and schedule caches, but the
#                 CUDA driver cache on-first filled
# "Empty caches" means a new XDG_CACHE_HOME (the JIT's module cache and the
# schedule cache) and, on CUDA, a new CUDA_CACHE_PATH (the driver's cache of
# compiled PTX), so the machine's ~/.nv/ComputeCache is never read or written.
# Each process holds /tmp/intellect-quiet.lock exclusively, and on CUDA
# /tmp/intellect-gpu.lock, after announcing itself in
# /tmp/intellect-quiet.wanted, and releases both before the next row. Do not
# wrap this script in a lock: it takes them itself.
#   INTELLECT=build/release/intellect benchmarks/2026-11-26-search-worth-it/run_passes.sh
# PASSES, WORKLOADS, BACKENDS and OUT choose a part, so a pass can be split
# across sittings; ROWS limits the rows (default: all five).
set -u
INTELLECT=${INTELLECT:?set INTELLECT to a release intellect}
INTELLECT=$(cd "$(dirname "$INTELLECT")" && pwd)/$(basename "$INTELLECT")
cd "$(dirname "$0")"
WORK=${WORK:-$(mktemp -d)} || exit 1
mkdir -p "$WORK"
OWN_WANTED=0
cleanup() { [ $OWN_WANTED = 1 ] && rm -f /tmp/intellect-quiet.wanted; }
trap cleanup EXIT
trap 'exit 1' INT TERM
if [ ! -x "$WORK/worth_it" ]; then
  "$INTELLECT" --cache-dir "$WORK/program" worth_it.cpp > "$WORK/compile.log" 2>&1
  cp "$WORK/program"/*/program "$WORK/worth_it" || { cat "$WORK/compile.log"; exit 1; }
  "$INTELLECT" --cache-dir "$WORK/example" ../../examples/training/transformer.cpp --help > /dev/null 2>&1
  cp "$WORK/example"/*/program "$WORK/example_program" || exit 1
fi
PASSES=${PASSES:-1 2}
WORKLOADS=${WORKLOADS:-example mnist transformer gpt2 smollm}
BACKENDS=${BACKENDS:-c llvm cuda}
ROWS=${ROWS:-off-cold on-first off-warm on-later on-driver}
OUT=${OUT:-results.csv}
[ -f "$OUT" ] || echo "pass,workload,backend,run,seconds,compile_s,step_ms,check,searched,cache_hits,measured,load1,gpu" > "$OUT"

announce() {
  while :; do
    if [ -e /tmp/intellect-quiet.wanted ] && [ -z "$(find /tmp/intellect-quiet.wanted -mmin +45 2>/dev/null)" ]; then
      sleep 20
      continue
    fi
    [ -e /tmp/intellect-quiet.wanted ] && rm -f /tmp/intellect-quiet.wanted
    ( set -C; : > /tmp/intellect-quiet.wanted ) 2>/dev/null && break
  done
  OWN_WANTED=1
}

# One process under the locks. The worth_it rows print their own CSV row;
# the example's row is its wall time and its mean training loss.
row() {
  pass=$1 workload=$2 backend=$3 run=$4
  # The caches each row reads: off-warm reuses off-cold's, on-later on-first's,
  # and on-driver only on-first's driver cache.
  dir=$WORK/$pass-$workload-$backend
  case "$run" in
    off-cold) xdg=$dir/xdg-off nv=$dir/nv-off; rm -rf "$xdg" "$nv" ;;
    off-warm) xdg=$dir/xdg-off nv=$dir/nv-off ;;
    on-first) xdg=$dir/xdg-on nv=$dir/nv-on; rm -rf "$xdg" "$nv" ;;
    on-later) xdg=$dir/xdg-on nv=$dir/nv-on ;;
    on-driver) xdg=$dir/xdg-driver nv=$dir/nv-on; rm -rf "$xdg" ;;
  esac
  mkdir -p "$xdg" "$nv"
  switch=${run%%-*}
  announce
  exec 9>/tmp/intellect-quiet.lock
  flock -x 9
  gpu=-
  if [ "$backend" = cuda ]; then
    exec 8>/tmp/intellect-gpu.lock; flock -x 8
    gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ' | tr , /)
  fi
  load=$(cut -d' ' -f1 /proc/loadavg)
  start=$(date +%s.%N)
  if [ "$workload" = example ]; then
    beam=0; [ "$switch" = on ] && beam=2
    device=--cpu; [ "$backend" = cuda ] && device=--cuda
    XDG_CACHE_HOME="$xdg" CUDA_CACHE_PATH="$nv" CUDA_CACHE_MAXSIZE=4294967296 BEAM=$beam \
      "$WORK/example_program" $device > "$WORK/out" 2> "$WORK/err" 9>&- 8>&-
  else
    env -u BEAM XDG_CACHE_HOME="$xdg" CUDA_CACHE_PATH="$nv" CUDA_CACHE_MAXSIZE=4294967296 \
      "$WORK/worth_it" "$workload" "$backend" "$switch" > "$WORK/out" 2> "$WORK/err" 9>&- 8>&-
  fi
  status=$?
  seconds=$(echo "$(date +%s.%N) - $start" | bc)
  exec 8>&- 9>&-
  rm -f /tmp/intellect-quiet.wanted
  OWN_WANTED=0
  if [ $status -ne 0 ]; then
    echo "pass $pass $workload $backend $run: exit $status" >&2
    cat "$WORK/err" >&2
    echo "$pass,$workload,$backend,$run,$seconds,failed,,,,,,$load,$gpu" >> "$OUT"
    return 1
  fi
  if [ "$workload" = example ]; then
    loss=$(sed -n 's/^Mean training loss: //p' "$WORK/out")
    [ -n "$loss" ] || { echo "pass $pass example $backend $run: no loss" >&2; return 1; }
    echo "$pass,$workload,$backend,$run,$seconds,,,$loss,,,,$load,$gpu" >> "$OUT"
  else
    IFS=, read -r _ _ _ compile step check searched hits measured < "$WORK/out"
    echo "$pass,$workload,$backend,$run,$seconds,$compile,$step,$check,$searched,$hits,$measured,$load,$gpu" >> "$OUT"
  fi
}

failed=0
for pass in $PASSES; do
  for workload in $WORKLOADS; do
    for backend in $BACKENDS; do
      [ "$workload" = example ] && [ "$backend" = llvm ] && continue
      for run in $ROWS; do
        [ "$run" = on-driver ] && [ "$backend" != cuda ] && continue
        row "$pass" "$workload" "$backend" "$run" || failed=1
      done
    done
  done
done
exit $failed
