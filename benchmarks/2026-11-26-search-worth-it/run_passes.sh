#!/bin/sh
# run_passes.sh: worth_it.cpp for each workload and backend, and the
# documented command (BEAM=2 examples/training/transformer.cpp), into
# results.csv. Each process is a row:
#   on-first      search on, empty caches: it searches every kernel
#   off-cold      search off, empty caches
#   off-warm      search off, the JIT cache off-cold filled
#   on-later      search on, the caches on-first filled: every kernel a hit
#   on-driver     CUDA only: search on, empty JIT and schedule caches, but the
#                 CUDA driver cache on-first filled
# "Empty caches" means a new XDG_CACHE_HOME (the JIT's module cache and the
# schedule cache) and, on CUDA, a new CUDA_CACHE_PATH (the driver's cache of
# compiled PTX), so the machine's ~/.nv/ComputeCache is never read or written.
# Rows with the search off and on use separate caches, so their order does
# not change what they find.
#
# Each workload and backend takes three holds of /tmp/intellect-quiet.lock,
# exclusive, and on CUDA /tmp/intellect-gpu.lock, after announcing itself in
# /tmp/intellect-quiet.wanted: on-first alone, since its search can take
# minutes; then off-cold, off-warm, on-later, off-warm, on-later in one
# sitting, so the step times with the search off and on alternate twice;
# then on-driver alone. Do not wrap this script in a lock: it takes them
# itself.
#   INTELLECT=build/release/intellect benchmarks/2026-11-26-search-worth-it/run_passes.sh
# PASSES, WORKLOADS, BACKENDS and OUT choose a part, so a pass can be split
# across sittings. A group whose rows OUT holds in full, none failed or timed
# out, is skipped, and a partial group's rows are dropped and the group run
# again, so a part that was stopped goes on from the group it was in; keep
# WORK, since the later groups read the caches the earlier ones filled. WORK
# keeps the programs built from the first INTELLECT it saw, and refuses another.
# LIMIT stops one process, not a hold: the middle hold runs five.
#
# The caches each row empties or reuses are the JIT's module cache and the
# schedule cache (XDG_CACHE_HOME) and the CUDA driver's (CUDA_CACHE_PATH).
# intellect's PTX cache is off by default, so a CUDA row compiles its PTX with
# NVRTC again however warm the others are.
set -u
INTELLECT=${INTELLECT:?set INTELLECT to a release intellect}
INTELLECT=$(cd "$(dirname "$INTELLECT")" && pwd)/$(basename "$INTELLECT")
WORK=${WORK:-$(mktemp -d)} || exit 1
mkdir -p "$WORK" && WORK=$(cd "$WORK" && pwd) || exit 1
cd "$(dirname "$0")"
OWN_WANTED=0
cleanup() { [ $OWN_WANTED = 1 ] && rm -f /tmp/intellect-quiet.wanted; }
trap cleanup EXIT
trap 'exit 1' INT TERM
if [ -f "$WORK/intellect.txt" ] && [ "$(cat "$WORK/intellect.txt")" != "$INTELLECT" ]; then
  echo "WORK holds programs built by $(cat "$WORK/intellect.txt"), not $INTELLECT; use another WORK" >&2
  exit 1
fi
if [ ! -x "$WORK/worth_it" ] || [ ! -x "$WORK/example_program" ] || [ ! -f "$WORK/intellect.txt" ]; then
  rm -rf "$WORK/worth_it" "$WORK/example_program" "$WORK/intellect.txt" "$WORK/program" "$WORK/example"
  flock -s /tmp/intellect-quiet.lock "$INTELLECT" --cache-dir "$WORK/program" worth_it.cpp > "$WORK/compile.log" 2>&1
  [ $? -eq 2 ] || { cat "$WORK/compile.log"; echo "worth_it.cpp did not build" >&2; exit 1; }
  cp "$WORK/program"/*/program "$WORK/worth_it" || exit 1
  flock -s /tmp/intellect-quiet.lock "$INTELLECT" --cache-dir "$WORK/example" \
    ../../examples/training/transformer.cpp --help > "$WORK/example.log" 2>&1 || { cat "$WORK/example.log"; exit 1; }
  cp "$WORK/example"/*/program "$WORK/example_program" || exit 1
  echo "$INTELLECT" > "$WORK/intellect.txt"
fi
PASSES=${PASSES:-1 2}
WORKLOADS=${WORKLOADS:-example mnist transformer gpt2 smollm}
BACKENDS=${BACKENDS:-c llvm cuda}
LIMIT=${LIMIT:-570}
GAP=${GAP:-30}
OUT=${OUT:-results.csv}
[ -f "$OUT" ] || echo "pass,workload,backend,run,seconds,compile_s,step_ms,check,searched,cache_hits,measured,load1,gpu" > "$OUT"

announce() {
  while :; do
    if [ -e /tmp/intellect-quiet.wanted ] && [ -z "$(find /tmp/intellect-quiet.wanted -mmin +45 2>/dev/null)" ]; then
      sleep 1
      continue
    fi
    [ -e /tmp/intellect-quiet.wanted ] && rm -f /tmp/intellect-quiet.wanted
    ( set -C; : > /tmp/intellect-quiet.wanted ) 2>/dev/null && break
  done
  OWN_WANTED=1
}

acquire() {
  announce
  exec 9>/tmp/intellect-quiet.lock
  flock -x 9 || exit 1
  if [ "$1" = cuda ]; then exec 8>/tmp/intellect-gpu.lock; flock -x 8 || exit 1; fi
}

release() {
  exec 8>&- 9>&-
  rm -f /tmp/intellect-quiet.wanted
  OWN_WANTED=0
  sleep "$GAP"
}

row() {
  pass=$1 workload=$2 backend=$3 run=$4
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
  gpu=-
  [ "$backend" = cuda ] &&
    gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ' | tr , /)
  load=$(cut -d' ' -f1 /proc/loadavg)
  start=$(date +%s.%N)
  if [ "$workload" = example ]; then
    beam=0; [ "$switch" = on ] && beam=2
    device=--cpu; [ "$backend" = cuda ] && device=--cuda
    XDG_CACHE_HOME="$xdg" CUDA_CACHE_PATH="$nv" CUDA_CACHE_MAXSIZE=4294967296 BEAM=$beam \
      timeout "$LIMIT" "$WORK/example_program" $device > "$WORK/out" 2> "$WORK/err" 9>&- 8>&-
  else
    env -u BEAM XDG_CACHE_HOME="$xdg" CUDA_CACHE_PATH="$nv" CUDA_CACHE_MAXSIZE=4294967296 \
      timeout "$LIMIT" "$WORK/worth_it" "$workload" "$backend" "$switch" > "$WORK/out" 2> "$WORK/err" 9>&- 8>&-
  fi
  status=$?
  seconds=$(echo "$(date +%s.%N) - $start" | bc)
  if [ $status -ne 0 ]; then
    echo "pass $pass $workload $backend $run: exit $status" >&2
    cat "$WORK/err" >&2
    result=failed; [ $status -eq 124 ] && result=timeout
    echo "$pass,$workload,$backend,$run,$seconds,$result,,,,,,$load,$gpu" >> "$OUT"
    return 1
  fi
  if [ "$workload" = example ]; then
    loss=$(sed -n 's/^Mean training loss: //p' "$WORK/out")
    [ -n "$loss" ] || { echo "pass $pass example $backend $run: no loss" >&2; return 1; }
    echo "$pass,$workload,$backend,$run,$seconds,,,$loss,,,,$load,$gpu" >> "$OUT"
  else
    IFS=, read -r got_workload got_backend got_switch compile step check searched hits measured < "$WORK/out"
    if [ "$got_workload,$got_backend,$got_switch" != "$workload,$backend,$switch" ] ||
       ! echo "$compile,$step,$check,$searched,$hits,$measured" |
         grep -Eq '^([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][-+]?[0-9]+)?,([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][-+]?[0-9]+)?,-?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][-+]?[0-9]+)?(,[0-9]+){3}$'; then
      echo "pass $pass $workload $backend $run: no result row" >&2
      echo "$pass,$workload,$backend,$run,$seconds,failed,,,,,,$load,$gpu" >> "$OUT"
      return 1
    fi
    echo "$pass,$workload,$backend,$run,$seconds,$compile,$step,$check,$searched,$hits,$measured,$load,$gpu" >> "$OUT"
  fi
}

recorded() {
  awk -F, -v p="$1" -v w="$2" -v b="$3" -v want="$4" '
    BEGIN { n = split(want, runs, " "); for (i = 1; i <= n; i++) need[runs[i]]++ }
    $1 == p && $2 == w && $3 == b && $4 in need { if ($6 == "failed" || $6 == "timeout") bad = 1; else have[$4]++ }
    END { if (bad) exit 1; for (r in need) if (have[r] < need[r]) exit 1 }' "$OUT"
}
forget() {
  awk -F, -v p="$1" -v w="$2" -v b="$3" -v want=" $4 " \
    '!($1 == p && $2 == w && $3 == b && index(want, " " $4 " "))' "$OUT" > "$OUT.tmp" && mv "$OUT.tmp" "$OUT" ||
    { echo "cannot drop rows from $OUT" >&2; exit 1; }
}
group() {
  pass=$1 workload=$2 backend=$3 runs=$4
  recorded "$pass" "$workload" "$backend" "$runs" && return 0
  forget "$pass" "$workload" "$backend" "$runs"
  acquire "$backend"
  for run in $runs; do
    row "$pass" "$workload" "$backend" "$run" || failed=1
  done
  release
}

failed=0
for pass in $PASSES; do
  for workload in $WORKLOADS; do
    for backend in $BACKENDS; do
      [ "$workload" = example ] && [ "$backend" = llvm ] && continue
      # on-later and on-driver read the caches on-first fills, so a new
      # on-first drops them, and a failed one skips them.
      if ! recorded "$pass" "$workload" "$backend" on-first; then
        forget "$pass" "$workload" "$backend" "off-cold off-warm on-later on-driver"
        group "$pass" "$workload" "$backend" on-first
        recorded "$pass" "$workload" "$backend" on-first || { failed=1; continue; }
      fi
      group "$pass" "$workload" "$backend" "off-cold off-warm on-later off-warm on-later"
      [ "$backend" = cuda ] && group "$pass" "$workload" "$backend" on-driver
    done
  done
done
exit $failed
