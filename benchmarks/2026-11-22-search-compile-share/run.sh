#!/bin/sh
# run.sh: search_share.cpp for each backend and case, two passes, into
# results.csv. Each backend and case runs three processes: cold (an empty JIT
# cache, and on CUDA an empty driver cache, CUDA_CACHE_PATH), none (no JIT
# cache; on CUDA the driver cache the cold run filled) and warm (the JIT
# cache the cold run filled). Each process holds /tmp/intellect-quiet.lock
# exclusively, and on CUDA /tmp/intellect-gpu.lock, after announcing itself
# in /tmp/intellect-quiet.wanted. INTELLECT names a Release build's
# intellect with phases.patch applied. Do not wrap this script in a lock: it
# takes them itself.
set -u
INTELLECT=${INTELLECT:?set INTELLECT to a release intellect}
cd "$(dirname "$0")"
WORK=$(mktemp -d) || exit 1
OWN_WANTED=0
cleanup() { [ $OWN_WANTED = 1 ] && rm -f /tmp/intellect-quiet.wanted; rm -rf "$WORK"; }
trap cleanup EXIT
trap 'exit 1' INT TERM
"$INTELLECT" --cache-dir "$WORK/program" search_share.cpp > "$WORK/compile.log" 2>&1
PROGRAM=$(echo "$WORK/program"/*/program)
[ -x "$PROGRAM" ] || { cat "$WORK/compile.log"; echo "expected one compiled program, found: $PROGRAM"; exit 1; }
PASSES=${PASSES:-1 2}
BACKENDS=${BACKENDS:-c-gcc c-clang llvm cuda}
CASES=${CASES:-matmul transformer}
OUT=${OUT:-results.csv}
# Rows to leave out, as pass-backend-case-run words: llvm transformer none
# runs one process past the 10 minutes a hold may last.
SKIP=${SKIP:-}
[ -f "$OUT" ] || echo "pass,backend,case,run,seconds,measured,searches,compiles,search_ms,compile_ms,render_ms,check_ms,timing_ms,inputs_ms,load1" > "$OUT"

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

# One process under the locks: the program's stdout row, then the numbers
# of the search-phases line it prints on stderr.
row() {
  pass=$1 backend=$2 kind=$3 run=$4 cache=$5
  case " $SKIP " in *" $pass-$backend-$kind-$run "*) return 0;; esac
  announce
  exec 9>/tmp/intellect-quiet.lock
  flock -x 9
  [ "$backend" = cuda ] && { exec 8>/tmp/intellect-gpu.lock; flock -x 8; }
  load=$(cut -d' ' -f1 /proc/loadavg)
  CUDA_CACHE_PATH="$WORK/nv-$pass-$backend-$kind" CUDA_CACHE_MAXSIZE=4294967296 \
    "$PROGRAM" "$backend" "$kind" "$cache" > "$WORK/out" 2> "$WORK/err" 9>&- 8>&-
  status=$?
  exec 8>&- 9>&-
  rm -f /tmp/intellect-quiet.wanted
  OWN_WANTED=0
  phases=$(grep '^search-phases ' "$WORK/err" | sed 's/^search-phases //; s/[a-z_]*=//g; s/ /,/g')
  if [ $status -ne 0 ] || [ -z "$phases" ]; then
    echo "pass $pass $backend $kind $run: exit $status" >&2
    cat "$WORK/err" >&2
    return 1
  fi
  IFS=, read -r _ _ _ seconds measured < "$WORK/out"
  echo "$pass,$backend,$kind,$run,$seconds,$measured,$phases,$load" >> "$OUT"
}

failed=0
for pass in $PASSES; do
  for kind in $CASES; do
    for backend in $BACKENDS; do
      dir="$WORK/jit-$pass-$backend-$kind"
      row "$pass" "$backend" "$kind" cold "$dir" || failed=1
      row "$pass" "$backend" "$kind" none none || failed=1
      row "$pass" "$backend" "$kind" warm "$dir" || failed=1
    done
  done
done
exit $failed
