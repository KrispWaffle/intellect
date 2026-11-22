#!/bin/sh
# run_passes.sh OUT: compiles where_select.cpp with main's CLI (A) and the
# branch's (B), checks that each refuses a wrong timed batch on C, LLVM and
# CUDA, runs one untimed pass per side to fill the JIT, PTX and CUDA driver
# caches, then times the passes A1 B1 A2 B2 into OUT. Exits nonzero if any
# step fails.
#   A=<main>/build/release/intellect B=<branch>/build/release/intellect ./run_passes.sh rtx3060ti
OUT=${1:?usage: A=<cli> B=<cli> run_passes.sh OUT}
: "${A:?A names the intellect CLI built from main}" "${B:?B names the intellect CLI built from the branch}"
QUIET_REQUEST=/tmp/intellect-quiet.wanted
cd "$(dirname "$0")" || exit 1
mkdir -p "$OUT" || exit 1
CACHE=$(mktemp -d) || exit 1
cleanup() {
  kill "$!" 2> /dev/null && wait "$!"
  rm -f "$QUIET_REQUEST.$$"
  [ "$(cat "$QUIET_REQUEST" 2> /dev/null)" = $$ ] && rm -f "$QUIET_REQUEST"
  rm -rf "$CACHE"
}
trap cleanup EXIT
trap 'exit 1' INT TERM
SCOPE="systemd-run --user --scope -q -p MemoryMax=16G"

for side in A B; do
  eval cli=\$$side
  flock -s /tmp/intellect-quiet.lock $SCOPE timeout 15m "$cli" --cache-dir "$CACHE/$side" where_select.cpp --none \
    > "$OUT/compile-$side.log" 2>&1 || { cat "$OUT/compile-$side.log"; exit 1; }
  program=$(echo "$CACHE/$side"/*/program)
  [ -x "$program" ] || { echo "expected one compiled program for $side, found: $program"; exit 1; }
  eval program_$side=\$program
  : > "$OUT/reject-$side.log"
  for backend in C LLVM CUDA; do
    flock -s /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock $SCOPE timeout 10m \
      "$program" --reject $backend --cache "$CACHE/kernels" > /dev/null 2>> "$OUT/reject-$side.log"
    status=$?
    grep -q "sigmoid on $backend: a timed batch's output differs from its first output" "$OUT/reject-$side.log" &&
      [ $status -eq 1 ] ||
      { echo "$side: the wrong batch on $backend was not refused (exit $status):"; cat "$OUT/reject-$side.log"; exit 1; }
  done
  flock -s /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock $SCOPE timeout 10m \
    "$program" --samples 0 --cache "$CACHE/kernels" > "$OUT/warm-$side.csv" 2> "$OUT/warm-$side.log" ||
    { echo "$side: the untimed pass failed:"; cat "$OUT/warm-$side.log"; exit 1; }
done

quiet() {
  ! pgrep -x 'cc1plus|cc1|cmake|ctest|nvcc' > /dev/null &&
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] &&
    awk '{exit !($1 < 2.5)}' /proc/loadavg
}
failed=0
for pass in 1 2; do
  for side in A B; do
    eval program=\$program_$side
    waited=$(date +%s)
    (sleep 1800 & s=$!; trap 'kill $s 2> /dev/null' TERM
      wait $s && echo $$ > "$QUIET_REQUEST.$$" && ln "$QUIET_REQUEST.$$" "$QUIET_REQUEST" 2> /dev/null
      rm -f "$QUIET_REQUEST.$$") &
    calm=0
    while [ $calm -lt 3 ]; do
      if quiet; then calm=$((calm + 1)); else calm=0; sleep 30; fi
      [ $calm -gt 0 ] && [ $calm -lt 3 ] && sleep 30
    done
    before=$(cut -d' ' -f1-3 /proc/loadavg)
    flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock \
      sh -c 'kill "$0" 2> /dev/null; exec "$@"' "$!" \
      $SCOPE timeout 10m \
      "$program" --cache "$CACHE/kernels" > "$OUT/$side$pass.csv" 2> "$OUT/$side$pass.log"
    status=$?
    kill "$!" 2> /dev/null; wait "$!"
    [ $status -eq 0 ] || failed=1
    echo "$side$pass: exit $status rows $(tail -n +2 "$OUT/$side$pass.csv" | wc -l)" \
      "waited $(($(date +%s) - waited)) s load before $before after $(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/passes.log"
  done
done
exit $failed
