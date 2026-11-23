#!/bin/sh
# run_passes.sh GPU PASS...: one pass of walk_sweep.cpp per name, written to
# GPU/PASS.csv and GPU/PASS.log in CHUNKS chunks, each holding the locks
# alone, with a line per chunk in GPU/passes.log; GPU/compile.log and
# GPU/reject.log record the compile and the rejection check. Exits nonzero if
# any chunk fails. INTELLECT names the release build's intellect when it is
# not on PATH; SAMPLES sets the samples a row's median takes (default 7),
# CHUNK_TIMEOUT bounds each chunk (default 10m).
#   ./run_passes.sh rtx3060ti pass1 pass2
INTELLECT=$(readlink -f "$(command -v "${INTELLECT:-intellect}")") || { echo "no intellect; set INTELLECT"; exit 1; }
CHUNKS=6
cd "$(dirname "$0")" || exit 1
mkdir -p "$1" || exit 1
SWEEP=$PWD/walk_sweep.cpp
cd "$1" || exit 1
shift
CACHE=$(mktemp -d) || exit 1
REQUEST=/tmp/intellect-quiet.wanted
trap 'rm -rf "$CACHE" "$REQUEST.$$"; [ "$(cat $REQUEST 2> /dev/null)" = $$ ] && rm -f $REQUEST' EXIT
trap 'exit 1' INT TERM
flock -s /tmp/intellect-quiet.lock "$INTELLECT" --cache-dir "$CACHE" "$SWEEP" --none \
  > compile.log 2>&1 || { cat compile.log; exit 1; }
PROGRAM=$(echo "$CACHE"/*/program)
[ -x "$PROGRAM" ] || { echo "expected one compiled program, found: $PROGRAM"; exit 1; }
flock /tmp/intellect-gpu.lock "$PROGRAM" --samples 1 --reject > /dev/null 2> reject.log
grep -q "cuda_walk: output differs from the host loop" reject.log ||
  { echo "the walk without its add was not rejected:"; cat reject.log; exit 1; }
quiet() {
  ! pgrep -x 'cc1plus|cc1|cmake|ctest|nvcc' > /dev/null &&
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] &&
    awk '{exit !($1 < 2.5)}' /proc/loadavg
}
failed=0
for pass in "$@"; do
  echo "S,R,D,axis,ids,selected,kernel,ms" > "$pass.csv"
  : > "$pass.log"
  chunk=0
  while [ $chunk -lt $CHUNKS ]; do
    calm=0
    waited=$(date +%s)
    while [ $calm -lt 3 ]; do
      if quiet; then calm=$((calm + 1)); else calm=0; sleep 30; fi
      [ $calm -gt 0 ] && [ $calm -lt 3 ] && sleep 30
      if [ $(($(date +%s) - waited)) -ge 1800 ]; then
        echo $$ > "$REQUEST.$$" && ln "$REQUEST.$$" $REQUEST 2> /dev/null
        rm -f "$REQUEST.$$"
      fi
    done
    before=$(cut -d' ' -f1-3 /proc/loadavg)
    start=$(date +%s)
    flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock \
      timeout "${CHUNK_TIMEOUT:-10m}" "$PROGRAM" --samples "${SAMPLES:-7}" --chunk $chunk --chunks $CHUNKS \
      > "$CACHE/chunk.csv" 2>> "$pass.log"
    status=$?
    [ $status -eq 0 ] || failed=1
    tail -n +2 "$CACHE/chunk.csv" >> "$pass.csv"
    echo "$pass chunk $chunk/$CHUNKS: exit $status rows $(tail -n +2 "$CACHE/chunk.csv" | wc -l)" \
      "waited $((start - waited)) s ran $(($(date +%s) - start)) s" \
      "load before $before after $(cut -d' ' -f1-3 /proc/loadavg)" >> passes.log
    chunk=$((chunk + 1))
  done
done
exit $failed
