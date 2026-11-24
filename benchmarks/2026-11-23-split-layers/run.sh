#!/bin/sh
MODEL=${1:?usage: run.sh MODEL_DIR}
if [ -z "$SPLIT_LAYERS_LOCKED" ]; then
  (set -C; : > /tmp/intellect-quiet.wanted) 2> /dev/null || { echo "another timer is waiting" >&2; exit 75; }
  trap 'rm -f /tmp/intellect-quiet.wanted' EXIT
  trap 'exit 1' INT TERM
  SPLIT_LAYERS_LOCKED=1 flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock "$0" "$@"
  exit $?
fi
INTELLECT=${INTELLECT:-intellect}
case $INTELLECT in */*) INTELLECT=$(realpath "$INTELLECT") ;; esac
MODEL=$(realpath "$MODEL")
if [ -n "$INTELLECT_DAWN" ]; then
  INTELLECT_DAWN=$(realpath -e "$INTELLECT_DAWN") || exit 1
  export INTELLECT_DAWN
fi
cd "$(dirname "$0")"
OUT=${OUT:-results.txt}
LOGITS=cpu.logits
trap 'rm -f $LOGITS' EXIT
status=0
gpus=cuda; [ -n "$INTELLECT_DAWN" ] && gpus="cuda webgpu"
"$INTELLECT" decode.cpp --help > /dev/null 2>&1
{ uptime; nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader; } > "$OUT"
side() {
  echo "== $*" >> "$OUT"
  /usr/bin/time -f 'peak host memory %M KB' timeout 900 "$INTELLECT" decode.cpp "$MODEL" "$@" \
    --context 512 --tokens 32 --rounds 3 > side.out 2>&1 &
  peak=0
  while kill -0 $! 2> /dev/null; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    [ "$used" -gt "$peak" ] && peak=$used
    sleep 0.2
  done
  wait $! || { echo "failed: $?" >> "$OUT"; status=1; }
  grep -v '^Warning: ' side.out >> "$OUT"
  rm -f side.out
  echo "peak GPU memory $peak MiB" >> "$OUT"
}
side --cpu --logits $LOGITS
for i in 1 2 3; do
  side --cpu --compare $LOGITS
  for gpu in $gpus; do
    side --$gpu --compare $LOGITS
    side --$gpu --gpu-layers 6:18 --compare $LOGITS
  done
done
profile() {
  functions=$1
  shift
  echo "== profile $*" >> "$OUT"
  "$INTELLECT" profile --format csv decode.cpp "$MODEL" "$@" --context 512 --tokens 8 --rounds 1 \
    > profile.out 2> profile.err || { echo "failed: $?" >> "$OUT"; cat profile.err >> "$OUT"; status=1; }
  grep -E '^(kind|program|function),' profile.out | cut -d, -f1-10 >> "$OUT"
  for kind in program function; do
    [ "$(grep -c "^$kind," profile.out)" = "$functions" ] ||
      { echo "failed: expected $functions $kind rows" >> "$OUT"; status=1; }
  done
  rm -f profile.out profile.err
}
profile 1 --cpu
profile 1 --cuda
profile 4 --cuda --gpu-layers 6:18
uptime >> "$OUT"
exit $status
