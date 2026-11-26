#!/bin/sh
# card146.sh <gpu> <part> <pass>: one part of card #146's sweep, one pass,
# through run_passes.sh, written to <gpu>-146-<part>-<pass>-*.csv. Parts:
#   below1 below2 below3  --set below in three parts
#   beyond                --set beyond
#   wide1 wide2           --set wide in two parts
#   wideviews             --set wideviews
#   aligned               --set aligned
#   transposed            --set transposed (card #107's set)
#   selftest              --self-test, written to <gpu>-146-selftest.log
# Each part runs alone and replaces its own files. While it runs it holds
# /tmp/intellect-quiet.wanted, so builds and tests wait for the sweep; it
# waits for another timer's file first. matmuls.cpp takes the quiet and GPU
# locks itself, so do not wrap this in flock.
set -u
[ $# -eq 3 ] || [ "${2:-}" = selftest ] || { echo "usage: card146.sh GPU PART PASS"; exit 2; }
gpu=$1 part=$2 pass=${3:-}
case $part in
  below[123]) args="--set below --part ${part#below}/3" ;;
  beyond) args="--set beyond" ;;
  wide[12]) args="--set wide --part ${part#wide}/2" ;;
  wideviews) args="--set wideviews" ;;
  aligned) args="--set aligned" ;;
  transposed) args="--set transposed" ;;
  selftest) args="--self-test" ;;
  *) echo "unknown part $part"; exit 2 ;;
esac
cd "$(dirname "$0")"
wanted=/tmp/intellect-quiet.wanted
while :; do
  # A file older than 45 minutes is left over from a timer that died.
  [ -e "$wanted" ] && [ -n "$(find "$wanted" -mmin +45 2>/dev/null)" ] && rm -f "$wanted"
  echo $$ > "$wanted.$$" && ln "$wanted.$$" "$wanted" 2>/dev/null && { rm -f "$wanted.$$"; break; }
  rm -f "$wanted.$$"
  sleep 5
done
trap '[ "$(cat "$wanted" 2>/dev/null)" = $$ ] && rm -f "$wanted"' EXIT
trap 'exit 1' INT TERM
if [ "$part" = selftest ]; then
  "${INTELLECT:-intellect}" matmuls.cpp --self-test > "$gpu-146-selftest.log" 2>&1
  status=$?
  tail -1 "$gpu-146-selftest.log"
  exit $status
fi
SWEEP_ARGS=$args ./run_passes.sh "$gpu-146-$part-$pass"
