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
#   inventory             every part's rows from --list, written to
#                         card146-inventory.txt (no GPU; card146.py checks
#                         the timed rows against it)
# Each part runs alone and replaces its own files. While it runs it holds
# /tmp/intellect-quiet.wanted, so builds and tests wait for the sweep; it
# waits for another timer's file first. matmuls.cpp takes the quiet and GPU
# locks itself, so do not wrap this in flock.
set -u
[ $# -eq 3 ] || [ "${2:-}" = selftest ] || [ "${2:-}" = inventory ] || { echo "usage: card146.sh GPU PART PASS"; exit 2; }
gpu=$1 part=$2 pass=${3:-}
case $part in
  below[123]) args="--set below --part ${part#below}/3" ;;
  beyond) args="--set beyond" ;;
  wide[12]) args="--set wide --part ${part#wide}/2" ;;
  wideviews) args="--set wideviews" ;;
  aligned) args="--set aligned" ;;
  transposed) args="--set transposed" ;;
  selftest) args="--self-test" ;;
  inventory) args="" ;;
  *) echo "unknown part $part"; exit 2 ;;
esac
cd "$(dirname "$0")"
if [ "$part" = inventory ]; then
  for p in below1 below2 below3 beyond wide1 wide2 wideviews aligned; do
    case $p in
      below[123]) a="--set below --part ${p#below}/3" ;;
      wide[12]) a="--set wide --part ${p#wide}/2" ;;
      *) a="--set $p" ;;
    esac
    "${INTELLECT:-intellect}" matmuls.cpp $a --list > card146-inventory.part || { rm -f card146-inventory.part; exit 1; }
    rows=$(sed '$d' card146-inventory.part | wc -l)
    [ "$rows" -gt 0 ] || { echo "--list printed no rows for $p"; rm -f card146-inventory.part; exit 1; }
    sed '$d' card146-inventory.part | sed "s/^/$p /"
  done > card146-inventory.new || exit 1
  rm -f card146-inventory.part
  mv card146-inventory.new card146-inventory.txt || exit 1
  wc -l < card146-inventory.txt
  exit 0
fi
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
