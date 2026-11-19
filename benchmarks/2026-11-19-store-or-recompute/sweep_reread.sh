#!/bin/sh
# KINDS, NS and KS override the default lists; JS, a list of J, times the
# convolution layout instead.
DEVICE=${1:?usage: sweep_reread.sh c|llvm|cuda|wgsl baseline|default [OUT]}
SCHEDULE=${2:?usage: sweep_reread.sh c|llvm|cuda|wgsl baseline|default [OUT]}
OUT=$(realpath -m "${3:-results-reread.txt}")
INTELLECT=$(realpath "${INTELLECT:-../../build/release/intellect}")
export KINDS=${KINDS:-scale relu mul fma div sqrt silu exp} NS=${NS:-2 16 256 2048} KS=${KS:-64 1024 8192} JS=${JS:-}
cd "$(dirname "$0")"
gpu=""; case $DEVICE in cuda|wgsl) gpu="flock /tmp/intellect-gpu.lock" ;; esac
"$INTELLECT" reread.cpp c default mul 2 64 1 > /dev/null
flock -x /tmp/intellect-quiet.lock $gpu timeout 900 sh -c '
  uptime
  for kind in $KINDS; do
    for n in $NS; do
      for k in $KS; do
        for j in ${JS:-0}; do
          [ "$j" = 0 ] && j=""
          "$0" reread.cpp "$1" "$2" $kind $n $k 5 $j 2>&1 | grep -v "^Warning" || echo "failed $1 $2 $kind $n $k $j"
        done
      done
    done
  done
  uptime' "$INTELLECT" "$DEVICE" "$SCHEDULE" >> "$OUT"
