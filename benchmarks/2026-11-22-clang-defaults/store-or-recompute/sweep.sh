#!/bin/sh
# sweep.sh SAMPLES VECTOR_OUT CONV_OUT: every C case of both layouts and
# schedules, one reread.cpp process each, with SAMPLES samples per row (0
# checks without timing). It takes no lock; run_passes.sh holds it. A case
# that exits nonzero prints "failed ...", which analyze.py refuses, and the
# script then exits 1.
: "${INTELLECT:?}" "${CACHE:?}" "${KINDS:?}" "${NS:?}" "${KS:?}" "${CONV_KINDS:?}" "${CONV_NS:?}" "${CONV_KS:?}" "${JS:?}"
samples=${1:?usage: sweep.sh SAMPLES VECTOR_OUT CONV_OUT} vector=${2:?} conv=${3:?}
cd "$(dirname "$0")" || exit 1
one() {
  out=$("$INTELLECT" --cache-dir "$CACHE" reread.cpp c "$@" 2>&1) || out="failed c $* $out"
  printf '%s\n' "$out" | grep -v "^Warning"
}
{
  uptime
  for schedule in default baseline; do
    for kind in $KINDS; do for n in $NS; do for k in $KS; do
      one $schedule $kind $n $k $samples
    done; done; done
  done
  uptime
} > "$vector"
{
  uptime
  for schedule in default baseline; do
    for kind in $CONV_KINDS; do for n in $CONV_NS; do for k in $CONV_KS; do for j in $JS; do
      one $schedule $kind $n $k $samples $j
    done; done; done; done
  done
  uptime
} > "$conv"
! grep -q "^failed" "$vector" "$conv"
