#!/bin/sh
MODEL=${1:?usage: run.sh MODEL_DIR BEFORE_CHECKOUT}
BEFORE=${2:?usage: run.sh MODEL_DIR BEFORE_CHECKOUT}
HERE=$(dirname "$(realpath "$0")")
SPLIT=benchmarks/2026-11-23-split-layers
status=0
INTELLECT=$BEFORE/build/release/intellect "$BEFORE/$SPLIT/run.sh" "$MODEL" &&
  cp "$BEFORE/$SPLIT/results.txt" "$HERE/results-before.txt" || status=1
OUT=$HERE/results-after.txt INTELLECT=$HERE/../../build/release/intellect "$HERE/../../$SPLIT/run.sh" "$MODEL" || status=1
exit $status
