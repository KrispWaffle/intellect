#!/bin/sh
#   [FUNCTIONS="exp ..."] run_exhaustive.sh INTELLECT OUT
set -eu
INTELLECT=$(realpath "$1") OUT=$(realpath -m "$2")
cd "$(dirname "$0")"
for f in ${FUNCTIONS:-exp log tanh erf sin cos}; do
  while [ -n "$(find /tmp/intellect-quiet.wanted -mmin -45 2>/dev/null)" ]; do sleep 20; done
  flock -s /tmp/intellect-quiet.lock timeout 600 "$INTELLECT" exhaustive.cpp $f c >> "$OUT"
done
