#!/bin/sh
KEYS=$(realpath "${1:?usage: time_plans.sh KEYS BACKEND INTELLECT OUT}")
BACKEND=${2:?}
INTELLECT=$(realpath "${3:?}")
OUT=$(realpath -m "${4:?}")
cd "$(dirname "$0")"
gpu=""; case $BACKEND in CUDA|WGSL) gpu="flock /tmp/intellect-gpu.lock" ;; esac
"$INTELLECT" time_plans.cpp /dev/null C 1 > /dev/null
flock -x /tmp/intellect-quiet.lock $gpu timeout 600 sh -c \
  'uptime; "$0" time_plans.cpp "$1" "$2" 5 2>&1 | grep -v "^Warning"; uptime' \
  "$INTELLECT" "$KEYS" "$BACKEND" > "$OUT"
