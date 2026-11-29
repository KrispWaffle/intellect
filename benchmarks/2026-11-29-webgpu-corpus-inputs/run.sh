#!/bin/sh
# usage: INTELLECT_DAWN=/path/libwebgpu_dawn.so run.sh BUILD_DIR LABEL
# Writes LABEL.env.txt, LABEL.conv.txt and LABEL.margins.txt next to this script.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
build=$(cd "$1" && pwd)
label=$2
: "${INTELLECT_DAWN:?export INTELLECT_DAWN}"
flock -s /tmp/intellect-quiet.lock cmake --build "$build" --target intellect --parallel 8 >/dev/null
cd "$here"
{
  git rev-parse HEAD
  uname -n
  grep -E '^(build_type|cxx|compiler_version) ' "$build/intellect.toml"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || true
  echo "INTELLECT_DAWN=$INTELLECT_DAWN"
} > "$label.env.txt"
run() { flock -s /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock "$build/intellect" corpus_bits.cpp "$@" 2>&1 | grep -v '^Warning: maxDynamicStorageBuffers'; }
run conv conv2d_padded_bias 147 | sed '/^--- baseline WGSL/q' > "$label.conv.txt"
run margins > "$label.margins.txt"
echo "wrote $here/$label.{env,conv,margins}.txt"
