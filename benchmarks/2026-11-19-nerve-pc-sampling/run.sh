#!/bin/sh
# Builds and runs the PC-sampling permission probe against the release library,
# under the shared quiet and GPU locks. See README.md.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
build=${BUILD:-$root/build/release}
lib=$build/libintellect_core.a
out=${OUT:-$here/probe.txt}

[ -f "$lib" ] || { echo "no $lib; configure and build intellect_core first (README.md)"; exit 1; }

# The probe uses only Nerve's objects from the archive, which call the kernel
# module directly, so it links no CUDA library and needs no toolkit path.
probe=$(mktemp) report=$(mktemp)
trap 'rm -f "$probe" "$report"' EXIT
g++ -std=c++20 -O2 -DINTELLECT_ENABLE_CUDA=1 -DINTELLECT_ENABLE_NERVE=1 \
  -I"$root/src" -o "$probe" "$here/pc_sampling_probe.cpp" "$lib" -ldl -lpthread

flock -s /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock timeout 120 "$probe" > "$report"
cat "$report"
mv "$report" "$out"

# Optional: re-derive the struct layouts the probe asserts, from an
# open-gpu-kernel-modules checkout (set OGKM to its root).
if [ -n "${OGKM:-}" ]; then
  layouts=$(mktemp)
  gcc -include "$OGKM/src/common/sdk/nvidia/inc/nvtypes.h" \
    -I"$OGKM/src/common/inc" -I"$OGKM/kernel-open/nvidia-uvm" -I"$OGKM/kernel-open/common/inc" \
    -I"$OGKM/src/common/sdk/nvidia/inc" -I"$OGKM/src/nvidia/arch/nvalloc/unix/include" \
    -I"$OGKM/src/common/sdk/nvidia/inc/ctrl" -o "$layouts" "$here/layouts.c"
  "$layouts" | tee "$here/layouts.txt"
  rm -f "$layouts"
fi
