#!/usr/bin/env bash
# Reruns this folder's evidence from the repository root, under the locks:
#   flock -s /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock \
#       <this folder>/run.sh OUT
# It needs INTELLECT_DAWN, and build/debug and build/tsan (see the study) with
# intellect_webgpu_thread_tests built.
set -uo pipefail
out=${1:?output directory}
here=$(dirname "$0")
: "${INTELLECT_DAWN:?set INTELLECT_DAWN to libwebgpu_dawn.so}"
mkdir -p "$out"
clang++ -std=c++20 -O1 -I src "$here/lost_thread.cpp" -ldl -o "$out/lost_thread" || exit 1
clang++ -std=c++20 -O1 -I src "$here/adapters_race.cpp" -ldl -o "$out/adapters_race" || exit 1
clang++-21 -std=c++20 -g -fsanitize=thread -I src -I tests "$here/release_stress.cpp" \
    build/tsan/libintellect_core.a -ldl -o "$out/release_stress" || exit 1

exits() {
  local runs=$1
  shift
  for _ in $(seq "$runs"); do
    "$@" >/dev/null 2>&1
    echo "exit $?"
  done | sort | uniq -c
}

echo "lost_thread:"
"$out/lost_thread" 2>&1 | grep -v '^Warning'
echo "adapters_race, 8 threads, 50 processes:"
exits 50 "$out/adapters_race" 8
echo "adapters_race, 8 threads after a warm-up request, 50 processes:"
exits 50 "$out/adapters_race" 8 warm
echo "adapters_race, 1 thread, 50 processes:"
exits 50 "$out/adapters_race" 1
echo "webgpu.threads, 20 processes:"
exits 20 build/debug/tests/webgpu/intellect_webgpu_thread_tests --require

# ThreadSanitizer crashes in its own runtime on a thread NVIDIA's Vulkan
# driver starts, so the TSan runs use Mesa's CPU Vulkan driver.
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json
echo "webgpu.threads under TSan on lavapipe, 10 processes:"
exits 10 build/tsan/tests/webgpu/intellect_webgpu_thread_tests --require
echo "release_stress under TSan on lavapipe, 20 s:"
"$out/release_stress" 20 >"$out/release_stress.log" 2>&1
echo "exit $?, $(grep -c 'WARNING: ThreadSanitizer' "$out/release_stress.log") TSan warnings"
grep -v '^Warning' "$out/release_stress.log" | tail -1
