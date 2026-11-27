#!/bin/bash
# handback3.sh REPO HEAD OUT: the suite's llm program on WebGPU, main
# (OUT/main from handback.sh) against HEAD as it merges, neither with
# stage-times.patch. Builds OUT/head, then two passes, each holding the quiet
# lock exclusively and the GPU lock for both sides in turn. Writes
# OUT/llm-{main,head}-PASS.txt. Needs INTELLECT_DAWN exported.
set -e
REPO=$(realpath "$1") HEAD=$2 OUT=$(realpath "$3") HERE=$(cd "$(dirname "$0")" && pwd)
[ -x "$OUT/main/build/release/intellect" ] || { echo "no $OUT/main build" >&2; exit 1; }
rm -rf "$OUT/head"; git -C "$REPO" worktree prune
git -C "$REPO" worktree add -q --detach "$OUT/head" "$HEAD"
(cd "$OUT/head" && flock -s /tmp/intellect-quiet.lock cmake --preset release -DBUILD_TESTING=OFF \
   -DINTELLECT_ENABLE_CUDA=OFF > /dev/null &&
 flock -s /tmp/intellect-quiet.lock cmake --build --preset release --parallel 4 --target intellect > /dev/null)
for pass in 1 2; do
  "$HERE/locked.sh" bash -c "for side in main head; do (cd '$OUT'/\$side && build/release/intellect \
    benchmarks/suite/llm.cpp --device webgpu 2>/dev/null | grep '^result' > '$OUT'/llm-\$side-$pass.txt); done"
done
head "$OUT"/llm-*.txt
