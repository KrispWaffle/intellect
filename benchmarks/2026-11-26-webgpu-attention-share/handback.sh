#!/bin/bash
# handback.sh REPO MAIN BRANCH OUT: the RTX 3060 Ti half of this folder.
# Builds release `intellect`s in worktrees under OUT: MAIN as it is (kept from
# an earlier run when OUT/main has one), BRANCH with stage-times.patch
# (scalar), and BRANCH with stage-times.patch and vec4.patch (vec4). Then two
# passes, each holding the quiet lock exclusively and the GPU lock
# (locked.sh): kernels.sh, which runs attention.cpp's shapes stored, fused
# and fused with vec4 loads one shape at a time, and the suite's llm program
# on WebGPU for MAIN and for the branch (the scalar build; the patch does
# nothing without its environment variables). Writes OUT/kernels/ and
# OUT/suite-{main,top}-PASS.txt. Needs INTELLECT_DAWN exported; no model files.
set -e
REPO=$(realpath "$1") MAIN=$2 BRANCH=$3 OUT=$(realpath -m "$4")
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/kernels"
build() { # name commit patches...
  local name=$1 commit=$2; shift 2
  if [ ! -x "$OUT/$name/build/release/intellect" ]; then
    rm -rf "$OUT/$name"; git -C "$REPO" worktree prune
    git -C "$REPO" worktree add -q --detach "$OUT/$name" "$commit"
    for p in "$@"; do git -C "$OUT/$name" apply "$HERE/$p"; done
  fi
  (cd "$OUT/$name" && flock -s /tmp/intellect-quiet.lock cmake --preset release -DBUILD_TESTING=OFF \
     -DINTELLECT_ENABLE_CUDA=OFF > /dev/null &&
   flock -s /tmp/intellect-quiet.lock cmake --build --preset release --parallel 4 --target intellect > /dev/null)
}
rm -rf "$OUT/scalar" "$OUT/vec4" "$OUT/top"; git -C "$REPO" worktree prune
build main "$MAIN"; build scalar "$BRANCH" stage-times.patch; build vec4 "$BRANCH" stage-times.patch vec4.patch
for pass in 1 2; do
  "$HERE/locked.sh" "$HERE/kernels.sh" "$OUT/scalar/build/release/intellect" "$OUT/vec4/build/release/intellect" \
    "$OUT/kernels" $pass
  for side in main scalar; do
    "$HERE/locked.sh" bash -c "cd '$OUT/$side' && build/release/intellect benchmarks/suite/llm.cpp --device webgpu" \
      2>/dev/null | grep '^result' > "$OUT/suite-$side-$pass.txt"
  done
done
python3 "$HERE/compare.py" "$OUT/kernels"
head -50 "$OUT"/suite-*.txt
