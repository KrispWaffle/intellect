#!/bin/bash
# handback4.sh REPO MAIN HEAD OUT: builds release `intellect`s of MAIN and HEAD
# (about 60 MB each, tests and CUDA off) under OUT and runs llm_passes.sh on
# them into OUT/llm. Needs INTELLECT_DAWN exported and 1 GB free.
set -e
REPO=$(realpath "$1") MAIN=$2 HEAD=$3 OUT=$(realpath -m "$4") HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
for side in main head; do
  commit=$MAIN; [ $side = head ] && commit=$HEAD
  rm -rf "$OUT/$side"; git -C "$REPO" worktree prune
  git -C "$REPO" worktree add -q --detach "$OUT/$side" "$commit"
  (cd "$OUT/$side" && flock -s /tmp/intellect-quiet.lock cmake --preset release -DBUILD_TESTING=OFF \
     -DINTELLECT_ENABLE_CUDA=OFF > /dev/null &&
   flock -s /tmp/intellect-quiet.lock cmake --build --preset release --parallel 4 --target intellect > /dev/null)
done
"$HERE/llm_passes.sh" "$OUT/main" "$OUT/head" "$OUT/llm"
