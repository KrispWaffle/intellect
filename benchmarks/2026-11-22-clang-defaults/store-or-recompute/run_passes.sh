#!/bin/sh
# run_passes.sh OUT: the C rows of ../../2026-11-19-store-or-recompute's
# reread sweeps, the vector and the convolution layout under Default and
# Baseline, with this branch's clang JIT, into OUT/results-reread.txt and
# OUT/results-reread-conv.txt. Then: python3 analyze.py OUT/results-reread*.txt
#
# The cases, the 5 samples per row and reread.cpp are the original's, less
# the kinds that call a math function (silu, exp): they decide only the math
# function's cost, which the #168 thread re-measures on its own branch. An
# untimed pass of every case with 0 samples, under the shared quiet lock,
# goes first: it fills the JIT cache, so the timed hold compiles nothing, and
# stops the script if a Baseline pair gives different bits or a case fails.
# The timed pass then holds the quiet lock exclusively for all four sweeps,
# announced in /tmp/intellect-quiet.wanted as .claude/skills/verify/SKILL.md
# asks.
#
# INTELLECT names the CLI (default: the worktree's build/release-new).
# QUIET_LOCK=-s times under the shared lock without announcing, for a proof
# run only. KINDS, NS and KS override the vector sweep's lists, CONV_KINDS,
# CONV_NS, CONV_KS and JS the convolution sweep's.
#
# Hold estimate, inferred from the GCC sweeps' uptime stamps (32 to 46 s per
# sweep of all kinds, compiling included): about 2 minutes for the four.
OUT=${1:?usage: run_passes.sh OUT}
cd "$(dirname "$0")" || exit 1
export INTELLECT
INTELLECT=$(realpath "${INTELLECT:-../../../build/release-new/intellect}") || exit 1
QUIET_LOCK=${QUIET_LOCK:--x}
export KINDS="${KINDS:-scale relu mul fma div sqrt}" NS="${NS:-2 16 256 2048}" KS="${KS:-64 1024 8192}"
export CONV_KINDS="${CONV_KINDS:-scale mul div sqrt relu}" CONV_NS="${CONV_NS:-2 16 128}"
export CONV_KS="${CONV_KS:-64 320}" JS="${JS:-1024 4096}"
mkdir -p "$OUT" || exit 1
OUT=$(realpath "$OUT")
export CACHE
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
flock -s /tmp/intellect-quiet.lock "$INTELLECT" --cache-dir "$CACHE" reread.cpp c default mul 2 64 1 > /dev/null || exit 1
flock -s /tmp/intellect-quiet.lock timeout 1800 ./sweep.sh 0 "$OUT/check-reread.txt" "$OUT/check-reread-conv.txt" ||
  { echo "the untimed pass failed: see $OUT/check-reread*.txt"; exit 1; }

# Waits for another timer's request to go, deleting one older than 45 minutes,
# which a timer that died left behind, then makes this run's own.
claim() {
  until (set -C; : > /tmp/intellect-quiet.wanted) 2> /dev/null; do
    find /tmp/intellect-quiet.wanted -mmin +45 -delete 2> /dev/null
    sleep 30
  done
}
[ "$QUIET_LOCK" = -x ] && claim
(
  [ "$QUIET_LOCK" = -x ] && trap 'rm -f /tmp/intellect-quiet.wanted' EXIT
  trap 'exit 1' INT TERM
  flock "$QUIET_LOCK" /tmp/intellect-quiet.lock \
    timeout 600 ./sweep.sh 5 "$OUT/results-reread.txt" "$OUT/results-reread-conv.txt"
)
status=$?
echo "timed: exit $status rows $(cat "$OUT"/results-reread*.txt | grep -c ' fused ') lock $QUIET_LOCK $(date -u +%FT%TZ)" >> "$OUT/passes.log"
exit $status
