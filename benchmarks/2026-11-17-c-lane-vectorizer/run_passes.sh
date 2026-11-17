#!/bin/sh
# run_passes.sh NAME...: one pass of lane_vectorizer.cpp per name over its
# matmul, sums and conv sets, written to NAME-SET.csv, with the load average
# after each pass in passes.log. COMPILERS is the comma-separated list of
# compilers to time (default /usr/bin/gcc), ARGS adds options such as
# "--control 1", and INTELLECT names the release build's intellect when it is
# not on PATH. Compiles the program once, so later edits to the source tree
# cannot change what is measured. Exits nonzero if a pass fails.
INTELLECT=${INTELLECT:-intellect}
cd "$(dirname "$0")"
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
"$INTELLECT" --cache-dir "$CACHE" lane_vectorizer.cpp --set none > compile.log 2>&1
PROGRAM=$(echo "$CACHE"/*/program)
[ -x "$PROGRAM" ] || { cat compile.log; echo "expected one compiled program, found: $PROGRAM"; exit 1; }
rm -f compile.log
failed=0
for name in "$@"; do
  for set in matmul sums conv; do
    timeout "${PASS_TIMEOUT:-60m}" "$PROGRAM" --set "$set" --compilers "${COMPILERS:-/usr/bin/gcc}" \
      --out "$name-$set.csv" $ARGS || failed=1
  done
  echo "$name: load $(cut -d' ' -f1-3 /proc/loadavg)" >> passes.log
done
exit $failed
