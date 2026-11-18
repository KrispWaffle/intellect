#!/bin/sh
# run_passes.sh NAME...: one pass of gcc13_vrp.cpp per name, written to
# NAME.csv, with the load average after each pass in passes.log. COMPILERS is
# the comma-separated list of compilers to time (default /usr/bin/gcc), ARGS
# names the variant and other options, such as "--variant no-thread-jumps
# --control 1", INTELLECT names the release build's intellect when it is not
# on PATH, and PASS_TIMEOUT bounds each pass (default 30m). Exits nonzero if a
# pass fails.
INTELLECT=${INTELLECT:-intellect}
cd "$(dirname "$0")"
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
"$INTELLECT" --cache-dir "$CACHE" gcc13_vrp.cpp --variant nan-first --only none > compile.log 2>&1
PROGRAM=$(echo "$CACHE"/*/program)
[ -x "$PROGRAM" ] || { cat compile.log; echo "expected one compiled program, found: $PROGRAM"; exit 1; }
rm -f compile.log
failed=0
for name in "$@"; do
  timeout "${PASS_TIMEOUT:-30m}" "$PROGRAM" --compilers "${COMPILERS:-/usr/bin/gcc}" --out "$name.csv" $ARGS || failed=1
  echo "$name: load $(cut -d' ' -f1-3 /proc/loadavg)" >> passes.log
done
exit $failed
