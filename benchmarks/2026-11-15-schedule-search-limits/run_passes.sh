#!/bin/sh
# run_passes.sh: search_limits.cpp built against the intellect before #98
# (BEFORE, the path of its intellect command) and after it (AFTER), run twice
# on the CPU and twice on the GPU, before and after taking turns. Compiles the
# program once per build, each in a cache of its own, and runs those binaries
# every time. Each run holds /tmp/intellect-quiet.lock exclusively, so that
# nothing else on the machine builds, tests or measures while it runs; a GPU
# run also holds the GPU lock.
: "${BEFORE:?BEFORE names the intellect command built before #98}"
: "${AFTER:?AFTER names the intellect command built after #98}"
cd "$(dirname "$0")"
CACHE=$(mktemp -d) || exit 1
trap 'rm -rf "$CACHE"' EXIT
for build in before after; do
  [ $build = before ] && INTELLECT=$BEFORE || INTELLECT=$AFTER
  mkdir "$CACHE/$build"
  # Without an argument the program prints its usage; the call compiles it.
  "$INTELLECT" --cache-dir "$CACHE/$build" search_limits.cpp > compile.log 2>&1
  PROGRAM=$(echo "$CACHE/$build"/*/program)
  [ -x "$PROGRAM" ] || { cat compile.log; echo "expected one compiled program, found: $PROGRAM"; exit 1; }
  eval "PROGRAM_$build=\$PROGRAM"
done
rm -f compile.log
failed=0
for run in 1 2; do
  for device in cpu cuda; do
    for build in before after; do
      eval "PROGRAM=\$PROGRAM_$build"
      out="$build-$device-run$run"
      start=$(date +%s)
      if [ $device = cuda ]; then
        flock -x /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock \
          sh -c 'cut -d" " -f1-3 /proc/loadavg > "$1.load"; "$2" cuda > "$1.csv" 2> "$1.log"' _ "$out" "$PROGRAM"
      else
        flock -x /tmp/intellect-quiet.lock \
          sh -c 'cut -d" " -f1-3 /proc/loadavg > "$1.load"; "$2" cpu > "$1.csv" 2> "$1.log"' _ "$out" "$PROGRAM"
      fi
      status=$?
      [ $status -eq 0 ] || failed=1
      echo "$out: exit $status rows $(wc -l < "$out.csv") $(($(date +%s) - start)) s load before $(cat "$out.load") after $(cut -d' ' -f1-3 /proc/loadavg)" >> passes.log
      rm -f "$out.load"
      [ -s "$out.log" ] || rm -f "$out.log"
    done
  done
done
exit $failed
