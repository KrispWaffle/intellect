#!/bin/sh
# run_passes.sh: compile_search.cpp on the CPU with C and LLVM and on CUDA, for the training
# step and the inference program, two passes. Each pass runs every case four
# times, each in a process of its own: off in a fresh cache directory (cold),
# off again in it (warm: the JIT finds its modules), on in a fresh directory
# (first: it searches every kernel) and on again in it (later: every kernel
# is a cache hit). Each run holds /tmp/intellect-quiet.lock exclusively, and
# a CUDA run also the GPU lock. INTELLECT names the release build's intellect.
INTELLECT=${INTELLECT:-intellect}
cd "$(dirname "$0")"
WORK=$(mktemp -d) || exit 1
trap 'rm -rf "$WORK"' EXIT
"$INTELLECT" --cache-dir "$WORK/program" compile_search.cpp > compile.log 2>&1
PROGRAM=$(echo "$WORK/program"/*/program)
[ -x "$PROGRAM" ] || { cat compile.log; echo "expected one compiled program, found: $PROGRAM"; exit 1; }
rm -f compile.log
echo "pass,device,program,switch,run,compile_s,step_ms,searched,cache_hits,measured" > results.csv
failed=0
for pass in 1 2; do
  for device in cpu llvm cuda; do
    for program in train infer; do
      for run in off-cold off-warm on-first on-later; do
        switch=${run%%-*}
        dir="$WORK/$pass-$device-$program-$switch"
        [ $run = off-cold ] || [ $run = on-first ] && rm -rf "$dir"
        gpu=""; [ $device = cuda ] && gpu="flock /tmp/intellect-gpu.lock"
        row=$(flock -x /tmp/intellect-quiet.lock $gpu "$PROGRAM" $device $program $switch "$dir" 2>> errors.log)
        status=$?
        [ $status -eq 0 ] || failed=1
        echo "$pass,$row" | sed "s/,$switch,/,$switch,$run,/" >> results.csv
        echo "pass $pass $device $program $run: exit $status load $(cut -d' ' -f1-3 /proc/loadavg)" >> passes.log
      done
    done
  done
done
[ -s errors.log ] || rm -f errors.log
exit $failed
