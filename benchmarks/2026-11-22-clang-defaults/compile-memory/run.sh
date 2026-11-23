#!/bin/sh
# run.sh [LAYERS]: compile_memory.cpp at LAYERS layers (default 96) inside a
# 20 GB memory scope without swap, holding the machine's quiet lock shared,
# so a runaway compile cannot take the machine's memory. The JIT's limit is
# raised to 19 GiB so the scope, not the limit, bounds a compile, and the log
# records clang's actual peaks. INTELLECT names the release build's intellect
# when it is not on PATH. Writes clang-LAYERS.log, run-LAYERS.out and
# summary-LAYERS.txt, which compares the largest file with this machine's
# default limit.
INTELLECT=${INTELLECT:-intellect}
case $INTELLECT in */*) INTELLECT=$(realpath "$INTELLECT") ;; esac
LAYERS=${1:-96}
cd "$(dirname "$0")" || exit 1
while [ -n "$(find /tmp/intellect-quiet.wanted -mmin -45 2> /dev/null)" ]; do sleep 30; done
log=clang-$LAYERS.log
: > "$log"
flock -s /tmp/intellect-quiet.lock systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 \
  /usr/bin/time -f 'whole run: %M KiB peak resident, %e s' \
  "$INTELLECT" compile_memory.cpp --layers "$LAYERS" --log "$log" --limit-gib 19 > "run-$LAYERS.out" 2>&1
status=$?
echo "exit $status" >> "run-$LAYERS.out"
# default_compile_memory_limit(): half of physical memory, at most 16 GiB.
limit=$(awk '/MemTotal/ { l = $2 / 2 / 1048576; print (l < 16 ? l : 16) }' /proc/meminfo)
python3 summarize.py "$log" "$limit" > "summary-$LAYERS.txt" || status=1
cat "summary-$LAYERS.txt"
exit $status
