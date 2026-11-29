#!/bin/bash
# Times reduce.cpp under two builds' CLIs, two passes alternating them shape
# by shape. Resumable: a line already in the results file is not run again.
# Usage: run.sh BEFORE_INTELLECT AFTER_INTELLECT RESULTS
set -u
BEFORE=$(realpath "${1:?usage: run.sh BEFORE_INTELLECT AFTER_INTELLECT RESULTS}")
AFTER=$(realpath "${2:?usage: run.sh BEFORE_INTELLECT AFTER_INTELLECT RESULTS}")
OUT=$(realpath "${3:?usage: run.sh BEFORE_INTELLECT AFTER_INTELLECT RESULTS}")
cd "$(dirname "$0")"
rounds=200
dead_timer_minutes=45
wanted=/tmp/intellect-quiet.wanted
release_wanted() { [ "$(cat "$wanted" 2>/dev/null)" = "$$" ] && rm -f "$wanted"; }
trap release_wanted EXIT
trap 'exit 1' INT TERM
until echo $$ > "$wanted.$$" && ln "$wanted.$$" "$wanted" 2>/dev/null; do
  rm -f "$wanted.$$"
  if [ -z "$(find "$wanted" -mmin -$dead_timer_minutes 2>/dev/null)" ]; then
    echo "$(date +%T) removing a timer request older than $dead_timer_minutes minutes: $(cat "$wanted" 2>/dev/null)"
    rm -f "$wanted"
  else
    echo "$(date +%T) waiting for timer $(cat "$wanted" 2>/dev/null) to finish"
    sleep 30
  fi
done
rm -f "$wanted.$$"
[ -s "$OUT" ] || { uptime; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > "$OUT"
LOG=$(mktemp)
failed=0
for pass in 1 2; do
  for shape in "1 64" "256 4096" "1024 1024" "1 1048576"; do
    for kind in min max; do
      for side in before after; do
        key="pass $pass $side $kind $shape"
        grep -q "^$key:" "$OUT" && continue
        bin=$BEFORE; [ $side = after ] && bin=$AFTER
        echo "$(date +%T) waiting for the quiet and GPU locks: $key"
        timeout 600 flock -x /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock sh -c '
          echo "gpu $(nvidia-smi --query-gpu=utilization.gpu,clocks.sm,pstate --format=csv,noheader)," \
            "apps [$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | tr "\n" " ")]"
          exec "$@"' sh "$bin" reduce.cpp $kind $shape $rounds > "$LOG" 2>&1
        status=$?
        result=$(grep "^$kind \[" "$LOG")
        if [ $status = 0 ] && [ -n "$result" ]; then
          echo "$key: $result | $(head -1 "$LOG")" >> "$OUT"
        else
          echo "$key failed with $status: $(grep -v Warning "$LOG" | tail -3 | tr '\n' ' ')"
          failed=1
        fi
      done
    done
  done
done
uptime >> "$OUT"
rm -f "$LOG"
exit $failed
