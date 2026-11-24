#!/bin/sh
# Times first_call.cpp on every workload, ROUNDS rounds each, under the
# exclusive quiet lock, and writes first_call.csv and machine.txt here.
#   ./run_passes.sh INTELLECT ROUNDS
set -eu
here=$(cd "$(dirname "$0")" && pwd)
intellect=$1
rounds=$2
cache=$(mktemp -d)
wanted=/tmp/intellect-quiet.wanted
cleanup() {
  rm -rf "$cache"
  if [ "$(cat "$wanted" 2>/dev/null)" = "$$" ]; then rm -f "$wanted"; fi
}
trap cleanup EXIT
trap 'exit 1' INT TERM
while ! { echo $$ > "$wanted.$$" && ln "$wanted.$$" "$wanted" 2>/dev/null; }; do
  rm -f "$wanted.$$"
  find "$wanted" -mmin +45 -delete 2>/dev/null || true
  sleep 30
done
rm -f "$wanted.$$"
flock /tmp/intellect-quiet.lock sh -ec '
  {
    date -u +%Y-%m-%dT%H:%MZ
    grep -m1 "model name" /proc/cpuinfo
    nproc
    clang --version | head -1
    git -C "$1" rev-parse HEAD
    uptime
  } > "$1/machine.txt"
  echo workload,round,cache,total_ms,graph_ms,module_ms,render_ms,run_ms > "$1/first_call.csv"
  for w in mlp-forward attention-forward transformer-forward mlp-step transformer-step smollm2-forward; do
    "$2" "$1/first_call.cpp" "$w" "$3" "$4" >> "$1/first_call.csv"
  done
  uptime >> "$1/machine.txt"
' sh "$here" "$intellect" "$rounds" "$cache"
