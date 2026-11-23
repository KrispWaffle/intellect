#!/bin/bash
# Times Nerve's chains and step under each setting of knobs.py's environment,
# then runs the stale-read stress with Nerve's settings. Three passes, each
# under the exclusive quiet lock and the GPU lock.
#   run.sh <release build dir> <output dir> <setting>...
# A setting is one or more VAR=value words, such as "NERVE_TASK_CHASING=0".
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
barrier=$here/../2026-11-22-nerve-chain-barrier
launches=$here/../2026-11-22-nerve-launches-and-step
build=$(realpath "$1") out=$(realpath -m "$2")
shift 2
[ $# -gt 0 ] || { echo "usage: run.sh <release build dir> <output dir> <setting>..." >&2; exit 2; }
mkdir -p "$out"
flags="-O2 -std=c++20 -DINTELLECT_ENABLE_CUDA=1 -DINTELLECT_ENABLE_NERVE=1 -I/usr/local/cuda/include -I$root/src"
libs="$build/libintellect_core.a -L/usr/local/cuda/lib64 -ldl -lnvrtc -lcuda -lpthread"

python3 "$barrier/knobs.py" "$root/src/backends/nerve/jit.cpp" "$out/jit_knobs.cpp"
command=$(python3 -c '
import json, sys
for e in json.load(open(sys.argv[1] + "/compile_commands.json")):
    if e["file"].endswith("src/backends/nerve/jit.cpp"): print(e["command"].split(" -o ")[0])
' "$build")
$command -o "$out/jit_knobs.o" -c "$out/jit_knobs.cpp"
c++ $flags "$launches/bench.cpp" "$out/jit_knobs.o" $libs -o "$out/bench"
c++ $flags "$barrier/stress.cpp" "$out/jit_knobs.o" $libs -o "$out/stress"

wanted=/tmp/intellect-quiet.wanted
until (set -C; : > "$wanted") 2>/dev/null; do
  find "$wanted" -mmin +45 -delete 2>/dev/null
  sleep 0.2
done
trap 'rm -f "$wanted"' EXIT
trap 'exit 1' INT TERM

: > "$out/passes.txt"
for pass in 1 2 3; do
  flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock bash -c '
    set -eu
    bench=$1 pass=$2
    shift 2
    echo "start pass $pass $(date -Is) load $(cut -d" " -f1-3 /proc/loadavg)"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
    for setting in "$@"; do
      for c in "add 64" "mean 64"; do
        echo "pass $pass $setting chain $c"
        env $setting timeout 300 "$bench" chain $c "nerve, waits" "libcuda graph, waits"
      done
    done
    for setting in "$@"; do
      echo "pass $pass $setting step"
      env $setting timeout 300 "$bench" step
    done
    echo "end pass $pass $(date -Is) load $(cut -d" " -f1-3 /proc/loadavg)"
  ' run "$out/bench" $pass "$@" >> "$out/passes.txt" 2>&1
done

flock -s /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock bash -c '
  set -eu
  stress=$1
  check() {
    want=$1 what=$2
    shift 2
    echo "$what:"
    line=$(env "$@")
    echo "$line"
    found=$(echo "$line" | sed -n "s/.*: \([0-9]*\) stale reads.*/\1/p")
    [ -n "$found" ] || { echo "FAILED: no count"; exit 1; }
    if [ "$want" = none ] && [ "$found" != 0 ]; then echo "FAILED: stale reads"; exit 1; fi
    if [ "$want" = some ] && [ "$found" = 0 ]; then echo "FAILED: the control found none"; exit 1; fi
  }
  check none "Nerve as it is" timeout 1200 "$stress" 10000
  check some "no data cache invalidate at each launch (control)" NERVE_DATA_INVALIDATE=0 timeout 600 "$stress" 500
' run "$out/stress" | tee "$out/stress.txt"

python3 - "$out/passes.txt" "$@" <<'EOF'
import re, statistics, sys
text, settings = open(sys.argv[1]).read(), sys.argv[2:]
chain_paths, step_results = 2, 9
sections, name = {}, None
for line in text.splitlines():
    m = re.match(r"pass (\d) (.*)", line)
    if m:
        name = (m.group(1), m.group(2))
        sections[name] = []
        continue
    m = re.match(r"(.*?) +median +([0-9.]+)", line)
    if m and name:
        sections[name].append((m.group(1).strip(), float(m.group(2))))
expected = [(f"{s} chain {c}", chain_paths) for s in settings for c in ("add 64", "mean 64")]
expected += [(f"{s} step", step_results) for s in settings]
missing = []
for p in "123":
    for what, want in expected:
        got = len(sections.get((p, what), []))
        if got != want:
            missing.append(f"pass {p} {what}: {got} results")
if missing or "FAILED" in text:
    sys.exit("FAILED: " + "; ".join(missing or ["a run failed"]))
rows = {}
for (_, what), results in sections.items():
    for path, median in results:
        rows.setdefault((what, path), []).append(median)
for (what, path), values in rows.items():
    print(f"{what:55} {path:42} {statistics.median(values):8.2f}  ({', '.join(f'{v:.2f}' for v in values)})")
EOF
