#!/bin/bash
# One timed pass of stages_run.sh under the exclusive quiet lock and the GPU
# lock, following .claude/skills/verify/SKILL.md.
# Usage: timed_pass.sh OUT_DIR PASS [MODE]   (MODE: profile, the default, or suite)
set -u
out=$1; pass=$2; mode=${3:-profile}
here=$(cd "$(dirname "$0")" && pwd)
wanted=/tmp/intellect-quiet.wanted
dead_timer_minutes=45
mine() { [ "$(cat "$wanted" 2>/dev/null)" = "$$" ]; }
trap 'mine && rm -f "$wanted"' EXIT
trap 'exit 1' INT TERM
until echo $$ > "$wanted.$$" && ln "$wanted.$$" "$wanted" 2>/dev/null; do
  rm -f "$wanted.$$"
  find "$wanted" -mmin +$dead_timer_minutes -delete 2>/dev/null
  sleep 10
done
rm -f "$wanted.$$"
flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock bash -c "
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
  '$here/stages_run.sh' $mode '$out' $pass"
