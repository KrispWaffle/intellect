#!/bin/bash
# One timed pass of stages_run.sh profile under the exclusive quiet lock and
# the GPU lock, following .claude/skills/verify/SKILL.md.
# Usage: timed_pass.sh OUT_DIR PASS [MODE]   (MODE: profile, the default, or suite)
set -u
out=$1; pass=$2; mode=${3:-profile}
here=$(cd "$(dirname "$0")" && pwd)
while [ -e /tmp/intellect-quiet.wanted ] && find /tmp/intellect-quiet.wanted -mmin -45 | grep -q .; do sleep 10; done
rm -f /tmp/intellect-quiet.wanted
(
  set -C; : > /tmp/intellect-quiet.wanted || exit 1
  trap 'rm -f /tmp/intellect-quiet.wanted' EXIT
  trap 'exit 1' INT TERM
  flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock bash -c "
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
    nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
    '$here/stages_run.sh' $mode '$out' $pass"
)
