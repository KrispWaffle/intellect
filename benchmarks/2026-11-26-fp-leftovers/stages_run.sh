#!/bin/bash
# Profiles or emits each program under each experiment variant.
# Usage: stages_run.sh emit|profile OUT_DIR [PASS]   (repository root, Release
# build with experiment.patch applied). profile forces CUDA stage timing, so
# every Program stage gets a GPU-time row; PASS rotates the variant order
# (main, fmax, constmul, recipmul, divmul; experiment.patch says what each does).
# The caller holds the locks.
set -u
mode=$1; out=$2; pass=${3:-1}
mkdir -p "$out"
I=build/release/intellect
programs=(
  "transformer|examples/training/transformer.cpp --cuda --steps 200"
  "suite_training|benchmarks/suite/training.cpp --device cuda"
  "suite_llm|benchmarks/suite/llm.cpp --device cuda"
  "suite_kernels|benchmarks/suite/kernels.cpp --device cuda"
  "ka_norm|examples/benchmarks/kernel_analysis.cpp --cuda --case norm --size 1024"
  "ka_attention|examples/benchmarks/kernel_analysis.cpp --cuda --case attention --size 1024 --heads 16"
  "ka_loss|examples/benchmarks/kernel_analysis.cpp --cuda --case loss --size 1024"
)
variants=(main fmax constmul recipmul divmul)
for entry in "${programs[@]}"; do
  name=${entry%%|*}; args=${entry#*|}
  [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $name "* ]] && continue
  for k in 0 1 2 3 4; do
    v=${variants[$(( (k + pass - 1) % 5 ))]}
    e=$v; [ "$v" = main ] && e=
    start=$(date +%s)
    if [ "$mode" = emit ]; then
      INTELLECT_EXPERIMENT=$e $I emit $args > "$out/$name.$v.emit" 2> "$out/$name.$v.err"
    else
      INTELLECT_EXPERIMENT=$e INTELLECT_FORCE_STAGE_TIMING=1 $I --format csv profile $args \
        > "$out/$name.$v.pass$pass.csv" 2> "$out/$name.$v.pass$pass.err"
    fi
    echo "$name $v pass $pass: exit $? $(( $(date +%s) - start )) s load $(cut -d' ' -f1-3 /proc/loadavg)"
  done
done
