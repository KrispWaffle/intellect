#!/bin/bash
# Profiles or emits each program under each experiment variant.
# Usage: stages_run.sh emit|profile|suite OUT_DIR [PASS]   (repository root, Release
# build with experiment.patch applied). profile forces CUDA stage timing, so
# every Program stage gets a GPU-time row; PASS rotates the variant order
# (VARIANTS, by default main fmax constmul recipmul divmul; experiment.patch
# says what each does; normrecip is the norms' reciprocal in src/frontend/nn.cpp).
# suite runs only the suite programs, as users run them (no stage timing),
# and keeps their result lines, on DEVICE (default cuda). ONLY, a list of
# program names, limits the run to those programs. The caller holds the
# locks.
set -u
failed=0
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
read -r -a variants <<< "${VARIANTS:-main fmax constmul recipmul divmul}"
for entry in "${programs[@]}"; do
  name=${entry%%|*}; args=${entry#*|}
  [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $name "* ]] && continue
  [ "$mode" = suite ] && [[ $name != suite_* ]] && continue
  for k in "${!variants[@]}"; do
    v=${variants[$(( (k + pass - 1) % ${#variants[@]} ))]}
    e=$v; [ "$v" = main ] && e=
    start=$(date +%s)
    if [ "$mode" = emit ]; then
      INTELLECT_EXPERIMENT=$e $I emit $args > "$out/$name.$v.emit" 2> "$out/$name.$v.err"
    elif [ "$mode" = suite ]; then
      INTELLECT_EXPERIMENT=$e $I ${args/--device cuda/--device ${DEVICE:-cuda}} > "$out/$name.$v.pass$pass.out" 2>&1
    else
      INTELLECT_EXPERIMENT=$e INTELLECT_FORCE_STAGE_TIMING=1 $I --format csv profile $args \
        > "$out/$name.$v.pass$pass.csv" 2> "$out/$name.$v.pass$pass.err"
    fi
    status=$?
    [ $status -eq 0 ] || failed=1
    echo "$name $v pass $pass: exit $status $(( $(date +%s) - start )) s load $(cut -d' ' -f1-3 /proc/loadavg)"
  done
done
exit $failed
