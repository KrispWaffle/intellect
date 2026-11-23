# Partitions the planner does not pick, against Default

Card #166 asks whether the schedule search should also choose how a program
is partitioned into stages. Its first step measures the headroom before
anything is built: force partitions the planner does not pick, time them
against `Default`, and close the card if none beats `Default` by more than
the spread of two passes.

Some pass that test once, but none keeps its gain on the configurations main
is about to ship when timed again. On CUDA the variants that beat `Default`
in the two passes gained at most 0.1% when alternated with it. On C, with
clang `-march=native` (the JIT compiler #169 and #106 bring), one variant of
34 confirmed once, at +2.0%, and failed both repeats. The C gains under
today's GCC 15.2, up to 15%, come from GCC not vectorizing a fused matmul epilogue, not from the partition. Clang
vectorizes the fused stage, and there it is faster than the two stages it
replaces. Only clang 21 at today's flags, which main runs neither before nor
after #169, keeps a store threshold that gains 0.8 to 3.4% on inference and
loses on the training step. So partition and fusion stay fixed before the
search.

## The programs and the machine

The model is `benchmarks/2026-11-15-compile-search`'s transformer: context
64, width 128, 4 heads, 2 layers, vocabulary 64, as an Adam training step
(`Optimizer::compile`) and as an inference program (`jit()` of the logits).
`headroom.cpp` builds it and prints the median of 7 rounds of 50 steps
after 3 warm-up steps, and a check: the three warm-up steps' losses, or the
sum and sum of squares of the logits.

Ryzen 7 7800X3D (16 threads, all used), RTX 5070 with driver 595.99, Linux.
Main at 2390260 (the code of 5f59644) with `knobs.patch`, Release preset, no
compile search. The JIT compiled the C stages with three compilers, each a
directory here: GCC 15.2.0, clang 21.1.8, and clang 21.1.8 with
`-march=native` through `clang-native.sh`. CUDA stages go through NVRTC from
CUDA 12.8 and do not depend on the C compiler.

`Default` today, from the partition log:

| Program | C stages | CUDA stages |
| --- | ---: | ---: |
| Training step | 333 | 301 |
| Inference | 93 | 41 |

## How a partition is forced

`knobs.patch` adds environment variables to `src/compiler/schedule.cpp`, read
once per process. With none set, the plans are main's.

- `INTELLECT_STORE_SAVING=<n>` replaces the 4 in the store rule's
  `(r - 1) * c >= 4` (`docs/performance.md`, "Stored and recomputed values").
  `never` stores no value for being read more than once.
- `INTELLECT_FUSE_OFF=<kinds>` turns off matmul epilogues, reduction
  epilogues, reduction prologues, matmul operand views or CUDA row groups
  (`matmul-epilogue`, `reduction-epilogue`, `prologue`, `view`, `row`).
- `INTELLECT_RECOMPUTE=<ids>` evaluates the stored values with those IOp ids
  in their readers, `INTELLECT_STORE=<ids>` stores values that several stages
  evaluate, and `INTELLECT_UNFUSE=<ids>` splits the epilogues whose value,
  the prologues whose reduction and the views whose operand has those ids.
  These are the single moves a partition search would take: merge a stage
  into its readers, split a stage off. A CUDA row group is named by its
  reductions, and `INTELLECT_UNFUSE` takes those reductions out of row
  grouping across the plan, so it can change more than one group.
- `INTELLECT_PARTITION_LOG=<file>` appends each program's stages and the
  items the three variables above can name.

The knobs act inside the planner, so the checks of `validate_plan` run on
every forced plan.

`sweep.py plan` runs `Default` with the log, then the global variants (the
thresholds 0, 1, 2, 8, 16, 64 and `never`, each kind of fusion off, and all
of them off; `row` exists only on CUDA) and one variant per logged item. That
makes 213 variants of the C training step, 94 of C inference, 192 of the
CUDA training step and 57 of CUDA inference. The timed passes keep the ones
whose stages differ from `Default`'s: 127, 58, 112 and 34. Every variant's
check matched `Default`'s: the losses within 1e-4 of their value, the logits'
sum within 1e-3 and their sum of squares within 1e-4 of its value. The plan
pass checks every C and CUDA inference variant. On the CUDA training step it
checks `Default` and 69 variants and only compiles the rest, and the timed passes check
every variant they run; the 36 compiled variants that leave the plan
unchanged never ran.

`sweep.py time` runs each kept variant once per pass, two passes, each in a
process of its own, in holds of the exclusive quiet lock (and the GPU lock on
CUDA) of at most 8 minutes, with `Default` every 15 variants. A pass's
`Default` time is the median of its `Default` runs, and a configuration's
spread is the difference between its two passes. `analyze.py` counts a
variant as beating `Default` when the mean of its passes is below
`Default`'s by more than the larger spread.

With up to 127 variants and one run each per pass, some pass that test by
chance. So `sweep.py confirm` times each of them again, alternating with
`Default` 10 times in one hold. A variant is confirmed when it is faster in
at least 9 of the 10 rounds and its median gain exceeds `Default`'s spread.
A variant no faster than `Default` passes the 9 of 10 test with
probability 11/1024, if the rounds are independent. The clang runs confirmed
5 of 53 candidates, so each of those 5 was confirmed twice more. The GCC
gains were not, being 2.6 to 15% with their cause measured below.

## Results

Milliseconds per step; `Default` gives both passes. "Confirmed" lists every
variant confirmed at least once, with each confirmation's gain and rounds
faster.

| Configuration | Program | Default | Forced stages | Confirmed |
| --- | --- | --- | --- | --- |
| C, GCC 15.2 | inference | 0.884 / 0.871 | 79 to 107 | all matmul epilogues split +14.7% (10/10), every fusion off +12.5% (10/10), the two FFN relu epilogues split +9.2% and +10.1% (10/10) |
| C, GCC 15.2 | training | 2.618 / 2.625 | 297 to 382 | thresholds 8, 16, 64 +5.8 to +6.2% (10/10, threshold 8 twice), `never` +3.0% (10/10), one FFN relu mask split +2.6% (10/10), both split +5.1% (10/10) |
| C, clang 21 | inference | 0.633 / 0.640 | 79 to 107 | threshold 8 +3.0% (10/10), then +0.8% (6/10), +0.3% (5/10) and -1.8% (4/10); threshold 64 +3.4% (9/10), +0.8% (6/10), +2.2% (9/10); one reduction epilogue split +1.6% (9/10), then +0.8% and +0.3% (6/10) |
| C, clang 21 | training | 2.413 / 2.405 | 297 to 382 | one recompute +0.6% (9/10), then +0.7% and +0.8% (8/10) |
| C, clang 21 `-march=native` | inference | 0.545 / 0.570 | 79 to 107 | none |
| C, clang 21 `-march=native` | training | 2.105 / 2.096 | 297 to 382 | one recompute +2.0% (9/10), then +0.9% and +0.2% (6/10) |
| CUDA | inference | 0.1224 / 0.1224 | 41 to 93 | none; no variant beat Default in the passes |
| CUDA | training | 1.753 / 1.754 | 294 to 372 | none; the six that beat Default in the passes gained -0.1 to +0.1% (2/10 to 8/10) |

Each `analysis.txt` lists the variants with the largest gains and losses in
the passes, every timed global variant, and every confirmation; `times.csv` has
every pass.

What the rows say:

- **No partition takes many stages away.** The fewest stages any variant
  reached is 297 of 333 on C and 294 of 301 on CUDA, by recomputing values
  the store rule stores. Matmuls, reductions and their operands need
  their stages. Over all variants, the fitted slope of step time is 0.7 to
  1.9 us per added stage on the training steps.
- **GCC 15.2's gains are one compiler defect.** At the JIT's `-O2`, GCC does
  not vectorize a CPU matmul output block whose stage also evaluates an
  epilogue. `vectorize.sh` counts 64 scalar multiplies and 298 stack accesses
  in the fused FFN stage, against 16 packed multiplies and 28 stack accesses
  split; `-march=native` does not change it. In `epilogue.cpp`,
  `relu(matmul(x, w) + b)` at 64x128x512 takes 133 us fused and 53 us split
  with GCC (868 against 188 us on one thread). Clang vectorizes both, and the
  fused stage wins with all threads: 42 against 60 us, and 31 against 40 us
  with `-march=native`, where one thread ties at 115 against 114 us
  (`reference/epilogue.txt`, `reference/vectorize.txt`).
  The thresholds that gain 6% on the GCC training step also split the two
  FFN relu-mask epilogues, because the values they recompute end those
  epilogues. Splitting just those two epilogues gains 5.1%, timed in the
  same session as threshold 8's 6.2%, so most of the thresholds' gain is
  the split. Clang is the only JIT compiler after #169.
- **Under clang at today's flags, the gains left are store decisions of 0.3
  to 3.4% that repeat badly.** Threshold 8 on inference recomputes the five
  LayerNorms' `x - mean`, which sit at the rule's threshold: the plan stores
  them at 4 and recomputes them at 5. Its four confirmations gained 3.0%,
  0.8%, 0.3% and -1.8%, and the same threshold loses 1.3% on the training
  step.
  Threshold 64 confirmed in two of three blocks. One recompute on the
  training step gains a steady 0.6 to 0.8% and misses the 9 of 10 bar twice.
  With `-march=native` none of them beats `Default` in the passes.
- **CUDA's step is bound by transfers, not stages.** CUPTI
  (`cupti_kernels.c`) shows the training step's 301 kernels running back to
  back in 0.54 ms, with 0.44 ms of kernel time (mean 1.45 us, median 0.97
  us) and a median gap of 0.26 us between kernels. The GPU then idles 1.30
  ms until the next call. `intellect profile` gives the executor 0.46 ms of
  the call's 1.74 ms. The other 1.28 ms is outside the executor: the uploads
  and downloads around it and the call's host work. CUDA graph replay saves
  0.044 ms. The inference program is bound by GPU
  time, 0.100 ms of kernels in a 0.122 ms call.

## The write-up's inference, measured

`benchmarks/2026-11-15-compile-search` inferred, without measuring, that the
C and CUDA steps run their kernels in under 25 us each and spend most of that
in dispatch and launch. Both halves are measured here (`reference/`). The
first holds for nearly every stage. The second is false on CUDA. On C the
profiles cannot isolate dispatch: 186 stages run slower with threads than
alone, and the rest run faster.

- C, training step, GCC 15.2: 313 of the 333 stages average under 25 us, and
  they hold 1.57 ms of the stages' 2.48 ms. The median stage takes 3.3 us.
  The stages, timed with the worker pool's dispatch inside them, account for
  all but 0.05 ms of the executor's 2.53 ms. On one thread the step takes
  8.49 ms instead of 2.62 ms, a net speedup of 3.2 from threads.
  `reference/dispatch-cpu-train.txt` groups the stages by their one-thread
  time over their threaded time. 186 stages run slower with threads, 512 us
  against 259 us alone, a net slowdown of 0.25 ms. 28 stages, 43% of the
  threaded time, run 5.6 times faster. The profiles time whole stages, so
  they cannot isolate dispatch from work. Over the forced partitions, the
  fitted slope of step time against stage count is 1.1 to 1.9 us per stage
  on the C training step.
- CUDA, training step: every kernel is under 25 us, and the longest averages
  10.1 us. Launch costs little inside the step, since the kernels run back
  to back. 1.28 ms of the 1.74 ms step is outside the executor, in transfers
  and host work, which no schedule or partition changes.

## Files

| File | Holds |
| --- | --- |
| `headroom.cpp` | the two programs, timed under the partition the environment forces |
| `knobs.patch` | the environment variables above, against 2390260 |
| `sweep.py`, `analyze.py` | the plan, timed passes, confirmations and reference runs, and their summary |
| `gcc-15.2/`, `clang-21/`, `clang-21-native/`, `cuda/` | each configuration's variants (`plan-*.csv`), passes (`times.csv`), confirmations (`confirm.csv`) and `analysis.txt` |
| `reference/` | `Default` on one thread and with CUDA graphs (`refs.csv`), `intellect profile` of each program (on C also on one thread), each C stage against its one-thread time (`dispatch-cpu-*.txt`), CUPTI kernel times and the timeline of a CUDA call, `epilogue.txt`, `vectorize.txt` |
| `epilogue.cpp`, `vectorize.sh` | the fused FFN epilogue alone, timed and counted |
| `cupti_kernels.c` | a CUPTI library the CUDA driver loads through `CUDA_INJECTION64_PATH` |
| `clang-native.sh` | the JIT compiler of `clang-21-native/` |

## Run it again

Build a Release `intellect` with the patch, and compile the program once:

```sh
git apply benchmarks/2026-11-22-partition-headroom/knobs.patch
cmake --preset release -DINTELLECT_ENABLE_CUDA=ON
cmake --build --preset release --target intellect
cd benchmarks/2026-11-22-partition-headroom
WORK=$(mktemp -d)
../../build/release/intellect --cache-dir "$WORK/program" headroom.cpp cpu infer "$WORK/m"
P=$(echo "$WORK"/program/*/program)
```

Give each configuration a work directory of its own, `W`, and set
`HEADROOM_CC` for it: unset for GCC, `/usr/bin/clang`, or
`$PWD/clang-native.sh`. Then run, for each program:

```sh
W="$WORK/gcc"
python3 sweep.py plan "$P" "$W" cpu infer
for pass in 1 2; do python3 sweep.py time "$P" "$W" cpu infer $pass; done
python3 analyze.py "$W"
python3 sweep.py confirm "$P" "$W" cpu infer off-matmul-epilogue saving-8
```

`analyze.py` ends each program's summary with a `beats:` line, the variants
to name to `confirm`. A variant named twice is confirmed twice, which is how
each variant that clang confirmed once was confirmed again; clang's
threshold 8 on inference was confirmed a fourth time. The training
step takes `train` in place of `infer`, and CUDA takes `cuda` in place of
`cpu`. `python3 sweep.py plan "$P" "$W" cuda train plan-only` compiles the
CUDA training step's variants without running them. A plan pass stopped
partway starts again where it stopped; a timed pass does not.

To take `Default` apart as `reference/` does, build the CUPTI library in
this directory with the command in `cupti_kernels.c`, then run, with
absolute paths:

```sh
python3 sweep.py refs "$P" "$WORK/reference" "$PWD/../../build/release/intellect" "$PWD/libcupti_kernels.so"
```
