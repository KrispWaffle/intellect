# What the floating-point leftovers of #54 would gain

Card #54 listed optimizations that the floating-point exactness rules had
blocked. Five were left: a reciprocal multiply for divisions on CUDA, plain
`fmaxf` min/max trees on CUDA, five graph rewrites, the `schedule.` test group,
and a single-launch CUDA `cumsum`. Every gain on the card was a guess, so this
directory first counts where each would apply on real programs, then bounds
what the CUDA items could gain there.

## The bars, fixed before measuring

- **`fmaxf` trees** change documented behaviour (min/max propagate NaN and
  pick the right operand on signed-zero ties, `docs/operations.md`). They are
  adopted only if plain `fmaxf`/`fminf` makes a real stage at least 5% faster
  in both passes on both GPUs.
- **Reciprocal multiply** changes division's rounding. It is adopted only if
  a reciprocal scheme makes a real stage at least 5% faster in both passes on
  both GPUs. `__fdividef`, CUDA's approximate division, is measured beside it
  for comparison.
- **Graph rewrites** are added only if they fire on a real graph and remove
  measurable work.
- A variant that misses a bar on the RTX 5070 misses it, so it needs no run on
  the RTX 3060 Ti.

## Where each item applies

`census.patch` adds an `INTELLECT_CENSUS` switch to `src/compiler/graph.cpp`
that prints, after `optimize`, how often each pattern occurs in each graph
and how many elements it covers. `census_run.sh` runs every example under
`examples/training/` and `examples/basics/`, the suite programs, GPT-2
(`gpt2.cpp`, and `gpt2_chat.cpp` decoding) and SmolLM2-360M and -1.7B decoding
with it; `census/` holds the lines and `census.md` the table
(`census_table.py`). Each cell is firings/elements summed over the graphs the
program optimized.

Over 27 programs and 68 optimized graphs:

- **The rewrites never match.** `x * 0`, `x - x`, `x + 0` (either sign),
  `(x * c1) * c2` and `exp(a - log(b))`, which is what `exp(log_softmax(x))`
  lowers to, occur in none of these graphs. Outside them, only
  `kernel_analysis --case attention_exp_log_softmax` writes
  `exp(log_softmax(x))` (`grep -rn log_softmax examples benchmarks/suite`), on
  purpose: it times the formulation `nn::softmax` replaced in the transformer
  example. Inkling and Stable Diffusion's full pipeline were not run; the
  suite's `diffusion` program was.
  `cumsum` adds `+0` on purpose, so a `x + (+0) -> x` rule would break its
  documented `cumsum([-0]) == +0`. So no rewrite is added (the card's bar).
- **`cumsum` is called by no program.** Only tests call it (`grep -rn cumsum
  examples benchmarks/suite` finds nothing), so its 1 to 9 us extra on small
  CUDA rows, measured in PR #213, costs no real program anything.
- **Constant divisors that are not powers of two are rare.** As graph
  divisions: the suite's `attention-1024x8` divides 8.4M scores by
  `sqrt(128)`, and `spiral` divides 4 scalars. The census does not see the
  constant division inside `mean`, such as SmolLM2's 960-wide RMS norm
  dividing each row's sum by 960 or GPT-2's 768-wide layer norm by 768.
- **Divisions by a broadcast value are common**: in the surveyed language
  models softmax rows divide by their sum, `layer_norm` by
  `sqrt(variance + eps)` and `rms_norm` by `sqrt(mean(x^2) + eps)`. Some
  programs have none (mnist).
- **Min and max reductions** appear wherever softmax, `layer_norm` (its shift
  by the row's maximum) or cross-entropy does; some programs have none
  (linear regression).

`census.md` has every count.

## What the CUDA items could gain

`experiment.patch` renders CUDA kernels in one of these ways when
`INTELLECT_EXPERIMENT` names it, and changes nothing otherwise:

| Variant | What changes |
|---|---|
| `fmax` | Every min/max, elementwise and in trees and row groups, is plain `fminf`/`fmaxf`, with no step index |
| `constmul` | A division by a constant that is not a power of two, `mean`'s included, multiplies by the constant's rounded reciprocal |
| `recipmul` | Every division by a computed value is `__fmul_rn(a, __frcp_rn(b))`, written where the division was; whether NVRTC moves `__frcp_rn` of a row's value out of the row loop was not checked |
| `divmul` | `constmul`, and every division by a computed value is `__fdividef(a, b)`, CUDA's approximate division (within 2 ulp for divisors from `2^-126` to `2^126`) |
| `normrecip` | `nn::layer_norm` and `nn::rms_norm` multiply by `1 / sqrt(...)`, one division per row (`src/frontend/nn.cpp`) |

`stages_run.sh emit` prints every kernel under each variant, and
`affected.py` lists the stages whose source a variant changes. `profile`
forces CUDA stage timing (`INTELLECT_FORCE_STAGE_TIMING`), so every Program
stage gets a GPU-time row, on the transformer example (200 steps), the suite's
`training`, `llm` and `kernels` programs, and `kernel_analysis` at N = 1024
(norm, attention with 16 heads, loss). `suite` runs the suite programs as
users run them, with no stage timing. Each pass runs every variant of a
program back to back, in an order that rotates between passes, under the
exclusive quiet lock and the GPU lock (`timed_pass.sh`). Release builds of
`e4c7480a` with the patch applied: the RTX 5070 on anja (Ryzen 7 7800X3D,
driver 595, CUDA 12.8; built with GCC 15.2, native JIT clang 21), and the RTX
3060 Ti on user1pc (i7-12700, driver 575, CUDA 12.9; native JIT clang 18, host
compiler not recorded) at `6f81bf45` (`stages-3060ti/`,
`suite-3060ti/`).

`tables/` holds every table the scripts print from this data; the numbers
below are quoted from them. Ratios are variant / main. Three measures differ:

- a **stage class** is an operation and shape, such as `mul_1x960`, one
  stage per norm of the SmolLM2 decode step. In the variant tables its ratio
  sums the class's stages whose source the variant changes (a class can also
  hold stages it leaves alone); in the `normrecip` tables, whose plans differ,
  it sums the whole class. Either way it averages out the noise of single
  stages of a few microseconds;
- the **changed stages' contribution** is the change of the stages a variant
  rewrites, as a share of all stage time; the ratio of all stages' totals
  (also in the tables) carries, on top, the drift of the stages a variant
  leaves alone, up to 3% between programs of one pass;
- **as users run it** is the suite's own result, with no stage timing.

**Plain `fmaxf` trees are not adopted.** The bar is met: single real stages
run more than 5% faster on both GPUs, some to under half their time (the suite
training program's once-called `reduce_max_4x1` stage, 3.7 to 4.1 us, ran in
1.7 us on the RTX 5070), and some classes do too. On the RTX 5070 the
training programs' `reduce_max_2x16x1` class runs at 0.935 to 0.963; on the
RTX 3060 Ti `sub_16x32`
(`layer_norm`'s shift by the row maximum) runs at 0.829 to 0.857 and the
decode softmax `div_5x3x512` at 0.915 to 0.932. `kernel_analysis`'s
synthetic rows gain more (the 1024-class loss row group 0.875 and 0.879,
attention's softmax 0.936 to 0.945 and 0.864 to 0.869). But the stages it
changes are a few percent of a step: their contribution to each stage-timed
program's recorded stage time is -0.08% to +0.04% on the RTX 5070 and -0.26% to -0.45% on the
RTX 3060 Ti, and as users run the
suite SmolLM2 decoding reads 1.003 to 1.004 and 0.999 to 1.003. That does not
pay for the contract: `fmaxf(NaN, x)` is `x`, so `max`, `relu` and `clamp`
would drop a NaN where today they propagate it, hiding a diverging loss the
way `x * 0 -> 0` would, and `argmax` of `[1, NaN]` could return 0 where it
returns the NaN's index 1 today.

**Constant reciprocals are not adopted.** Among the timed Program stages,
`constmul` changes one class, SmolLM2's `mul_1x960`, which runs at 0.976 to 0.989 on the
RTX 5070 and 0.990 to 1.006 on the RTX 3060 Ti (single stages of it, a few
microseconds each, read from 0.762 to 1.228 across both GPUs); its
contribution is under 0.2%. It also changes kernels that run as one `Kernel`
with no stage rows: the suite's `attention-1024x8`, which divides by
`sqrt(128)`, reads 0.993 to 1.003, and GPT-2 decoding, whose layer norms
divide by 768, 0.995 to 1.001 as users run it.

**A reciprocal per division gains on stages and about 1% of a decode step.**

| Stage class | RTX 5070 `recipmul` | RTX 5070 `divmul` | RTX 3060 Ti `recipmul` | RTX 3060 Ti `divmul` |
|---|---:|---:|---:|---:|
| `mul_1x960`, SmolLM2's RMS norm (8.1% / 7.3% of the suite `llm` program's stage time) | 0.851 to 0.856 | 0.846 to 0.849 | 0.939 | 0.905 to 0.907 |
| `mul_1x2560`, SmolLM2's SiLU (2.8% to 2.9% / 2.2% to 2.3%) | 0.915 to 0.916 | 0.622 to 0.653 | 0.998 to 1.033 | 0.953 to 0.958 |
| `div_5x3x512`, decode softmax (3.3% / 3.8%) | 0.994 to 0.996 | 0.983 to 0.991 | 0.951 to 0.957 | 0.939 to 0.946 |
| `reduce_sum_2x16x1`, softmax backward sum (about 1.1%) | 0.784 to 0.903 | 0.457 to 0.537 | 0.523 to 0.553 | 0.518 to 0.528 |
| `div_16x32` and `div_16x1`, scalar divisions in training (1.2% to 1.5%) | 0.933 to 1.025 | 0.965 to 1.008 | 1.006 to 1.068 | 0.961 to 1.036 |
| changed stages' contribution, suite `llm` program's stages (note below) | -1.42% to -1.46% | -2.27% to -2.37% | -0.59% to -0.61% | -1.00% to -1.06% |
| changed stages' contribution, transformer example | -0.30% to -0.32% | -0.75% to -0.87% | -0.43% to -0.94% | -1.15% to -1.47% |
| SmolLM2 decoding as users run it | 1.011 | 1.013 | 1.008 to 1.016 | 1.013 to 1.020 |
| GPT-2 decoding as users run it | 0.998 to 1.001 | 1.000 to 1.002 | 0.995 to 1.003 | 0.996 to 1.001 |

The suite `llm` program's stage rows are SmolLM2's: the 678 stages of its
timed decode call and 111 of its correctness checks. GPT-2 runs as one
`Kernel` there, which has no stage rows, so its change shows only as users
run it. `divmul` also multiplies by constants' reciprocals, so its numbers are those
of both changes together. Main's own SmolLM2 results in `suite/` differ by
0.1% between the two passes (346.58 and 346.81 tok/s). The training steps cannot tell the variants apart: across all four
variants the mnist step reads 0.969 to 1.057 of main on the RTX 5070 and 0.883
to 1.165 on the RTX 3060 Ti, and the transformer step 0.972 to 1.004 and
0.992 to 1.018. `recipmul` is not safe as a compiler rule: below `2^-128`
the reciprocal of a subnormal overflows, so with `a = b = 2^-149`, `a / b` is
1 but `a * (1 / b)` is infinite. A reciprocal is only safe where the
divisor's range is known.

**One reciprocal per norm row is not adopted either.** A norm's divisor is
`sqrt(variance + eps)` for `layer_norm` and `sqrt(mean(x^2) + eps)` for
`rms_norm`, and a finite positive one lies between the square roots of
the smallest positive float and `FLT_MAX`, so its reciprocal is a normal
float; PyTorch's own norms multiply by one. So this is the safe form:
`normrecip` rewrites `nn::layer_norm` and `nn::rms_norm` to divide 1 by the
root, one reciprocal value per row in the graph, and multiply each element by
it. On CUDA a
row group computes that value in each thread before its column loop, so it is
one division per thread rather than per element, not one shared per block. The plans change, so `classes_table.py` compares
stage classes and totals; each plan keeps its number of stages (304 in the
transformer example's step, 678 in the suite's SmolLM2 decode call), with
per-element divisions turned into per-row ones and multiplies.

| | RTX 5070 | RTX 3060 Ti |
|---|---|---|
| all stages, suite `llm` program (SmolLM2) | 0.989 to 0.990 | 0.992 to 0.998 |
| `mul_1x960`, SmolLM2's RMS norm | 0.850 to 0.854 | 0.932 to 0.934 |
| all stages, suite training | 0.988 to 0.993 | 0.996 to 1.002 |
| all stages, transformer example | 0.987 to 0.988 | 0.997 to 1.002 |
| SmolLM2-360M decoding, as users run the suite | 1.009 to 1.010 | 1.005 to 1.007 |
| GPT-2 decoding | 0.998 to 0.999 | 0.989 to 0.996 |
| transformer training step | 0.982 to 1.024 (8 passes) | 1.009 to 1.013 |
| mnist training step | 0.950 to 1.035 | 1.009 to 1.028 |

(`stages-normrecip/`, `suite-normrecip/`, `suite-normrecip-training/`, and
`*-normrecip-3060ti/` from user1pc at `bcd9c48e`.) On the RTX 5070 six extra
passes of the training program alone follow the run order: `normrecip` reads
0.982, 0.983 and 0.996 of main where it runs second in its pass and 1.023,
1.016 and 1.024 where it runs first. The first two passes (1.013 running
second, 1.006 running first) do not follow it; over all eight the step reads
0.982 to 1.024. The change reaches every
backend. On anja's CPU (`suite-normrecip-cpu/`) SmolLM2 decoding reads 0.997
of main, GPT-2 1.004 to 1.006 and the training steps 0.992 to 1.042; on
WebGPU (`suite-normrecip-webgpu/`) SmolLM2 decoding reads 0.979 and 1.037 and
GPT-2 1.022 and 0.921, flipping with the run order, while main's own SmolLM2
result moved from 193 to 186 tok/s between the two passes. On the i7-12700 (`suite-normrecip-cpu-12700/`) the
passes answer nothing: main's own mnist step read 0.41 ms in one pass and
0.82 ms in the other (#192).

The RMS norm class meets the bar on both GPUs (0.85 and 0.93), but the bar
was a condition, not a reason: on the RTX 3060 Ti SmolLM2 decoding gains 0.5%
to 0.7%, within reach of noise, GPT-2 decoding reads 0.989 to 0.996 and the
training steps 1% to 3% slower, and the RTX 5070 gains 1% of SmolLM2 decoding
and nothing for GPT-2. That does not pay for changing how every backend's
norms round.

The trailing syntax errors in `stages/pass2.log` come from editing
`stages_run.sh` while that pass ran; they were printed after its last program
exited, and every run in it says `exit 0`.

## `cumsum`'s scratch

`cumsum_scratch.cpp` builds 64x256 to 1x50,000 scans and prints, for each, the
scratch bindings the generated kernel declares, the bytes a CUDA kernel holds
for them, and the intermediate bytes a Program's storage plan keeps
(`cumsum-scratch.csv`). The kernel declares `ceil(log2 n) - 1` input-sized
bindings (2.25 MiB at 64x1024), but a CUDA kernel's scratch sharing and a
Program's storage reuse hold two input-sized buffers at every size (0.5 MiB
at 64x1024), since each step reads only the step before it. A C, LLVM or
assembly kernel from `Kernel::compile` allocates every binding, as it does for
any kernel.

## The `schedule.` group

`schedule_group.sh` runs the Baseline kernel groups (`unit`, `c`, `llvm`,
`asm-sysv`, `asm-windows`) and the `schedule.` ones, which repeat every
numeric case under `Default`, in one debug `ctest` run, and compares their
generated kernels (`schedule-group/`):

| Group | Baseline | `schedule.` | `schedule.` kernels that differ |
|---|---:|---:|---:|
| `unit` | 50.3 s | 50.3 s | - |
| `c` | 27.7 s, 1,934 kernels | 25.7 s, 1,934 kernels | 534 |
| `llvm` | 10.5 s, 1,934 kernels | 10.2 s, 1,934 kernels | 534 |
| `asm-sysv` | 1.1 s, 1,236 kernels | 1.1 s, 1,236 kernels | 150 |

Of the 534 differing C kernels (and LLVM's), 184 are the group's forced-block
and forced-lane variants (`_b4`, `_b8`, `_l4`, `_l8`) and 350 the `Default`
plans users get (split sums, lanes, fused stages); no other test compiles the
`Default` plan of every numeric case each of C, LLVM and assembly supports
(assembly has no case that calls the math library), while the CUDA
and WebGPU tests compile theirs. The rest are byte-identical to the Baseline groups' and repeat the same
numeric checks on the same kernels. Each backend group compiles its kernels as one file, so this is an
estimate from their share of the files, not a timed skip: skipping them would
save roughly 19 s of `schedule.c`, 7 s of `schedule.llvm` and a second of
`schedule.asm-sysv`, against code in the generator to compare every case's
two plans. In the full suite on this branch (`a46d9bdf`, 181 tests, 956 s at
`--parallel 4`) the four `schedule.` groups that run here took 91 s of the
2,232 s of test time. The group keeps its cases.

## Rerunning

The scripts live only on this branch, and the patches apply to it as well as
to `e4c7480a`, since the branch changes no source. The census and the stage
runs need no model files except `census_run.sh`, which reads GPT-2 from
`~/models/gpt2` and SmolLM2 from `~/models/smollm2-360m` and
`~/models/smollm2-1.7b` (Hugging Face checkpoints with their tokenizer
files). WebGPU runs need Dawn: export `INTELLECT_DAWN` as the path of
`libwebgpu_dawn.so` (`python scripts/fetch_dawn.py --output build/dawn`
writes one). From the repository root of a checkout of this branch, with
`release` and `debug` builds configured with CUDA:

```sh
set -e
B=benchmarks/2026-11-26-fp-leftovers
export INTELLECT_DAWN=${INTELLECT_DAWN:-$PWD/build/dawn/libwebgpu_dawn.so}
git apply $B/census.patch
cmake --build --preset release
$B/census_run.sh OUT
python3 $B/census_table.py OUT
git apply -R $B/census.patch
git apply $B/experiment.patch
cmake --build --preset release
$B/stages_run.sh emit EMIT
python3 $B/affected.py EMIT > affected.txt
for p in 1 2; do $B/timed_pass.sh stages $p; done            # stage-timed, all variants
for p in 1 2; do $B/timed_pass.sh suite $p suite; done       # as users run the suite
python3 $B/stages_table.py stages affected.txt 0.005
python3 $B/ka_table.py stages
python3 $B/suite_table.py suite
N="main normrecip"   # each run below names its variants; the default is all five
for p in 1 2; do VARIANTS=$N ONLY="transformer suite_training suite_llm" $B/timed_pass.sh stages-normrecip $p; done
for p in 1 2; do VARIANTS=$N ONLY="suite_training suite_llm" $B/timed_pass.sh suite-normrecip $p suite; done
for p in 1 2 3 4 5 6; do VARIANTS=$N ONLY=suite_training $B/timed_pass.sh suite-normrecip-training $p suite; done
for d in cpu webgpu; do for p in 1 2; do VARIANTS=$N ONLY="suite_training suite_llm" DEVICE=$d \
  $B/timed_pass.sh suite-normrecip-$d $p suite; done; done
python3 $B/classes_table.py stages-normrecip normrecip 0.03
for d in suite-normrecip suite-normrecip-training suite-normrecip-cpu suite-normrecip-webgpu; do
  python3 $B/suite_table.py $d normrecip; done
git apply -R $B/experiment.patch
cmake --build --preset release
build/release/intellect $B/cumsum_scratch.cpp --cuda
cmake --build --preset debug
$B/schedule_group.sh schedule-group
```

Every script exits non-zero when a run in it failed, so `set -e` stops the
block there; each `pass*.log` line names a run's exit status. The
`suite-normrecip-cpu-12700/` numbers come from repeating the CPU loop on the
i7-12700 into that directory.
