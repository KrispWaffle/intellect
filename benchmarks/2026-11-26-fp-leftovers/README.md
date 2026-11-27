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
  the cheapest division the hardware has (below) makes a real stage at least
  5% faster in both passes on both GPUs; a realistic reciprocal scheme can only
  gain less.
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
  lowers to, occur 0 times. Only `kernel_analysis --case
  attention_exp_log_softmax` writes `exp(log_softmax(x))`, on purpose: it
  times the formulation `nn::softmax` replaced in the transformer example.
  `cumsum` adds `+0` on purpose, so a `x + (+0) -> x` rule would break its
  documented `cumsum([-0]) == +0`. So no rewrite is added (the card's bar).
- **`cumsum` is called by no program.** Only tests call it (`grep -rn cumsum
  examples benchmarks/suite` finds nothing), so its 1 to 9 us extra on small
  CUDA rows, measured in PR #213, costs no real program anything.
- **Constant divisors that are not powers of two are rare.** As graph
  divisions: the suite's `attention-1024x8` divides 8.4M scores by
  `sqrt(128)`, and `spiral` divides 4 scalars. The other constant division is
  inside `mean`: SmolLM2's 960-wide RMS norm divides each row's sum by 960.
- **Divisions by a broadcast value are everywhere**: softmax rows divide by
  their sum and norms by `sqrt(variance + eps)`, in every model.
- **Min and max reductions** appear in every softmax, `layer_norm` (its shift
  by the row's maximum) and loss.

`census.md` has every count.

## What the CUDA items could gain

`experiment.patch` renders CUDA kernels in one of these ways when
`INTELLECT_EXPERIMENT` names it, and changes nothing otherwise:

| Variant | What changes |
|---|---|
| `fmax` | Every min/max, elementwise and in trees and row groups, is plain `fminf`/`fmaxf`, with no step index |
| `constmul` | A division by a constant that is not a power of two, `mean`'s included, multiplies by the constant's rounded reciprocal |
| `recipmul` | Every other division is `__fmul_rn(a, __frcp_rn(b))`; NVRTC hoists the reciprocal of a row's value out of the row loop |
| `divmul` | `constmul`, and every other division is `__fdividef`, one MUFU reciprocal and a multiply: the ceiling for any reciprocal scheme |
| `normrecip` | `nn::layer_norm` and `nn::rms_norm` multiply by `1 / sqrt(...)`, one division per row (`src/frontend/nn.cpp`) |

`stages_run.sh emit` prints every kernel under each variant, and
`affected.py` lists the stages whose source a variant changes. `profile`
forces CUDA stage timing (`INTELLECT_FORCE_STAGE_TIMING`), so every Program
stage gets a GPU-time row, on the transformer example (200 steps), the suite's
`training`, `llm` and `kernels` programs, and `kernel_analysis` at N = 1024
(norm, attention with 16 heads, loss); `stages_table.py` and `ka_table.py`
print the tables. `suite` runs the suite programs as users run them, with no
stage timing, for `suite_table.py`. Each pass runs every variant of a program
back to back, in an order that rotates between passes, under the exclusive
quiet lock and the GPU lock (`timed_pass.sh`). Release, at `e4c7480a`; the
RTX 5070 on this machine (driver 595, CUDA 12.8), and the RTX 3060 Ti on
user1pc (driver 575, CUDA 12.9) at `8415eb8b` (`stages-3060ti/`). A stage class
is an operation and shape, such as `mul_1x960`, one per norm of the SmolLM2
decode step; ratios are variant / main, summed over the class, and both
passes agree within 0.03 unless a range is given.

**Plain `fmaxf` trees are not adopted.** On the RTX 5070 no stage class of a
real program reaches 5%: the decode softmax `div_5x3x512` runs at 0.987 to
0.988 and
the training programs' `sub_16x32` (`layer_norm`'s shift by the row maximum)
at 0.98 to 1.02, so each program's stage time changes by -0.08% to +0.04%. On the RTX 3060 Ti the same classes run at 0.91 and 0.85
to 0.87, but they are 2% to 4% of a step, which gains 0.3% to 0.4%.
`kernel_analysis`'s synthetic rows gain more on both (the 1024-class loss row
group 0.875 and 0.879, attention's softmax 0.94 and 0.87). As users run the
suite on the RTX 5070, SmolLM2 decoding gains 0.3% to 0.4%. That does not pay
for the contract: `fmaxf(NaN, x)` is `x`, so `max`, `argmax`, `relu` and
`clamp` would drop a NaN where today they propagate it, hiding a diverging
loss the way `x * 0 -> 0` would.

**Constant reciprocals are not adopted.** `constmul` moves no stage class by
more than 2.4% on either GPU (`mul_1x960` 0.976 to 0.989 and 0.984 to 0.988),
and the suite's `attention-1024x8` runs at 0.993 to 0.998.

**A reciprocal per division gains on stages, and its ceiling is about 1% of
a decode step.**

| Stage class | RTX 5070 `recipmul` | RTX 5070 `divmul` | RTX 3060 Ti `recipmul` | RTX 3060 Ti `divmul` |
|---|---:|---:|---:|---:|
| `mul_1x960`, SmolLM2's RMS norm (8.1% / 7.3% of decode stage time) | 0.851 to 0.856 | 0.846 to 0.849 | 0.911 to 0.919 | 0.903 to 0.907 |
| `mul_1x2560`, SmolLM2's SiLU (2.8% / 2.3%) | 0.915 | 0.62 to 0.65 | 0.967 to 0.995 | 0.941 to 0.951 |
| `div_5x3x512`, decode softmax (3.3% / 3.8%) | 0.994 to 0.996 | 0.983 to 0.991 | 0.937 to 0.938 | 0.930 to 0.940 |
| `reduce_sum_2x16x1`, softmax backward sum (1.2%) | 0.78 to 0.88 | 0.46 to 0.52 | 0.52 to 0.55 | 0.50 to 0.53 |
| `div_16x32` and `div_16x1`, scalar divisions in training (1.2% to 1.5%) | 0.93 to 1.03 | 0.97 to 1.01 | 1.03 to 1.07 | 0.97 to 1.00 |
| all stages of the suite's LLM decoding | -1.42% to -1.46% | -2.27% to -2.37% | -0.85% to -0.96% | -1.04% to -1.13% |
| all stages of the transformer example | -0.30% to -0.32% | -0.75% to -0.87% | -0.44% to -0.49% | -1.08% to -1.12% |

As users run the suite on the RTX 5070 (`suite/`), `recipmul` makes SmolLM2
decoding 1.1% faster and `divmul` 1.3%, in both passes, against a noise band
of about 0.3% for that result; GPT-2 decoding stays within 0.2%, and the
training steps within their 3% to 5% noise. `recipmul` is not safe as a
compiler rule, though: for a subnormal `b`, `1 / b` overflows to infinity,
so `a * (1 / b)` is infinite where `a / b` is finite. A reciprocal is only safe
where the divisor's range is known.

**One reciprocal per norm row is not adopted either.** A norm's divisor is
`sqrt(var + eps)`: a positive one lies between the square roots of the
smallest positive float and `FLT_MAX`, so its reciprocal is always a normal
float, and PyTorch's own norms multiply by one. So this is the safe form:
`normrecip` makes `nn::layer_norm` and `nn::rms_norm` compute `1 / sqrt(...)`
once per row and multiply. The plans change, so `classes_table.py` compares
stage classes and totals; launches stay the same (420 in the transformer
example's step, 1,024 in the suite's decoding), with per-element divisions
turned into per-row ones and multiplies.

| | RTX 5070 | RTX 3060 Ti |
|---|---|---|
| all stages, suite LLM decoding | 0.989 to 0.990 | 0.992 to 0.998 |
| `mul_1x960`, SmolLM2's RMS norm | 0.850 to 0.854 | 0.932 to 0.934 |
| all stages, suite training | 0.988 to 0.993 | 0.996 to 1.002 |
| all stages, transformer example | 0.987 to 0.988 | 0.997 to 1.002 |
| SmolLM2-360M decoding, as users run the suite | 1.010 and 1.009 | 1.007 and 1.005 |
| GPT-2 decoding | 0.998 and 0.999 | 0.996 and 0.989 |
| transformer training step | 0.982 to 1.024, by run order (8 passes) | 1.013 and 1.009 slower |
| mnist training step | 0.950 to 1.035 | 1.009 and 1.028 slower |

(`stages-normrecip/`, `suite-normrecip/`, `suite-normrecip-training/`, and
`*-3060ti/` from user1pc at `bcd9c48e`.) On the RTX 5070 the six extra passes
of the training program alone show its step's change is run order:
`normrecip` reads 0.982, 0.983 and 0.996 of main where it runs second in its
pass and 1.023, 1.016 and 1.024 where it runs first. The change reaches every
backend. On this machine's CPU (`suite-normrecip-cpu/`) SmolLM2 decoding reads
0.997 of main, GPT-2 1.004 to 1.006 and the training steps 0.992 to 1.04; on
WebGPU (`suite-normrecip-webgpu/`) decoding swings from 0.92 to 1.04 with the
run order, inside the 186 to 201 tok/s SmolLM2's result has spread over main's
recorded runs here. On the i7-12700 (`suite-normrecip-cpu-12700/`) the passes
answer nothing: main's own mnist step read 0.41 ms in one pass and 0.82 ms in
the other (#192).

The RMS norm stage meets the bar on both GPUs (0.85 and 0.93), but the bar
was a condition, not a reason: the RTX 3060 Ti gains nothing on a whole step
and its training steps read 1% to 3% slower, and the RTX 5070 gains 1% of
SmolLM2 decoding and nothing for GPT-2. That does not pay for changing how
every backend's norms round.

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
| `c` | 27.7 s, 1,935 kernels | 25.7 s, 1,935 kernels | 535 |
| `llvm` | 10.5 s, 1,934 kernels | 10.2 s, 1,934 kernels | 534 |
| `asm-sysv` | 1.1 s, 1,236 kernels | 1.1 s, 1,236 kernels | 150 |

The differing kernels are the `Default` plans users run (split sums, lanes,
fused stages), and no other test compiles them for every numeric case; the
rest are byte-identical to the Baseline groups' and check the same bits
twice. Skipping those would save about 18 s of `schedule.c`, 7 s of
`schedule.llvm` and a second of `schedule.asm-sysv`, against code in the
generator to compare every case's two plans. The group keeps its cases.

## Rerunning

Apply `census.patch` or `experiment.patch` to main at `e4c7480a` (they touch
`src/compiler/graph.cpp`, and `src/backends/cuda/render.cpp`, `program.cpp`
and `src/frontend/nn.cpp`), build the `release` preset, and run from the
repository root:

```sh
B=benchmarks/2026-11-26-fp-leftovers
$B/census_run.sh OUT && python3 $B/census_table.py OUT      # census.patch
$B/stages_run.sh emit OUT && python3 $B/affected.py OUT > affected.txt
$B/timed_pass.sh stages 1 && $B/timed_pass.sh stages 2      # stage-timed passes
$B/timed_pass.sh suite 1 suite && $B/timed_pass.sh suite 2 suite
python3 $B/stages_table.py stages affected.txt; python3 $B/ka_table.py stages
python3 $B/suite_table.py suite
VARIANTS="main normrecip" ONLY="transformer suite_training suite_llm" $B/timed_pass.sh stages-normrecip 1
python3 $B/classes_table.py stages-normrecip normrecip
build/release/intellect $B/cumsum_scratch.cpp --cuda      # no patch needed
$B/schedule_group.sh schedule-group                         # debug preset, no patch
```
