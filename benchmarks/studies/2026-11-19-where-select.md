# WHERE-heavy kernels before and after the select arm rewrite

Card #161's first item changes how the C and CUDA renderers write a select.
As first written (B below), an ADD, SUB, MUL or DIV that only the next WHERE
read was written inside that select's arm, `cond ? __fadd_rn(a, b) : a`,
instead of as its own statement, so nvcc loads the arm's operands only where
the select takes them. The RTX 5070 found two CUDA kernels slower with it, so
the rule that merges is narrower: only a select in a loop of the stage's body
whose other arm is one of the value's operands, `c ? f(e, v) : e`, as a
scatter's walk updates an element at each id position (see
[The narrowed rule](#the-narrowed-rule)). LLVM IR is unchanged. This directory
checks that every backend gives the same bits as before and that no kernel got
slower. The kernels are the 16 graphs that [KERNELS.md](https://github.com/KrispWaffle/intellect/blob/bench-archive-2026-11/benchmarks/2026-11-19-where-select/KERNELS.md) fixed
before any timing.

A is `main` at `31d045b` and B is this branch's renderer commit as first
written, with the card's verifier fix below it. Both were run on an Intel Core
i7-12700 with an RTX 3060 Ti (driver 575.57.08, CUDA 12.9 NVRTC) on Linux 6.8.
Each side used a release build of its own tree with CUDA on, GCC 13.3 for the
host program and the C JIT, and clang 18.1.3 for the LLVM JIT.

`where_select.cpp` builds each graph once and compiles it for C, LLVM and CUDA
with `ScheduleMode::Default`. It also compiles each graph for Nerve, which
gives hashes only. pow_grad and maximum_grad each have two gradients. They
compile as two kernels and run one after the other, and a row's hashes and
time cover both. For each kernel and backend the program prints:

- An FNV-1a hash of the generated source of all stages. A and B differ
  exactly where the rewrite changed the text.
- A hash of the output bits. The inputs follow a fixed formula: values in
  ±2.52 in steps of 1/397, so +0, ±1 and ties occur, with -0 at every 4099th
  element and a quiet NaN at every 65521st. The logits of `bce_logits` hold no
  NaN, since its mean would be NaN. Ids and labels are integers.
- The median of 9 samples. Each sample is one batch of calls lasting about
  20 ms, and all kernels and backends take turns in a rotating order. CUDA
  batches are `run_batched_into`, timed between two GPU events. C and LLVM
  batches are `run_into` loops timed with `steady_clock`. `set_cpu_threads(1)`
  runs every C stage on the calling thread, as LLVM always does, so the C and
  LLVM times measure the generated code and not the thread pool.

Every timed output is poisoned. Before every batch the host buffer holds the
signaling NaN `0xffa5a5a5`. On CUDA `cuda_detail::OutputFill` also fills the
device output with the signaling NaN `0x7fa5a5a5` before the launches,
outside the timed events. A first output that still holds either pattern
fails. Every batch's output must equal that kernel's first output bit for
bit, or the program stops. Nerve's hash comes from two runs on device buffers
whose output is uploaded holding a different bit pattern each time, and the two must
agree bit for bit (`nerve_poisoned.hpp`).

The timings below were recorded while the program filled the CUDA output
through the runtime's test hook (`cuda_detail::test::poison_device_memory`,
`0xde` bytes); it now uses `OutputFill`, which main also has, so it compiles
on both sides, and its untimed pass with main's CLI (`31d045b`) and the
card's final stack still prints the committed CSVs' source and output
hashes for every kernel and backend.

`--reject C|LLVM|CUDA` times sigmoid with the kernel of `sigmoid(-x)` in its
place, so the check after its first timed batch must fail. Both sides refused
it on all three backends (`reject-A.log`, `reject-B.log`):

```text
where_select: sigmoid on C: a timed batch's output differs from its first output
where_select: sigmoid on LLVM: a timed batch's output differs from its first output
where_select: sigmoid on CUDA: a timed batch's output differs from its first output
```

`run_passes.sh` runs the whole procedure. It compiles the program with each
CLI and runs the rejection checks. It then runs one untimed pass per side
(`warm-A.csv`, `warm-B.csv`), which fills the C and LLVM module cache, the
PTX cache and the CUDA driver's cache. After that it times the passes A1, B1,
A2 and B2, two per side, a number fixed beforehand. A pass starts only after
three checks 30 s apart find the machine quiet: no compiler, CMake, CTest or
NVCC process, no GPU compute process, and a 1-minute load below 2.5. Each pass
holds `/tmp/intellect-quiet.lock` and `/tmp/intellect-gpu.lock` and is limited
to 10 minutes. After 30 minutes of waiting the script touches
`/tmp/intellect-quiet.wanted`, and it removes the file once timing ends. Every
run that compiles generated code runs in a `systemd-run --user --scope -p
MemoryMax=16G` scope. A1 waited 35 minutes for a quiet window
(`passes.log`).

`run_passes.sh` changed after these runs (#172). A run stopped by INT or TERM
during the quiet wait left its watchdog alive, and the watchdog created
`/tmp/intellect-quiet.wanted` 30 minutes later with nothing left to remove it.
Every pass also left the watchdog's `sleep 1800` behind. The exit trap now
stops the watchdog and waits for it, the watchdog kills its own sleep, and it
creates the request only when no other timer's exists, with the script's PID in
it, which the exit trap checks before it removes the file. The recorded numbers
came from the old script. The code that times a pass is unchanged.

| File | Holds |
|---|---|
| `KERNELS.md` | the kernel set, fixed before timing |
| `where_select.cpp` | the program |
| `nerve_poisoned.hpp` | Nerve's two runs into different poisons, also used by `corpus/run_dump.cpp` |
| `run_passes.sh` | compiles, checks and runs every pass for both sides |
| `analyze.py` | the comparison below; it fails unless the six CSVs each hold one row per kernel of `KERNELS.md` on C, LLVM, CUDA and Nerve |
| `rtx3060ti/`, `rtx5070/` | each GPU's CSVs, logs, `passes.log` and `analysis.txt` |
| `narrowed.csv` | the narrowed rule's untimed pass |

B was timed here before the review renamed its helper; `b164ff5` generates the
same text (its source hashes equal the CSVs').

```sh
A=<main at 31d045b>/build/release/intellect B=<b164ff5>/build/release/intellect ./run_passes.sh rtx3060ti
python3 analyze.py rtx3060ti > rtx3060ti/analysis.txt
```

## RTX 3060 Ti

**Bits.** All 64 rows (16 kernels on C, LLVM, CUDA and Nerve) give the same
output hash in all six CSVs: the untimed pass and both timed passes on each
side. Nerve's bits equal CUDA's on both sides for all 16 kernels.

**LLVM.** The LLVM text is identical on A and B for all 16 kernels.

**Changed text.** The C text changed on 8 kernels and the CUDA text on 7.
Both changed on sigmoid, bce_logits, pow_grad, maximum_grad, relu_grad,
scatter_narrow and scatter_axis1. embedding_grad changed only on C, because
at this shape its CUDA scatter has no arithmetic arm. KERNELS.md guessed wrong
on two kernels:

- huber_grad has no arithmetic arm. Its selects choose between constants, and
  the multiply comes after the select.
- relu_grad has one, the backward's `1 * upstream` in the select's else arm.

The column was a guess written before any code was generated; the hashes
measure which text changed, and every count of changed kernels and graphs in
this directory comes from them, not from the guess. What the wrong guess on
relu_grad shows is that the first rule reached plain elementwise gradients,
which nothing had timed it on before this sweep; the RTX 5070 found the cost
there.

**Timing.** No kernel is slower. A kernel counts as moved when the ratio of
the slower pass's median on each side, B/A, differs from 1 by more than the
larger of 3% and the bigger pass-to-pass spread on either side. Two kernels
moved, both faster:

| Kernel | Backend | A ms (A1 / A2) | B ms (B1 / B2) | B/A | Noise bound |
|---|---|---:|---:|---:|---:|
| scatter_narrow | CUDA | 0.4085 / 0.4085 | 0.2236 / 0.2237 | 0.548 | 3.0% |
| pow_grad | C | 9.2483 / 9.4146 | 8.6753 / 8.5903 | 0.921 | 3.0% |

scatter_narrow is the `[524288, 8]` walk with 1,024 ids from
`../2026-11-18-cuda-scatter-narrow`. That sweep timed a hand-edited walk with
its sum inside the select at 0.50 to 1.08 of the walk's time. The renderer change now gives the compiler's walk the same
predicated load. The cause is inferred from #121's prototype and was not
profiled here.

pow_grad's C text changed only in where two multiplies sit, `1 * (b * pow(a,
b - 1))` and `pow(a, b) * log(a)`. The `powf` and `logf` calls run before the
select either way and dominate the time. Why GCC 13 runs it 8% faster is not
established; a different code layout around the select is a guess. LLVM, whose
text is unchanged, did not move (0.999).

Every other row of `analysis.txt` lies within 0.979 to 1.022, and every
pass-to-pass spread is at most 3.0%. CUDA medians agree between passes within
0.1%.

## RTX 5070

RTX 5070 (driver 595.99.02), AMD Ryzen 7 7800X3D, GCC 15.2 for the host
program and the C JIT, release builds of `main` (A) and B, the same rounds. B
is `b164ff5`, the parent of `origin/data/where-select-rtx5070-161`'s commit;
the branch now holds the narrowed rule.

```sh
A=<main at 31d045b>/build/release/intellect B=<b164ff5>/build/release/intellect ./run_passes.sh rtx5070
python3 analyze.py rtx5070 > rtx5070/analysis.txt
```

All four timed passes exited 0 with 64 rows, and the one-minute load before
each was 0.16 to 0.48 (`rtx5070/passes.log`). Every output hash equals A's.
On C and LLVM nothing moved; the C pow_grad change seen with GCC 13.3 is not
there with GCC 15.2. Three CUDA kernels moved:

| Kernel | A ms (A1 / A2) | B ms (B1 / B2) | B/A |
|---|---:|---:|---:|
| relu_grad | 0.0054 / 0.0054 | 0.0073 / 0.0073 | 1.344 |
| sigmoid | 0.0065 / 0.0065 | 0.0068 / 0.0068 | 1.043 |
| scatter_narrow | 0.1463 / 0.1460 | 0.0998 / 0.0998 | 0.682 |

**Why relu_grad got slower.** Its select is `x <= 0 ? 0 : 1 * w`. In A the
multiply is a statement, so each thread loads `x` and `w` back to back and the
two loads overlap. In B the multiply sits in the else arm, so nvcc loads `w`
only after `x` has arrived and been compared. Compiled for `sm_120` (CUDA 12.9
`nvcc -cubin -O3`, then `cuobjdump -sass`), A is `LDG x; LDG w; FMUL; FSETP;
FSEL; STG`, and B is `LDG x; FSETP; @P0 BRA; LDG w; FMUL; STG`: two dependent
memory round trips per thread instead of one. On `sm_86` B predicates the
second load, `@!P0 LDG`, with the same dependence. On the RTX 5070 the
kernel's 12.6 MB fit its 48 MB L2 across a batch of calls (5.4 us is about
2.3 TB/s, above its DRAM bandwidth), so latency sets the time. On the RTX 3060
Ti, with 4 MB of L2, the same kernel streams from DRAM at about 380 GB/s
(33 us), near its 448 GB/s peak, which hides the second round trip.

**Why sigmoid got slower.** Two of its selects took an arm: `x * -1` and
`1 / (1 + e)`, the second a call to `__fdiv_rn` that now runs under a branch
for part of a warp. The 4% was not traced further; the narrowed rule returns
sigmoid to A's text, so it no longer matters.

## The narrowed rule

A select outside the loops of a stage's body runs once per thread, or once
per lane of a tree reduction, and gains nothing from skipping an operand but
can lose by waiting for its condition. A select in a loop of the stage's
body that either updates a value or keeps it, `c ? f(e, v) : e`, skips `v`'s
load at every position where it keeps `e`: the scatter's walk over id
positions, the case #121 measured. The renderers now take only that form.

`narrowed.csv` is the narrowed rule's untimed pass, from a release build of
this commit:

```sh
<this commit>/build/release/intellect where_select.cpp --samples 0 --cache /tmp/where-select-cache > narrowed.csv
```

Every
kernel's source hash on every backend equals A's or B's, and every output hash
equals A's:

| Text | Kernels |
|---|---|
| B's | scatter_narrow, scatter_axis1, bce_logits on C, CUDA and Nerve; embedding_grad on C |
| A's | every other kernel and backend, sigmoid and relu_grad included |

So the timings above cover it on both GPUs: the kernels with A's text run A's
code, and those with B's text were timed on both GPUs, where scatter_narrow
ran at 0.55 and 0.68 of A's time and the rest did not move. bce_logits keeps
B's text because its mean reduces `where(negative, z, z * -1)` in a loop, and
`z` is needed in both arms, so no load waits for the condition. pow_grad
returns to A's text, so its 0.92 on C with GCC 13.3 goes with it. No rerun is
needed for the narrowed rule; to confirm it on the RTX 5070 anyway, run the
same command with B built from the commit that adds this paragraph, into
`rtx5070-narrowed`.

## Every rewritten graph, against main

`corpus/plan_dump.cpp` prints the CUDA plan of every graph of the shared
numeric, schedule and PyTorch cases (`tests/support`, `tests/nn`), forward and
the gradient of its sum in each input, under `Baseline` and `Default`, with a
hash of its C and CUDA source: 1,865 graphs, 3,730 plans. Run with main's CLI
(`31d045b`) and the narrowed rule's, no plan differs, and the C and CUDA
text of 54 plans of 27 graphs (`corpus/changed.txt`) does: the scatters and
gather gradients, and the reductions of `binary_cross_entropy_with_logits`
and of `maximum`'s gradient into a broadcast operand. B changed 174 plans of 88 graphs.
`corpus/run_dump.cpp` runs those 27 graphs under both modes on C, CUDA and
Nerve and prints a hash of each output's bits. Each output comes from two
runs into different poisons that must agree bit for bit, or the line is an
`ERROR`: C writes into a poisoned host buffer, CUDA also fills its device
output with that poison through `OutputFill`, and Nerve runs on device
buffers as `where_select.cpp` does. `corpus/bits-main.txt` and
`corpus/bits-branch.txt` are the two runs, with main's CLI (`31d045b`) and
the narrowed rule: 162 hashes each, all equal, and no `ERROR`. The program
exits nonzero unless every listed graph has a hash for both modes on all three
backends.

```sh
cd corpus
<cli> plan_dump.cpp > plans.txt
<cli> run_dump.cpp > bits.txt
```
