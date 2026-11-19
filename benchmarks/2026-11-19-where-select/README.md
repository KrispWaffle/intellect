# WHERE-heavy kernels before and after the select arm rewrite

Card #161's first item changes how the C and CUDA renderers write a select.
An ADD, SUB, MUL or DIV that only the next WHERE reads is now written inside
that select's arm, `cond ? __fadd_rn(a, b) : a`, instead of as its own
statement. nvcc then loads the arm's operands only where the select takes
them. LLVM IR is unchanged. This directory checks that every backend gives
the same bits as before and that no kernel got slower. The kernels are the 16
graphs that [KERNELS.md](KERNELS.md) fixed before any timing.

A is `main` at `31d045b` and B is the branch at `acb6964`. B also holds
`0ca2369`, the verifier fix for the same card. Both were run on an Intel Core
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
signaling NaN `0xffa5a5a5`. On CUDA the runtime's test hook
(`cuda_detail::test::poison_device_memory`) also fills the device output with
`0xde` bytes. A first output that still holds either pattern fails. Every
batch's output must equal that kernel's first output bit for bit, or the
program stops.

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

| File | Holds |
|---|---|
| `KERNELS.md` | the kernel set, fixed before timing |
| `where_select.cpp` | the program |
| `run_passes.sh` | compiles, checks and runs every pass for both sides |
| `analyze.py` | the comparison below |
| `rtx3060ti/` | this machine's CSVs, logs, `passes.log` and `analysis.txt` |

```sh
A=<main>/build/release/intellect B=<branch>/build/release/intellect ./run_passes.sh rtx3060ti
python3 analyze.py rtx3060ti > rtx3060ti/analysis.txt
```

## Result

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

## On the RTX 5070 (anja)

Build release trees of `main` and the branch there with CUDA on. Then run,
from this directory:

```sh
A=<main>/build/release/intellect B=<branch>/build/release/intellect ./run_passes.sh rtx5070
python3 analyze.py rtx5070 > rtx5070/analysis.txt
```

The rounds are fixed: 9 samples per pass in `where_select.cpp` and two passes
per side in `run_passes.sh`. The C JIT uses the compiler that each tree's
`intellect.toml` records, GCC 15.2 there.
