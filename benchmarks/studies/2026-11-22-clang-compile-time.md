# Clang compile misses: where the time goes and what removes it

Card #169 makes clang the only CPU JIT compiler. Its cost is compile misses:
PR #266's benchmark (`benchmarks/2026-11-19-jit-in-memory`) measured clang
slower than GCC 15.2 on all three of its workloads. The user asked whether
anything removes that, and whether tinygrad does. This directory answers it:
clang's time is LLVM's ordinary `-O2` pipeline, and compiling a program as
several files at once makes clang's misses shorter than GCC's are today.

## Conditions

- AMD Ryzen 7 7800X3D (8 cores, 16 threads), Linux 7.0, clang 21.1.8 and
  GCC 15.2.0, 2026-11-22.
- The sources are the C that main `2390260` compiles for the three workloads,
  kept by `keep_sources.cpp`: `layer` (8 KB, 6 kernels), the first `jit()`
  call on layer norm then log-softmax over [4, 16]; `kernel` (368 KB, 95
  stages), `JitKernel::compile` of a two-layer transformer's forward logits;
  `train` (1.1 MB, 335 kernels), `Adam::compile` of its training step.
- Every compile uses the JIT's flags,
  `-std=c11 -O2 -fno-fast-math -ffp-contract=off -fno-math-errno -fPIC -c`.
- `sweep.sh` ran 5 rounds; each round runs every configuration once, so drift
  affects all alike. The run held `/tmp/intellect-quiet.lock` exclusively.
  `sweep.log` gives the load average before and after (1.6 and 2.1).
- `split_compile.py` splits a program after each kernel's `#undef` block and a
  C kernel before each stage function (with the kernel's prelude in every
  file and the stage prototypes before the kernel function). It starts one
  compiler per file at once and records the wall time and the compilers' CPU
  time together. Every round links the objects into one shared library, so a
  split that loses or repeats a symbol fails.

```sh
intellect keep_sources.cpp SOURCES          # Release CLI of the commit to measure
flock /tmp/intellect-quiet.lock ./sweep.sh SOURCES 5 > sweep.csv 2> sweep.log
python3 summarize.py sweep.csv > summary.txt
```

## Where clang's time goes

`clang -ftime-report`, one run per workload (`time-report/`):

| Workload | Optimizer | Code generation | Front end | Total |
|---|---:|---:|---:|---:|
| layer | 46 ms (51%) | 40 ms (44%) | 3.5 ms (3.8%) | 91 ms |
| kernel | 553 ms (54%) | 395 ms (39%) | 41 ms (4.0%) | 1,018 ms |
| train | 2,146 ms (49%) | 2,043 ms (47%) | 109 ms (2.5%) | 4,384 ms |

No pass takes more than 12% of the time. The largest are X86 instruction
selection (11 to 12%), InstCombine (10 to 11%), loop strength reduction (8 to
10%), IndVarSimplify (7 to 10%) and the loop vectorizer (6 to 9%). Clang starts
in 13.2 ms on an empty file and GCC in 9.1 ms. So the gap is the work of the
`-O2` pipeline over the whole source. Parsing, includes (the generated C has
none) and process start are too small to explain it.

## Files per compile

Medians of 5 rounds, wall time in ms (`summary.txt` has ranges). CPU is the
user and system time of all compilers together.

| Workload | Compiler | 1 file | 2 | 4 or 5 | 8 | 16 | CPU, 1 file | CPU, 8 files |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| layer | GCC | 51.6 | | 20.5 (5) | | | 51.6 | |
| layer | clang | 73.7 | 46.4 | 32.7 (5) | | | 73.7 | 129.6 (5 files) |
| kernel | GCC | 646.2 | | | 197.0 | 223.5 | 646.1 | 1,170.6 |
| kernel | clang | 818.4 | 386.3 | 230.8 (4) | 146.5 | 132.7 | 818.2 | 815.7 |
| train | GCC | 2,261.1 | | | 543.9 | 498.9 | 2,260.8 | 3,255.0 |
| train | clang | 3,479.7 | 1,753.2 | 1,057.4 (4) | 627.4 | 514.0 | 3,479.1 | 3,621.0 |

The layer has only 6 kernels, so it splits into at most 5 files of about equal
size; 3 files gave 46.3 ms.

- **Split, clang beats today's GCC.** In 8 files clang compiles the kernel in
  147 ms against GCC's 646 ms in one, and the training step in 627 ms against
  2,261 ms. In 5 files it compiles the layer in 33 ms against 52 ms.
- **Why not 8 times faster.** Up to 8 files clang's CPU time for the kernel and
  the training step stays within 5% of one file's, so the wall time is the
  largest file plus process start: the training step's largest kernel alone
  is 43 KB. At 16 files two compilers share each core, and the CPU time rises
  48% (train) and 56% (kernel) over 8 files' for a further 18% (train) or 9%
  (kernel) off the wall time. The layer's files are so small that process
  start dominates: 5 files take 76% more CPU time than one.
- **GCC gains too.** Split into 8 files, GCC compiles the training step 13%
  faster than clang (544 against 627 ms) and the kernel 34% slower (197
  against 147 ms). Splitting does not bring back a reason to keep GCC.

## Flags

The kernel in one file, clang, 5 rounds:

| Flags added | ms | vs. today |
|---|---:|---:|
| none | 818.4 | |
| `-fno-unroll-loops` | 650.4 | -21% |
| `-fno-vectorize` | 633.8 | -23% |
| `-fno-slp-vectorize` | 821.0 | +0.3% |
| `-O1` | 528.7 | -35% |
| `-march=native` | 1,036.4 | +27% |
| `-march=native -mprefer-vector-width=256` | 1,013.6 | +24% |

Every flag that saves compile time changes the code. `-fno-vectorize` and
`-O1` give up vectorization, which the C stages are written for, so they are
not candidates. `-fno-unroll-loops` also turns off the loop vectorizer's
interleaving; its run-time cost is measured with the `-march` variants in
`benchmarks/2026-11-22-march-native`.

## What tinygrad does

tinygrad at `cdabdcb` (2026-11-22):

- **C backend.** It runs `clang -c -x c -O2 -fPIC -ffreestanding
  -fno-math-errno -nostdlib -fno-ident --target=<arch>-none-unknown-elf` with
  `-march=native` as a subprocess per kernel. The source goes in on stdin and
  the object comes out on stdout (`tinygrad/runtime/support/compiler_cpu.py:18-22`),
  and its own ELF loader links it. Pipes and the freestanding flags save
  milliseconds at most. PR #266 rejected `-ffreestanding -nostdlib` for the JIT,
  which already loads objects in memory.
- **LLVM backend.** It runs libLLVM in the process through ctypes, with the
  `default<O2>` pipeline and `VerifyEach` on (`compiler_llvm.py:21-29`). That
  would save clang's 13 ms process start and the front end's 4% or less. The
  optimizer and code generation would stay, and the library would gain a
  libLLVM dependency, so it does not pay here.
- **Granularity.** One small kernel per compile, compiled on a process pool
  with one worker per CPU (`tinygrad/engine/realize.py:211-235`,
  `tinygrad/helpers.py:285`), and a disk cache keyed on the source. This is
  what keeps its misses short, and it is the remedy measured above.

## Decision

The JIT splits a C program at kernel boundaries and a C kernel at its stage
functions, into at most as many files as the process may use CPUs and at
least about 2 KB each, and compiles them at once.

## In the JIT

`jit_passes.sh` times PR #266's `jit_latency.cpp` (its three workloads, a miss
with the module cache off and a hit from a warm cache) on main `2390260` with
GCC and with clang, and on this branch with clang, which splits and compiles C
with `-march=native -fno-unroll-loops` (`benchmarks/2026-11-22-march-native`).
Two passes of 10 rounds after a warm-up, the three alternating, each run
holding the quiet lock exclusively (`jit-passes.log`). Medians of 20 samples
in ms, range in parentheses (`jit-summary.md`):

| Workload | main, GCC | main, clang | branch, clang |
|---|---:|---:|---:|
| layer, first `jit()` call, miss | 53.6 (52.2-55.1) | 77.6 (76.7-79.4) | 43.0 (42.0-49.6) |
| kernel, miss | 647.5 (644.4-655.7) | 820.9 (816.9-830.9) | 140.1 (131.4-158.7) |
| train, miss | 2,315.3 (2,308.4-2,340.5) | 3,531.5 (3,522.0-3,548.0) | 683.3 (648.5-703.0) |
| layer, hit | 0.7 | 0.6 | 1.0 |
| kernel, hit | 3.0 | 3.0 | 3.0 |
| train, hit | 47.8 | 48.8 | 49.1 |

So clang-only compiles misses faster than GCC did on all three workloads: 1.2
times as fast on the layer, 4.6 on the kernel and 3.4 on the training step.
`-march=native` costs compile time (the kernel in 8 files: 182 ms against 147
at the baseline target, `native-flags.csv`) and `-fno-unroll-loops` takes it
back (146 ms).

A miss also renders each kernel's plan again, to split only what the
renderer wrote (an edited source compiles as one file): about 6 ms of the
layer's miss and 50 ms of the training step's. Hits cost what main's do,
within 0.4 ms. They load the record without splitting or rendering, because
the cache key covers the sources before any split. An earlier version keyed
the split files, which repeated each kernel's prelude and made the kernel's
hit 3.58 ms against 2.54.

## Files per compile

Medians of 5 rounds, wall time in ms (`summary.txt` has ranges). CPU is the
user and system time of all compilers together.

| Workload | Compiler | 1 file | 2 | 4 or 5 | 8 | 16 | CPU, 1 file | CPU, 8 files |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| layer | GCC | 51.6 | | 20.5 (5) | | | 51.6 | |
| layer | clang | 73.7 | 46.4 | 32.7 (5) | | | 73.7 | 129.6 (5 files) |
| kernel | GCC | 646.2 | | | 197.0 | 223.5 | 646.1 | 1,170.6 |
| kernel | clang | 818.4 | 386.3 | 230.8 (4) | 146.5 | 132.7 | 818.2 | 815.7 |
| train | GCC | 2,261.1 | | | 543.9 | 498.9 | 2,260.8 | 3,255.0 |
| train | clang | 3,479.7 | 1,753.2 | 1,057.4 (4) | 627.4 | 514.0 | 3,479.1 | 3,621.0 |

The layer has only 6 kernels, so it splits into at most 5 files of about equal
size; 3 files gave 46.3 ms.

- **Split, clang beats today's GCC.** In 8 files clang compiles the kernel in
  147 ms against GCC's 646 ms in one, and the training step in 627 ms against
  2,261 ms. In 5 files it compiles the layer in 33 ms against 52 ms.
- **Why not 8 times faster.** Up to 8 files clang's CPU time for the kernel and
  the training step stays within 5% of one file's, so the wall time is the
  largest file plus process start: the training step's largest kernel alone
  is 43 KB. At 16 files two compilers share each core, and the CPU time rises
  48% (train) and 56% (kernel) over 8 files' for a further 18% (train) or 9%
  (kernel) off the wall time. The layer's files are so small that process
  start dominates: 5 files take 76% more CPU time than one.
- **GCC gains too.** Split into 8 files, GCC compiles the training step 13%
  faster than clang (544 against 627 ms) and the kernel 34% slower (197
  against 147 ms). Splitting does not bring back a reason to keep GCC.

## Flags

The kernel in one file, clang, 5 rounds:

| Flags added | ms | vs. today |
|---|---:|---:|
| none | 818.4 | |
| `-fno-unroll-loops` | 650.4 | -21% |
| `-fno-vectorize` | 633.8 | -23% |
| `-fno-slp-vectorize` | 821.0 | +0.3% |
| `-O1` | 528.7 | -35% |
| `-march=native` | 1,036.4 | +27% |
| `-march=native -mprefer-vector-width=256` | 1,013.6 | +24% |

Every flag that saves compile time changes the code. `-fno-vectorize` and
`-O1` give up vectorization, which the C stages are written for, so they are
not candidates. `-fno-unroll-loops` also turns off the loop vectorizer's
interleaving; its run-time cost is measured with the `-march` variants in
`benchmarks/2026-11-22-march-native`.

## What tinygrad does

tinygrad at `cdabdcb` (2026-11-22):

- **C backend.** It runs `clang -c -x c -O2 -fPIC -ffreestanding
  -fno-math-errno -nostdlib -fno-ident --target=<arch>-none-unknown-elf` with
  `-march=native` as a subprocess per kernel. The source goes in on stdin and
  the object comes out on stdout (`tinygrad/runtime/support/compiler_cpu.py:18-22`),
  and its own ELF loader links it. Pipes and the freestanding flags save
  milliseconds at most. PR #266 rejected `-ffreestanding -nostdlib` for the JIT,
  which already loads objects in memory.
- **LLVM backend.** It runs libLLVM in the process through ctypes, with the
  `default<O2>` pipeline and `VerifyEach` on (`compiler_llvm.py:21-29`). That
  would save clang's 13 ms process start and the front end's 4% or less. The
  optimizer and code generation would stay, and the library would gain a
  libLLVM dependency, so it does not pay here.
- **Granularity.** One small kernel per compile, compiled on a process pool
  with one worker per CPU (`tinygrad/engine/realize.py:211-235`,
  `tinygrad/helpers.py:285`), and a disk cache keyed on the source. This is
  what keeps its misses short, and it is the remedy measured above.

## Decision

The JIT splits a C program at kernel boundaries and a C kernel at its stage
functions, into at most as many files as the process may use CPUs and at
least about 2 KB each, and compiles them at once.

## In the JIT

`jit_passes.sh` times PR #266's `jit_latency.cpp` (its three workloads, a miss
with the module cache off and a hit from a warm cache) on main `2390260` with
GCC and with clang, and on this branch with clang, which splits and compiles C
with `-march=native -fno-unroll-loops` (`benchmarks/2026-11-22-march-native`).
Two passes of 10 rounds after a warm-up, the three alternating, each run
holding the quiet lock exclusively (`jit-passes.log`). Medians of 20 samples
in ms, range in parentheses (`jit-summary.md`):

| Workload | main, GCC | main, clang | branch, clang |
|---|---:|---:|---:|
| layer, first `jit()` call, miss | 53.8 (52.2-54.7) | 77.7 (76.6-78.7) | 36.5 (36.0-37.6) |
| kernel, miss | 645.9 (643.9-648.6) | 818.1 (816.1-824.0) | 130.9 (126.0-144.8) |
| train, miss | 2,311.8 (2,303.8-2,325.2) | 3,527.8 (3,516.7-3,544.5) | 628.5 (589.1-648.5) |
| layer, hit | 0.7 | 0.6 | 0.8 |
| kernel, hit | 2.9 | 3.1 | 3.3 |
| train, hit | 47.1 | 48.1 | 47.8 |

So clang-only compiles misses faster than GCC did on all three workloads: 1.5
times as fast on the layer, 4.9 on the kernel and 3.7 on the training step.
`-march=native` costs compile time (the kernel in 8 files: 182 ms against 147
at the baseline target, `native-flags.csv`) and `-fno-unroll-loops` takes it
back (146 ms).

A hit got 0.1 to 0.4 ms slower. A hit hashes every source byte for its key,
and 2.5 of the kernel's 3.4 ms were that SHA-256 (timed in a throwaway build
of `jit.cpp`). A split repeats the kernel's prelude in each file, and building
the split costs about 0.26 ms. A first version also repeated every stage's
prototype in each file and wrote every file before looking the key up, which
made the kernel's hit 3.58 ms against 2.54; the prototypes now open only the
last file, and the JIT writes sources only to compile or keep them.

## Files

| File | Holds |
|---|---|
| `keep_sources.cpp` | keeps the three workloads' sources |
| `split_compile.py` | compiles one source split into N files at once |
| `sweep.sh`, `sweep.csv`, `sweep.log`, `summarize.py`, `summary.txt` | the sweep and its medians |
| `time-report/` | `clang -ftime-report` of each workload |
| `jit_passes.sh`, `jit-pass*.csv`, `jit-passes.log`, `jit_summary.py`, `jit-summary.md` | the JIT, main against this branch |
| `native-flags.csv` | the kernel with `-march=native`, with and without `-fno-unroll-loops` |
| `decisions.tsv` | the decisions of this change, one per row |
