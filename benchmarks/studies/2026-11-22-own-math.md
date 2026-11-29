# intellect's own math functions (#168)

C kernels compute `exp`, `log`, `tanh`, `erf`, `sin` and `cos` with
intellect's own float32 functions (`src/render/math_functions.hpp`, ported
from SLEEF 4.0.0) instead of calling the C library, so a loop around a call
vectorizes. `pow` was ported too and lost to `powf` on the second CPU below,
so C kernels call `powf`. This directory holds the functions' accuracy over
every float32 input, the timings that decided where they apply, and the
timings behind the planner rules they changed.

Machine: anja, Ryzen 7 7800X3D (8 cores, 16 threads), 29 GB RAM, RTX 5070
(driver 595), clang 21.1.8, GCC 15.2, glibc 2.43, Release builds. Every
timing ran under the machine's quiet lock held exclusively (and the GPU lock
for CUDA), with its rounds fixed beforehand. "Base" is the branch this one
stacks on, #169's `feat/jit-clang-only-169`, at the commit each file names;
"own" is this branch on it. The JIT compiles C with `-march=native
-fno-unroll-loops` from #169's `1fc63ea` on, and LLVM IR for the baseline
x86-64 target.

Second machine: user1pc, Core i7-12700 (Alder Lake: 8 performance cores with
two threads each and 4 efficiency cores, AVX2 without AVX-512), clang 18.1.3,
Release builds, base `3e746c7` against own `ba639df`, under its own quiet
lock held exclusively. Its files end in `-i7`.

| File | Holds |
|---|---|
| `exhaustive.cpp`, `run_exhaustive.sh`, `exhaustive.txt` | every float32 input through a C kernel of each one-argument function: worst error against float64, the C library's, and whether the kernel gave the host template's bits; the LLVM rows date from when LLVM kernels computed these functions too |
| `micro.c`, `print_math.cpp`, `micro.txt`, `micro-i7.txt` | one call per element over 2^20 floats in a `restrict` loop, the C library's against intellect's, clang and GCC, baseline and `-march=native`, median of 21; the `pow` rows date from `ba639df`, when intellect had a `pow` |
| `cuda_math.c`, `cuda.txt` | the same functions as CUDA device code against CUDA's library through NVRTC with intellect's flags: 2^24 elements once, and 32 calls per element; the `pow` row dates from `ba639df` |
| `stages.cpp`, `summarize.py`, `stages.csv` | softmax, log-softmax, gelu, gelu_tanh and silu stages and a transformer's forward kernel and Adam step, one thread, base against own at `beeb172c` |
| `stages-i7.csv` | the same on user1pc, base against own at `3e746c7` |
| `stages-baseline-target.csv` | the same against `a1bd3e8`, before the JIT took `-march`: plain clang and clang `-march=native` through a wrapper |
| `stages-sequential-math-sums.csv` | the same against `b0ba78a`, while a sum of math terms still stayed sequential |
| `split_math.cpp`, `split.csv` | `sum(f(x), {1})` sequential and in 8, 16 or 32 partial sums, C and LLVM, at `beeb172c` |
| `reread.txt` | `../2026-11-19-store-or-recompute/sweep_reread.sh` for the math kinds, C `Default` and `Baseline` and LLVM `Default`, baseline and `-march=native`, while LLVM computed intellect's functions too |
| `latency.csv`, `latency-b0ba78a.csv` | `../2026-11-19-jit-in-memory/jit_latency.cpp`, base against own, at `beeb172c` and at `b0ba78a` |
| `run_passes.sh` | runs one timing pass: `stages`, `split`, `latency`, `micro` or `cuda` |

```sh
S=../../build/release/intellect
./run_exhaustive.sh $S exhaustive.txt
./run_passes.sh stages stages.csv BASE/build/release/intellect $S -   # or a clang -march=native script for -
./run_passes.sh split split.csv BASE/build/release/intellect $S -
./run_passes.sh latency latency.csv BASE/build/release/intellect $S -
./run_passes.sh micro micro.txt BASE/build/release/intellect $S -
CUDA=/usr/local/cuda ./run_passes.sh cuda cuda.txt BASE/build/release/intellect $S -
python3 summarize.py stages.csv
```

## Accuracy

`exhaustive.txt`: every float32 input, C and LLVM kernels alike (while both
computed these functions), against float64. Every kernel result had the
host template's bits (`intellect_math::Host`), for all 2^32 inputs of each
function.

| Function | intellect | glibc 2.43 | Results that differ from glibc's |
|---|---:|---:|---:|
| `exp` | 0.9515 ulp | 0.5016 ulp | 18,062,482 |
| `log` | 0.6283 ulp | 0.8177 ulp | 1,031,636 |
| `tanh` | 0.5143 ulp | 0.5000 ulp | 344,724 |
| `erf` | 0.7644 ulp | 0.5000 ulp | 122,066,072 |
| `sin` | 0.9036 ulp | 0.5607 ulp | 111,504,064 |
| `cos` | 0.9362 ulp | 0.5607 ulp | 136,257,492 |

SLEEF's own code is 1.0000 ulp off for `tanh` at the cutoff 12.5 ln 2 and
below 2^-13, and 1.98 ulp for `erf` at subnormal results; intellect returns
1 from 13 ln 2, `x` below 2^-13 and `x + 0.128379167 x` below 1e-4
([Math and comparisons](../../docs/operations.md#math-and-comparisons)).
intellect's `pow`, at `ba639df`, gave glibc's `powf` bits at special values
and was within 1 ulp on 2^20 random pairs, worst 0.769. On user1pc with clang
18.1.3, `codegen.math` passed at `ba639df` with worst errors on its sampled
inputs of `exp` 0.879, `log` 0.579, `tanh` 0.513, `erf` 0.762, `sin` 0.842,
`cos` 0.931 and `pow` 0.769 ulp.

## Where they apply

The C library's time over intellect's, `micro.txt` on the Ryzen and
`micro-i7.txt` on the i7:

| Function | Ryzen clang | Ryzen clang `-march=native` | Ryzen GCC | Ryzen GCC `-march=native` | i7 clang | i7 clang `-march=native` | i7 GCC | i7 GCC `-march=native` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp` | 1.56 | 5.58 | 0.38 | 0.44 | 1.52 | 2.53 | 0.28 | 0.28 |
| `log` | 0.95 | 2.85 | 0.24 | 0.29 | 0.76 | 1.46 | 0.19 | 0.19 |
| `tanh` | 0.51 | 1.52 | 0.09 | 0.12 | 1.67 | 3.21 | 0.35 | 0.36 |
| `erf` | 0.42 | 1.36 | 0.09 | 0.10 | 0.84 | 2.18 | 0.29 | 0.29 |
| `sin` | 0.68 | 1.66 | 0.19 | 0.21 | 0.76 | 1.44 | 0.21 | 0.21 |
| `cos` | 0.66 | 1.67 | 0.16 | 0.17 | 0.74 | 1.47 | 0.18 | 0.18 |
| `pow` | 0.31 | 0.99 | 0.07 | 0.07 | 0.37 | 0.68 | 0.08 | 0.08 |

So the functions pay in AVX2's 8 lanes and lose in SSE2's 4 lanes, except
`exp` (and `tanh` on the i7, whose C library's `tanhf` takes three times
the Ryzen's time), and GCC vectorizes none of them. C compiles with
`-march=native` and takes them; LLVM IR compiles for the baseline target and
keeps the library. `pow` ties at `-march=native` on the Ryzen and runs at
0.68 of `powf`'s speed on the i7, so C kernels call `powf`. None of the
stages below calls `pow`.
`stages-baseline-target.csv` shows what C would lose at the baseline target:
gelu 0.32 and gelu_tanh 0.40 of the library's speed.

`cuda.txt`: CUDA's library ran 32 calls per element 3.11 (`exp`) to 10.78
(`tanh`) times as fast as intellect's functions, and one call per element at
the same speed (`exp`) to 1.6 times as fast (`erf`). CUDA keeps its library.

Stages, own against base, microseconds per call: `stages.csv` on the Ryzen
at `beeb172c`, `stages-i7.csv` on the i7 at `3e746c7`:

| Stage | Ryzen base | Ryzen own | Ryzen speedup | i7 base | i7 own | i7 speedup |
|---|---:|---:|---:|---:|---:|---:|
| softmax | 687 | 366 | 1.88 | 1067 | 736 | 1.45 |
| log_softmax | 1361 | 859 | 1.58 | 1262 | 1185 | 1.07 |
| gelu | 883 | 844 | 1.05 | 2281 | 1284 | 1.78 |
| gelu_tanh | 744 | 607 | 1.22 | 2599 | 969 | 2.68 |
| silu | 452 | 139 | 3.26 | 516 | 238 | 2.17 |
| transformer forward | 1250 | 1216 | 1.03 | 1764 | 1719 | 1.03 |
| transformer Adam step | 4159 | 4101 | 1.01 | 4892 | 4854 | 1.01 |

The i7's one-minute load average was 3.39 before its stages pass and 4.35
before its micro pass, a minute after that machine's builds ended, with
nothing else running. I read it as the decaying average of those builds and
of the pass itself, not as competing work: the average falls by 8% every 5
seconds, so 3.39 rising to 4.35 over the 8-second stages pass means about 10
runnable tasks, the JIT's parallel compiles of each workload's kernels, and
the micro pass's fall to 3.60 over 19 seconds means about 2, the pass and
its compiler. The Ryzen's stages pass rose from 1.12 to 2.32 the same way.
The timings agree with that: the three rounds of each i7 stage are within
5% of each other, the first round of `own` slowest, and each micro row
times the library's loop and intellect's back to back. The process was not
pinned to a performance core. A rerun would not change a decision: the
smallest ratios that decide anything, `log_softmax` 1.07 and `pow` 0.68,
are far from 1, and the code these stages and loops time is unchanged
except that C kernels no longer have an own `pow`. Should one be wanted:

```sh
cd benchmarks/2026-11-22-own-math
until awk '{exit !($1 < 0.5)}' /proc/loadavg; do sleep 30; done
./run_passes.sh stages stages-i7.csv BASE/build/release/intellect ../../build/release/intellect -
./run_passes.sh micro micro-i7.txt BASE/build/release/intellect ../../build/release/intellect -
```

`stages-sequential-math-sums.csv`: before sums of math terms split,
log_softmax ran at 0.48 of the library's speed at `-march=native`, because
its sum evaluated `exp` one term at a time.

## Planner rules

- **Split sums.** `split.csv`: on C, 8 partial sums ran 2.02 to 2.80 times as
  fast as the sequential sum for `exp`, `tanh`, `erf` and `sin` terms; 16
  ran `exp` and `sin` up to 13% faster than 8 and `tanh` 9% and `erf` 1.89
  times slower. LLVM's library calls ran 0.98 to 1.46 times as fast in 8, with
  16 or 32 within 8% of 8. So a sum whose terms call a math function splits,
  in 8.
- **Store or recompute.** `reread.txt`: the stored plan ran 1.85 to 187 times
  as fast as evaluating the value in the sum in all 360 rows, so a math
  function still costs more than any store.
- **Output lanes.** The rule prefers lanes whose own part calls no math
  function. That holds for any positive cost, and intellect's functions are
  tens of operations, so it stays.

## Compile time

`latency.csv`, median of 3 rounds: a compile miss of layer norm and
log-softmax took 41.7 ms against 37.1 ms, the transformer's forward kernel 156
against 144 ms, its Adam step program 679 against 690 ms. Hits stayed within
0.3 ms.
