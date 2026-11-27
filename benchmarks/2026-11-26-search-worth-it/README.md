# Is the compile search worth its cost?

Card #109. `BEAM=N` or `set_compile_search` searches every kernel's schedule
when it compiles (#97). Every number on the card predated the `Default`
retunes (#185), the store rule (#272), the `CudaWalk` move (#280), parallel
trial compiles (#291) and the clang-only JIT (#303). This measures the search
at the revisions listed below against the switch off, on the four models of
`benchmarks/suite`, and the other costs the card named.

The answer, with the numbers, is in `docs/performance.md`, "Is it worth
turning on?": rarely. On anja's C a training step gets 2.5 to 15% faster for a
first compile of 3 to 28 s, and decoding no faster; on the RTX 5070 steps gain
0.3 to 2.2% for a first compile of 19 s to 5 minutes.

| File | Holds |
|---|---|
| `worth_it.cpp` | one row per process: a workload at the suite's shapes (the example transformer's Adam step, the MNIST step at batch 128, GPT-2 124M decode at context 64, SmolLM2-360M decode at context 512, random weights), on C, LLVM or CUDA, with the switch off or on (beam 2) |
| `run_passes.sh` | each workload and backend in exclusive holds of the quiet lock (and the GPU lock on CUDA), two on the CPU and three on CUDA: the first search alone; the switch off cold, then off and on twice alternated for the step times; then, on CUDA, a first search with the driver's cache already filled. Each row's caches are set through `XDG_CACHE_HOME` and `CUDA_CACHE_PATH`, so the machine's `~/.nv/ComputeCache` is never read: off-cold and on-first start from empty ones, off-warm reuses off-cold's, on-later on-first's, and on-driver only on-first's driver cache. `LIMIT` (570 s) stops one process; the middle hold runs five, so a hold can last longer (the middle holds here took at most 2 minutes, the `seconds` column). `GAP` (30 s) is the pause after each hold, in which other agents' builds take the lock |
| `results.csv`, `results-smollm.csv` | anja, two passes (see below for the commits) |
| `results-llvm.csv` | anja, the LLVM rows once LLVM runs programs |
| `user1pc/results-run1.csv`, `user1pc/results-run2.csv` | user1pc, two runs of part of a pass (the example and MNIST, then MNIST and the transformer) |
| `tune_vs_search.cpp`, `tune-vs-search.txt` | the CUDA first-run tuner (`CudaTuneOptions`) against the search on six matmul kernels; it builds only on a main that still has the tuner, such as `e4c7480a` |
| `drift.cpp`, `drift-cpu.txt`, `drift-cuda.txt` | why the example ends at another loss with the search on |
| `compile_shim.c`, `compile-shim-mnist-cuda.txt` | an `LD_PRELOAD` library that times every NVRTC compile and CUDA module load, and its counts for a first CUDA search of the MNIST step |
| `cuda_plans.py`, `cuda-plans.txt` | whether two builds plan the CUDA programs' stages alike, from viewer traces |
| `later_run.cpp`, `later-run.txt` | where a later run's compile with the switch on spends what it adds |
| `flow_cost.cpp`, `flow-cost.txt`, `flow-uncapped.txt` | what NVRTC's flow callback, which `compile_timeout` installs, costs a compile, and how late it stops one |

anja: AMD Ryzen 7 7800X3D (16 threads), RTX 5070 (driver 595), clang 21,
NVRTC 12.8, Release builds. user1pc: Intel Core i7-12700
(20 threads, AVX2 only), RTX 3060 Ti (driver 575), clang 18.1.3, CUDA 12.9.86,
main `e4c7480a`. Each row is a process of its own; `compile_s` runs from
building the step or kernel to its first result, and `step_ms` is the median
of 15 samples after 3 warm-ups (a sample is 10 training steps or one token).
`load1` is the machine's load average when the row started and `gpu` the GPU's
utilization and memory in use as nvidia-smi read them inside the hold.

```sh
INTELLECT=build/release/intellect WORK=$PWD/build/worth-it OUT=$PWD/results.csv \
  benchmarks/2026-11-26-search-worth-it/run_passes.sh
```

## anja, two passes

Seconds of first compile and median step times, pass 1 then pass 2: two
samples with the switch off and two on in each, alternated in one hold.
"On-driver" is a first search with only the driver's cache filled. The first
three workloads ran at main `e4c7480a` (`results.csv`); SmolLM2 ran at
`51b1d5af`, this card's stack on main `3d6d8fa0` (`results-smollm.csv`). The
`Default` stage schedules of the MNIST, transformer and GPT-2 CUDA programs are
the same in builds of `e4c7480a` and `51b1d5af`, all 34, 302 and 191 of them
(`cuda_plans.py`, `cuda-plans.txt`): the plans these rows start from matched
between those builds.

| Workload, backend | Off: first compile | On: first compile | On-driver | Off: step | On: step |
|---|---:|---:|---:|---:|---:|
| transformer step, C | 0.72, 0.68 | 27.6, 25.9 | | 0.415, 0.406, 0.373, 0.381 ms | 0.360, 0.348, 0.320, 0.318 ms |
| transformer step, LLVM | 21.4, 21.1 | 93.2, 90.7 | | 1.879, 1.872, 1.865, 1.871 ms | 1.765, 1.767, 1.757, 1.755 ms |
| transformer step, CUDA | 1.99, 2.00 | 138.7, 152.1 | 117.8, 118.3 | 0.965, 0.962, 0.982, 0.968 ms | 0.961, 0.957, 0.971, 0.964 ms |
| MNIST step, C | 0.12, 0.13 | 2.79, 2.75 | | 0.339, 0.331, 0.350, 0.355 ms | 0.326, 0.327, 0.348, 0.344 ms |
| MNIST step, LLVM | 0.54, 0.51 | 6.1, 5.9 | | 4.60, 4.70, 4.70, 4.75 ms | 4.44, 4.57, 4.39, 4.57 ms |
| MNIST step, CUDA | 0.46, 0.37 | 19.4, 19.3 | 14.7, 16.9 | 0.357, 0.357, 0.356, 0.362 ms | 0.356, 0.354, 0.355, 0.357 ms |
| GPT-2 decode, C | 1.42, 1.37 | 81.2, 80.4 | | 60.1, 58.5, 57.6, 57.7 ms | 57.9, 58.0, 57.4, 57.5 ms |
| GPT-2 decode, LLVM | 3.81, 3.72 | 241.8, 246.0 | | 644, 648, 635, 643 ms | 561, 558, 548, 551 ms |
| GPT-2 decode, CUDA | 8.22, 8.07 | 229.5, 216.7 | 177.4, 174.5 | 5.62, 5.64, 5.64, 5.63 ms | 5.60, 5.60, 5.61, 5.60 ms |
| SmolLM2 decode, C | 1.14, 1.16 | 89.4, 78.6 | | 15.81, 15.80, 15.81, 15.75 ms | 15.92, 15.82, 15.84, 16.18 ms |
| SmolLM2 decode, CUDA | 9.41, 9.45 | 313.4, 313.3 | 267.0, 267.2 | 2.904, 2.906, 2.905, 2.906 ms | 2.840, 2.842, 2.846, 2.841 ms |

The documented command, `BEAM=2 intellect examples/training/transformer.cpp`,
in process seconds: CPU 1.96 and 1.97 cold and 1.03 to 1.09 warm with the
switch off, 44.5 and 45.0 first and 1.08 to 1.15 later with it on; CUDA 5.7 and
5.5 cold and 4.05 to 4.18 warm off, 215 and 218 first, 187 and 202 with the
driver's cache filled, and 4.10 to 4.20 later. Its mean loss at the end (the
`check` column): 0.443 off on the CPU, 0.445 and 0.411 searched; 0.421 off on
CUDA, 0.432 and 0.448 searched.

GPT-2 and SmolLM2 on C gain nothing: GPT-2's cold row with the switch off ran
at 57.95 and 57.96 ms, as fast as the searched rows. Each row's `check` is one
scalar of its first result that `worth_it` prints, the first step's loss or a weighted checksum of the first token's output; between the switch off
and on it agrees within 7.6e-7 relative, and within 1.3e-6 counting the
on-driver rows, which ran another search.

## A later run's compile

A later run with the switch on takes every selection from the cache, and its
compile still costs more than with the switch off: 42 to 50 ms for the C
transformer step, 41 to 67 ms for SmolLM2 on C, 0.56 to 0.58 s for GPT-2 on C,
and 2.0 to 2.1 s for the LLVM transformer step, whose kernel per output made
1,843 lookups. A cached run renders each stage as a kernel of its own, since a
stage's record is keyed by that source, reads and checks each record against
the moves, and renders the kernel again with the selections. `later_run.cpp`
times parts of GPT-2's apart, in an exclusive hold on a cache that holds every
selection (`later-run.txt`, median of 5): `Kernel::compile` takes 211 ms with
the switch off and 617 ms with it on; `kernel_program`, the stages rendered as
kernels of their own, takes 120 ms; rendering the requested kernel once takes
110 ms. Those two are estimates of the parts of the 406 ms between; the rest
was not timed apart. A record of the whole kernel would skip the stages'
renders and lookups, for a cost paid once a process; it is not worth a second
kind of record.

## LLVM programs

Card #109's subtask 1: LLVM compiled a function or training step as a kernel
per output, each recomputing what the outputs share. Since this change LLVM
runs them as one program, as C does. `results-llvm.csv` is one pass of the LLVM
rows at `8e9f5b01` (the change on main `e4c7480a`), against main's LLVM rows in
`results.csv`:

| Workload | Main: first compile | Programs: first compile | Main: step | Programs: step | Search on, first compile: main, programs |
|---|---:|---:|---:|---:|---:|
| transformer step | 21.1 to 21.4 s | 0.32 s | 1.865 to 1.879 ms | 0.164 to 0.165 ms | 91 to 93 s, 14.9 s |
| MNIST step | 0.51 to 0.54 s | 0.08 s | 4.60 to 4.75 ms | 1.76 to 1.93 ms | 5.9 to 6.1 s, 2.9 s |
| GPT-2 decode | 3.72 to 3.81 s | 3.74 s | 635 to 648 ms | 643 to 646 ms | 242 to 246 s, 246 s |
| SmolLM2 decode | refused: a resident function needed C | 0.72 s | | 52.8 to 53.0 ms | 33 s |

GPT-2's logits are one output, a kernel either way, so nothing changes there.
The transformer step on LLVM now runs in less than half the C step's time: its
kernels are microseconds long, and an LLVM kernel runs on the calling thread
without C's thread pool. The card's 417 s for a first search of the width-128
step on LLVM is gone with the kernel per output; the example's step, searched,
takes 14.9 s on LLVM against 26 to 28 s on C.

## The CUDA tuner against the search

`tune_vs_search.cpp M K N`: matmul(a[M,K], b[K,N]) + bias under `Default`, the
GPU time of 21 launches of the `Default` kernel, the tuner's selection and the
search's, timed in rotation in one process. The tuner reached `Measured` on all
six. On five its selection's time was within 0.72% of the `Default` kernel's, and
1.8% slower on 16x32x128 (3.58 against 3.52 us), where the search's selection
also ran 3.58. Its tiled candidate keeps the tile a `Default` stage has, so it
can gain only where `Default` plans none. The tuner's first call took 29 to
65 ms of wall time after the compile. The search took 1.4 to 4.3 s and found
11.26 against 13.31 us at 256^3 and 224.7 against 230.9 us at 1024^3. None of
the four models could use the tuner: programs refuse it, and GPT-2's decode,
one kernel, has 191 launches, past the 64 the tuner admits. So the tuner is
removed (`CudaTuneOptions`, the second pull request of #109).

## The example's loss with the search on

The example ends at a mean loss of 0.445 with the search on against 0.443 off
on anja's CPU, 0.461 against 0.443 on user1pc's, and 0.432 against 0.421 on
CUDA. `drift.cpp` trains the example's model the example's way under `Default`,
`Baseline` and the search on the CPU. The first step's loss matches a
double-precision host reference to a relative error of 5e-8 under all three, and after it 979
of 27,284 parameters differ between the searched and the `Default` step, by at
most 4.43e-5 of the largest parameter, against 6.76e-5 between `Default` and
`Baseline`, which add reduced sums in different orders. At step 500 the losses
are within 0.11% of each other (0.967231 under `Default` and searched,
0.968281 under `Baseline`), and then they drift: the mean loss ends at 0.443
under `Default`, 0.412 under `Baseline` and 0.395 searched. That is consistent
with rounding carried through 2,000 Adam steps: two valid sum orders end
0.031 apart, the search 0.048 from `Default`.

On CUDA (`drift-cuda.txt`) the first step's loss matches the reference to a
relative error of 1.3e-7 under all three, and the searched parameters differ from `Default`'s by
at most 4.16e-5 of the largest after it, against 7.50e-5 between `Default` and
`Baseline`. All three losses are 0.967231 at step 500 and then drift: the mean
loss ends at 0.421 under `Default`, 0.424 under `Baseline` and 0.374 searched.

## The CUDA driver's share of a first search

`compile_shim.c` preloaded into `worth_it mnist cuda on`: 314 NVRTC compiles took
9.3 s (median 20 ms, at most 225 ms) and 314 module loads 3.7 s (median 8 ms, at
most 117 ms) with the driver's cache empty, of a 19.1 s search; in a second
search with that cache filled, 297 loads took 0.3 s. That is the time inside
`cuModuleLoadDataEx`, where the driver compiles the PTX or finds it in its
cache; the shim does not split the two. A first search run with the driver's cache already holding a first
search's trials (the on-driver rows; the two searches need not try the same
plans) took 7 to 24% less time on the RTX 5070, and 45 to 53% less on the RTX
3060 Ti (`user1pc/`). The card's 720 s against 98 s was the example with
`--steps 20 --layers 1` before one module per CUDA program (#117); today's
default example takes 215 to 218 s cold and 187 to 202 s with the driver's
cache filled.

## NVRTC's flow callback

`flow_cost.cpp` under the exclusive quiet lock: a 20-line kernel compiled in
97.5 ms without the callback and 97.3 ms with it (median of 21, alternated), a
200-line one in 2,369 and 2,360 ms (7). A 2,000-line kernel stopped 1.46 s
after the start with a 200 ms limit and 10.3 s with a 5 s one; with no limit it
was still compiling when `timeout 590` stopped it, 591.5 s after the start, its
callback's deadline set at 10^6 s, so in effect none (`flow-uncapped.txt`, run
by `timeout 590 flow_cost 2000 0 1000000` in an exclusive hold).
