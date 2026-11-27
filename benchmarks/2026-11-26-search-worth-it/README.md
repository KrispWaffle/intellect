# Is the compile search worth its cost?

Card #109. `BEAM=N` or `set_compile_search` searches every kernel's schedule
when it compiles (#97). Every number on the card predated the `Default`
retunes (#185), the store rule (#272), the `CudaWalk` move (#280), parallel
trial compiles (#291) and the clang-only JIT (#303). This measures the search
on today's main against the switch off, on the four models of
`benchmarks/suite`, and the other costs the card named.

The answer, with the numbers, is in `docs/performance.md`, "Is it worth
turning on?": rarely. On C a training step gets 2 to 18% faster for a first
compile of 3 to 30 s; on CUDA steps gain 0.5 to 2% for a first compile of
15 s to 4.5 minutes.

| File | Holds |
|---|---|
| `worth_it.cpp` | one row per process: a workload at the suite's shapes (the example transformer's Adam step, the MNIST step at batch 128, GPT-2 124M decode at context 64, SmolLM2-360M decode at context 512, random weights), on C, LLVM or CUDA, with the switch off or on (beam 2) |
| `run_passes.sh` | each workload and backend in three exclusive holds of the quiet lock (and the GPU lock on CUDA): the first search alone; the switch off cold, then off and on twice alternated for the step times; then, on CUDA, a first search with the driver's cache already filled. Caches are per row, through `XDG_CACHE_HOME` and `CUDA_CACHE_PATH`, so the machine's `~/.nv` is never read |
| `results.csv` | anja, pass 1 |
| `user1pc/results-run1.csv`, `user1pc/results-run2.csv` | user1pc, two runs of part of a pass (the example and MNIST, then MNIST and the transformer) |
| `tune_vs_search.cpp`, `tune-vs-search.txt` | the CUDA first-run tuner (`CudaTuneOptions`) against the search on six matmul kernels |
| `drift.cpp`, `drift-cpu.txt` | why the example ends at another loss with the search on |
| `compile_shim.c`, `compile-shim-mnist-cuda.txt` | an `LD_PRELOAD` library that times every NVRTC compile and CUDA module load, and its counts for a first CUDA search of the MNIST step |
| `flow_cost.cpp`, `flow-cost.txt` | what NVRTC's flow callback, which `compile_timeout` installs, costs a compile, and how late it stops one |

anja: AMD Ryzen 7 7800X3D (16 threads), RTX 5070 (driver 595), clang 21,
NVRTC 12.8, a Release build of main `e4c7480a`. user1pc: Intel Core i7-12700
(20 threads, AVX2 only), RTX 3060 Ti (driver 575), clang 18.1.3, CUDA 12.9.86,
the same commit. Each row is a process of its own; `compile_s` runs from
building the step or kernel to its first result, and `step_ms` is the median
of 15 samples after 3 warm-ups (a sample is 10 training steps or one token).
`load1` is the machine's load average when the row started and `gpu` the GPU's
utilization and memory in use as nvidia-smi read them inside the hold.

```sh
INTELLECT=build/release/intellect WORK=$PWD/build/worth-it OUT=$PWD/results.csv \
  benchmarks/2026-11-26-search-worth-it/run_passes.sh
```

## anja, pass 1

Seconds of first compile, median step time; "on, later" reuses the caches the
first search filled, "on-driver" a first search with only the driver's cache
filled.

| Workload, backend | Off: first compile | On: first compile | On-driver | Off: step | On: step |
|---|---:|---:|---:|---:|---:|
| transformer step, C | 0.72 | 27.6 | | 0.415, 0.406 ms | 0.360, 0.348 ms |
| transformer step, LLVM | 21.4 | 93.2 | | 1.879, 1.872 ms | 1.765, 1.767 ms |
| transformer step, CUDA | 1.99 | 138.7 | 117.8 | 0.965, 0.962 ms | 0.961, 0.957 ms |
| MNIST step, C | 0.12 | 2.8 | | 0.339, 0.331 ms | 0.326, 0.327 ms |
| MNIST step, LLVM | 0.54 | 6.1 | | 4.60, 4.70 ms | 4.44, 4.57 ms |
| MNIST step, CUDA | 0.46 | 19.4 | 14.7 | 0.357, 0.357 ms | 0.356, 0.354 ms |
| GPT-2 decode, C | 1.42 | 81.2 | | 60.1, 58.5 ms | 57.9, 58.0 ms |
| GPT-2 decode, LLVM | 3.81 | 241.8 | | 644, 648 ms | 561, 558 ms |
| GPT-2 decode, CUDA | 8.22 | 229.5 | 177.4 | 5.62, 5.64 ms | 5.60, 5.60 ms |

The documented command, `BEAM=2 intellect examples/training/transformer.cpp`,
in process seconds: CPU 2.0 cold and 1.03 to 1.05 warm with the switch off,
44.5 first and 1.08 to 1.10 later with it on; CUDA 5.7 and 4.17 to 4.18 off,
215 first, 187 with the driver's cache filled, and 4.19 to 4.20 later.

GPT-2 on C gains nothing: its cold row with the switch off ran at 57.95 ms, as
fast as the searched rows. Every row's first result (`check`) agrees between
the switch off and on to within 3e-7 relative on every workload.

SmolLM2-360M decode and a second pass were stopped when the machines were
needed for other work; they are listed on card #109.

## The CUDA tuner against the search

`tune_vs_search.cpp M K N`: matmul(a[M,K], b[K,N]) + bias under `Default`, the
GPU time of 21 launches of the `Default` kernel, the tuner's selection and the
search's, timed in rotation in one process. The tuner reached `Measured` on all
six and its selection ran in the `Default` kernel's time, within 1%: its tiled
candidate is the tile `Default` already plans. It cost 29 to 65 ms on the first
call. The search took 1.4 to 4.3 s and found 11.26 against 13.31 us at 256^3
and 224.7 against 230.9 us at 1024^3. Programs, which every model here is,
refuse the tuner. So the tuner is removed (`CudaTuneOptions`, the second pull
request of #109).

## The example's loss with the search on

The example ends at a mean loss of 0.445 with the search on against 0.443 off
on anja's CPU, 0.461 against 0.443 on user1pc's, and 0.432 against 0.421 on
CUDA. `drift.cpp` trains the example's model the example's way under `Default`,
`Baseline` and the search on the CPU. The first step's loss matches a
double-precision host reference within 3e-8 under all three, and after it 979
of 27,284 parameters differ between the searched and the `Default` step, by at
most 4.4e-5 of the largest parameter, against 6.8e-5 between `Default` and
`Baseline`, which add every sum in a different order. The losses agree to three
digits through step 500 and then drift: the mean loss ends at 0.443 under
`Default`, 0.412 under `Baseline` and 0.395 searched. That is rounding carried
through 2,000 Adam steps, as large between two valid sum orders as with the
search.

## The CUDA driver's share of a first search

`compile_shim.c` preloaded into `worth_it mnist cuda on`: 314 NVRTC compiles took
9.3 s (median 20 ms, at most 225 ms) and 314 module loads 3.7 s (median 8 ms, at
most 117 ms) with the driver's cache empty, of a 19.1 s search; with its cache
filled the loads took 0.3 s. The on-driver rows above put the driver's share of
a first CUDA search at 13 to 24%. The card's 720 s against 98 s predates one
module per CUDA program (#117) and is no longer the case.

## NVRTC's flow callback

`flow_cost.cpp` under the exclusive quiet lock: a 20-line kernel compiled in
97.5 ms without the callback and 97.3 ms with it (median of 21, alternated), a
200-line one in 2,369 and 2,360 ms (7). A 2,000-line kernel, which takes more
than two minutes, stopped 1.46 s after the start with a 200 ms limit and 10.3 s
with a 5 s one.
