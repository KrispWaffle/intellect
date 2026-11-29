# What searching every compile costs and gains on a transformer

Card #97: with `BEAM` or `set_compile_search` on, every compile searches its
kernels' schedules and stores the selections, so a later run of the same
program finds them in the cache. This directory measures that on the
transformer of `examples/training/transformer.cpp`: the example itself, the
command the docs give, and a larger model as an Adam training step
(`Optimizer::compile`) and an inference program (`jit()` of the logits).

All numbers here were taken before #185 retuned `default_recipe`, on the
`Default` plans of main at 3ca1ea6. The plans the search starts from have
changed since; what a search costs depends mostly on how many stages it
searches, which they did not change. They also predate the store rule (#272), the
`CudaWalk` move (#280), parallel trial compiles (#291) and the clang-only JIT
(#303); `benchmarks/2026-11-26-search-worth-it` has
the search measured on today's main.

| File | Holds |
|---|---|
| `run_example.sh`, `example-pass1.csv`, `example-pass2.csv` | the example, as the docs run it and with `--steps 20 --layers 1`, off, on for the first time and on again |
| `compile_search.cpp`, `run_passes.sh`, `results.csv`, `passes.log` | the larger model's training step and inference program on C, LLVM and CUDA, two passes |
| `stability.cpp`, `stability.txt` | the example's two single kernels searched twice, each stage's selection |
| `stage_ties.cpp`, `stage-ties.csv`, `transformer_model.inc` | the stages the two searches selected differently, timed against their requested plans |

Ryzen 7 7800X3D (16 threads, all used), RTX 5070, Linux, a Release build with
GCC 15.2.0, beam 2 and the other `ScheduleSearchOptions` defaults (no
budget). Every run is a process of its own holding the machine's quiet lock
exclusively (and the GPU lock on CUDA), with the rounds fixed beforehand.

## The documented command

`BEAM=2 intellect examples/training/transformer.cpp`, the example's 2000
steps of a model of width 32 and 2 layers, and the shorter
`--steps 20 --layers 1`. Each case starts from empty JIT and schedule caches;
"later" runs again on the caches the first run filled. Seconds for the whole
process, the C++ file compiled beforehand. Pass 2; on the CPU pass 1's first
runs took within 2% of these:

| Device | Arguments | Off | On, first run | On, later run |
|---|---|---:|---:|---:|
| CPU | default | 4.5 s | 141 s | 1.3 s |
| CPU | `--steps 20 --layers 1` | 2.9 s | 78 s | 0.36 s |
| CUDA | default | 7.4 s | 187 s | 8.6 s |
| CUDA | `--steps 20 --layers 1` | 3.4 s | 98 s | 4.0 s |

Pass 1 ran the CUDA cases first on this machine, with the CUDA driver's own
cache of compiled code empty, and took 51.7 s off and 720 s on for
`--steps 20 --layers 1`: the driver compiled every trial's PTX. Run again with
that cache filled, the same case took 3.4 s and 103 s.

Before the change, a search of a kernel of several stages compiled and timed
the whole kernel for each move of each stage. The example's two single
kernels, 49 and 55 stages with `--layers 1`, then took 209 to 231 s and 368 s
to search (`stability.cpp`'s first version, with other builds on the
machine), and the verifier of #97 measured 920 s for the whole command. Now
each stage is searched as a kernel of its own, as a program's stages are:
16 to 18 s for each of the two kernels.

## The larger model

Context 64, width 128, 4 heads, 2 layers, vocabulary 64. On C and CUDA the
training step and the inference program are each one program; on LLVM each
output is a kernel of many stages. `compile` is the time from building the
step to its first result, which includes the search; `step` is the median of
5 rounds of 20 steps after 3 warm-up steps. "Searched" counts kernels with
moves; on LLVM the training step's outputs share most of their stages, so
the cache answers most of them within the first compile.

Pass 1 / pass 2:

| Device, program | Run | Compile s | Step ms | Searched | From the cache | Plans measured |
|---|---|---|---|---:|---:|---:|
| C, training step | off, cold | 2.62 / 2.59 | 2.684 / 2.615 | 0 | 0 | 0 |
| | off, warm | 0.070 / 0.069 | 2.609 / 2.538 | 0 | 0 | 0 |
| | on, first | 106 / 108 | 2.561 / 2.509 | 117 | 0 | 1437 / 1449 |
| | on, later | 0.106 / 0.104 | 2.461 / 2.472 | 117 | 117 | 0 |
| C, inference | off, cold | 0.912 / 0.902 | 0.892 / 0.929 | 0 | 0 | 0 |
| | off, warm | 0.024 / 0.024 | 0.845 / 0.835 | 0 | 0 | 0 |
| | on, first | 39.9 / 39.3 | 0.933 / 0.887 | 41 | 0 | 499 / 495 |
| | on, later | 0.035 / 0.036 | 0.831 / 0.801 | 41 | 41 | 0 |
| LLVM, training step | off, cold | 22.0 / 21.9 | 92.95 / 92.84 | 0 | 0 | 0 |
| | off, warm | 1.08 / 1.08 | 93.43 / 93.34 | 0 | 0 | 0 |
| | on, first | 419 / 417 | 90.12 / 89.57 | 1843 | 1377 | 5317 / 5308 |
| | on, later | 5.57 / 5.58 | 90.05 / 89.77 | 1843 | 1843 | 0 |
| LLVM, inference | off, cold | 0.437 / 0.432 | 1.947 / 1.951 | 0 | 0 | 0 |
| | off, warm | 0.025 / 0.026 | 1.921 / 1.942 | 0 | 0 | 0 |
| | on, first | 31.4 / 31.3 | 1.899 / 1.874 | 41 | 0 | 434 |
| | on, later | 0.123 / 0.124 | 1.896 / 1.896 | 41 | 41 | 0 |
| CUDA, training step | off, cold | 4.52 / 4.49 | 1.754 / 1.750 | 0 | 0 | 0 |
| | off, warm | 4.48 / 4.48 | 1.761 / 1.770 | 0 | 0 | 0 |
| | on, first | 126 / 140 | 1.749 / 1.748 | 107 | 0 | 2448 / 2785 |
| | on, later | 4.58 / 4.60 | 1.748 / 1.748 | 107 | 107 | 0 |
| CUDA, inference | off, cold | 1.07 / 1.07 | 0.148 / 0.147 | 0 | 0 | 0 |
| | off, warm | 1.07 / 1.06 | 0.148 / 0.147 | 0 | 0 | 0 |
| | on, first | 37.3 / 37.1 | 0.156 / 0.155 | 24 | 0 | 582 / 596 |
| | on, later | 1.08 / 1.09 | 0.147 / 0.146 | 24 | 24 | 0 |

**Cost.** The first run searches every kernel with moves: 106 to 108 s for
the C training step, 126 to 140 s on CUDA, 417 to 419 s on LLVM, where the
step is a kernel per output, and 31 to 40 s for the inference programs. A
later run takes every selection from the cache and compiles in 0.1 s on C
and LLVM inference, 5.6 s for the LLVM step, and as long as with the switch
off on CUDA.

**Gain.** Small on this model. The C training step takes 2.46 to 2.47 ms
with the selections against 2.54 to 2.61 ms warm without them, 3 to 6% less;
the LLVM step 89.8 to 90.1 ms against 93.3 to 93.4 ms, 4% less; the CUDA
step and every inference program the same within the spread of two passes.
The CUDA inference program's first run times its steps 5% slower than its
later runs, which run the same selections in a fresh process.

Why so little is inferred, not measured: the C and CUDA steps run their
kernels in under 25 us each on average, mostly dispatch and launch, which no
schedule changes, and the `Default` recipe already gives the larger matmuls lanes or
tiles.

## Two searches of the same kernels

`stability.cpp` searches the example's two single kernels twice, each time
with empty caches. With the search's confirming batch of seven samples (#98),
the two runs selected the same schedule for 95 of the 104 stages. Timed in
20 batches against their requested plans (`stage-ties.csv`), both choices of
each of the other 9 stages were as fast as or faster than the requested
plan, at 0.73 to 1.002 of its time: ties between two faster plans, or gains
of 2 to 7% that one run confirmed and the other did not.
