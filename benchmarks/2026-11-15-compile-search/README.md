# What searching every compile costs and gains on a transformer

Card #97: with `BEAM` or `set_compile_search` on, every compile searches its
kernels' schedules and stores the selections, so a later run of the same
program finds them in the cache. This directory measures that on the
transformer of `examples/training/transformer.cpp` at context 64, width 128,
4 heads and 2 layers (vocabulary 64), `Default` schedules, as an Adam
training step (`Optimizer::compile`, one program) and as an inference
program (`jit()` of the logits).

| File | Holds |
|---|---|
| `compile_search.cpp` | one process: build the step, time its compile and first result, then its steps |
| `run_passes.sh` | two passes; each runs every case four times in processes of their own: off in a fresh cache directory (cold), off again in it (warm), on in a fresh directory (first) and on again in it (later). Each run holds the machine's quiet lock exclusively, and CUDA runs the GPU lock |
| `results.csv` | every run |
| `passes.log` | each run's exit status and load average |

Ryzen 7 7800X3D (16 threads, all used), RTX 5070, Linux, a Release build with
GCC 15.2.0, beam 2 and the other `ScheduleSearchOptions` defaults (no budget).
`compile` is the time from building the step to its first result, which
includes the search. `step` is the median of 5 rounds of 20 steps after 3
warm-up steps. The directory holds the JIT's module cache on the CPU, so a
warm run also finds its C modules; CUDA has no such cache here, so its cold
and warm runs compile alike.

## Results

Both passes, pass 1 / pass 2.

| Device, program | Run | Compile s | Step ms | Kernels searched | From the cache | Plans measured |
|---|---|---|---|---:|---:|---:|
| CPU, training step | off, cold | 2.59 / 2.59 | 2.593 / 2.652 | 0 | 0 | 0 |
| | off, warm | 0.071 / 0.071 | 2.648 / 2.629 | 0 | 0 | 0 |
| | on, first | 108 / 106 | 2.506 / 2.543 | 117 | 0 | 1461 / 1443 |
| | on, later | 0.121 / 0.125 | 2.517 / 2.518 | 117 | 117 | 0 |
| CPU, inference | off, cold | 0.906 / 0.902 | 0.914 / 0.969 | 0 | 0 | 0 |
| | off, warm | 0.024 / 0.024 | 0.858 / 0.905 | 0 | 0 | 0 |
| | on, first | 40.6 / 39.9 | 0.919 / 0.872 | 41 | 0 | 510 / 505 |
| | on, later | 0.040 / 0.038 | 0.992 / 0.970 | 41 | 41 | 0 |
| CUDA, training step | off, cold | 4.51 / 4.49 | 1.764 / 1.765 | 0 | 0 | 0 |
| | off, warm | 4.50 / 4.48 | 1.764 / 1.763 | 0 | 0 | 0 |
| | on, first | 132 / 131 | 1.743 / 1.748 | 107 | 0 | 2620 / 2651 |
| | on, later | 4.55 / 4.63 | 1.749 / 1.731 | 107 | 107 | 0 |
| CUDA, inference | off, cold | 1.65 / 1.07 | 0.148 / 0.149 | 0 | 0 | 0 |
| | off, warm | 1.06 / 1.06 | 0.148 / 0.149 | 0 | 0 | 0 |
| | on, first | 43.7 / 34.5 | 0.155 / 0.150 | 24 | 0 | 553 / 524 |
| | on, later | 1.09 / 1.08 | 0.147 / 0.147 | 24 | 24 | 0 |

**Cost.** The first run with the switch on searches every kernel with moves:
117 of the CPU training step, 107 of the CUDA one, 41 and 24 of the inference
programs. That takes 1.8 and 2.2 minutes for the training step and 35 to 44 s
for inference. A later run finds every kernel in the cache, measures nothing,
and compiles in 0.12 s on the CPU against 0.07 s with the switch off (0.04
against 0.02 s for inference), and in the same time as with it off on CUDA.

**Gain.** Small on this model. The CPU training step takes 2.52 ms with the
selections against 2.59 to 2.65 ms without, about 4% less; the CUDA training
step 1.73 to 1.75 ms against 1.76 ms, about 1% less. Inference shows no
difference beyond the spread of two passes on either device.

Why so little is inferred, not measured: the step runs at least 117 kernels
(CPU) or 107 (CUDA) in 1.8 to 2.6 ms, so a kernel takes under 25 us on
average. At that size most of a kernel's time is dispatch to the CPU
threads or the launch, which no schedule changes, and the `Default` recipe
already gives the larger matmuls the lanes or tiles the search would select.
The [measured selections](../../docs/performance.md#measured-selections) show
where the search gains more: larger kernels, and `Baseline` plans.
