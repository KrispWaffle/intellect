# CUDA scratch reuse on by default

Card #29. `CudaJitOptions::reuse_scratch` and
`CompileOptions::cuda.reuse_scratch` let a kernel's scratch bindings share
memory when their lifetimes do not overlap, after the runtime has verified the
kernel's accesses. They were off by default, and the savings the card quoted
(attention 4.2 to 3.1 MB, the loss 3.1 to 2.1 MB at N=512) predate row groups
(PR #53) and PR #272, which changed what CUDA plans store. This measures again,
then turns sharing on by default.

| File | What |
|---|---|
| `training_step.cpp` | the example transformer (`examples/training/transformer.hpp`) with `reuse_scratch` off or on. It compiles the logits and the loss as one `Kernel` each and reports their scratch (`scratch_info()`), compile time and the median of 50 runs. The runtime fills the last run's output with `0xde` bytes before its launches, and that output must match a CPU compile of the same graph within 1e-4 relative, or the program exits 1. It then compiles an Adam step (`Optimizer::compile`) and reports each program stage's scratch with and without sharing, the device memory the step holds (`cuMemGetInfo`), its compile time, the median and 90th percentile of 50 steps, and a hash of the 50 losses |
| `results-user1pc.txt`, `kernel-analysis-user1pc-*/` | the RTX 3060 Ti run |
| `results-anja.txt`, `kernel-analysis-anja-*/` | the RTX 5070 run, as `run.sh` wrote it |
| `run.sh` | runs `examples/benchmarks/kernel_analysis` (`--cuda --require --samples 100`, N=512 and 1024), then `training_step.cpp` at two sizes with reuse off and on, 3 processes each, into `results-<host>.txt` and `kernel-analysis-<host>-<N>/`. Each process holds the quiet lock exclusively and the GPU lock |

```sh
BUILD=build/release benchmarks/2026-11-22-cuda-scratch-reuse/run.sh
```

user1pc: Intel Core i7-12700, RTX 3060 Ti (driver 575.57.08), NVRTC 12.9,
GCC 13.3, release build. Times are milliseconds, the median of 3 processes.

## kernel_analysis: nothing left to share

In every case, at N=512 and at N=1024, sharing leaves physical scratch equal
to logical scratch, and GPU medians match within 0.2%. Attention now has one
2 MiB scratch buffer at N=512 (8 MiB at 1024), so the savings the card quoted
are gone. The `compile_ms` column does not compare the variants: the
`default-reuse` kernel has the same source as `default` and compiles after it,
so NVRTC finds it in its cache.

| Case, N=512 | Stages | Scratch, default | Scratch, default-reuse |
|---|---|---|---|
| matmul, norm | 1 | 0 | 0 |
| attention, attention_exp_log_softmax | 3 | 2.00 MiB | 2.00 MiB |
| loss | 3 | 0 | 0 |
| embedding | 3 | 2.00 MiB | 2.00 MiB |
| embedding_onehot | 2 | 1.00 MiB | 1.00 MiB |

## The transformer's kernels: most of their scratch

The example transformer's logits and loss, each compiled as one kernel, keep
dozens of stage outputs in scratch, and most lifetimes end early.

| Kernel | Launches | Scratch off | Scratch on | Run off | Run on | Compile off | Compile on |
|---|---|---|---|---|---|---|---|
| logits, width 128, context 64, 2 layers | 43 | 1.76 MiB | 0.31 MiB | 0.249 | 0.227 | 105 | 106 |
| loss, same | 50 | 1.77 MiB | 0.31 MiB | 0.264 | 0.240 | 37 | 39 |
| logits, width 256, context 128, 4 layers | 79 | 13.5 MiB | 1.25 MiB | 1.088 | 1.083 | 148 | 155 |
| loss, same | 86 | 13.5 MiB | 1.25 MiB | 1.104 | 1.098 | 81 | 85 |

## The training step: no scratch at all

| Adam step | Stages | Scratch off / on | Device memory | Step off | Step on | Compile off | Compile on |
|---|---|---|---|---|---|---|---|
| width 128, context 64, 2 layers | 305 | 0 / 0 | same | 2.796 | 2.810 | 80 | 82 |
| width 256, context 128, 4 layers | 557 | 0 / 0 | same | 19.14 | 19.00 | 185 | 186 |

Every stage of a program is a one-stage kernel, so it has no scratch, and the
50 losses hash the same with sharing on and off. Asking a program for sharing
only cost the verification, which regenerates each stage's source: 187 against
202 ms for the 4-layer step's compile when programs still asked for it
(`results-user1pc-programs-verified.txt`). Programs no longer ask, so the
compile times above match.

## RTX 5070

anja: Ryzen 7 7800X3D, RTX 5070 (driver 595.99.02), release build of the
same commit, the same `run.sh`. Another thread was building: the one-minute
load was 2.0 at the start and 1.3 at the end (`results-anja.txt`). The run
times below are GPU-bound, and each side's three processes agree within
0.003 ms, so that load does not separate on from off.

- Scratch is the same as on the RTX 3060 Ti in every row: `kernel_analysis`
  has nothing to share at N=512 or 1024, the transformer's kernels go from
  1.76 to 0.31 MiB and from 13.5 to 1.25 MiB, and the Adam steps have none.
- Run time does not change. The 9% the RTX 3060 Ti gained on the small
  kernels does not show here.

| Kernel | Run off | Run on | Compile off | Compile on |
|---|---|---|---|---|
| logits, width 128, context 64, 2 layers | 0.122 | 0.122 | 660 | 663 |
| loss, same | 0.128 | 0.128 | 621 | 617 |
| logits, width 256, context 128, 4 layers | 0.521 | 0.521 | 1423 | 1404 |
| loss, same | 0.529 | 0.528 | 1374 | 1361 |

| Adam step | Step off | Step on | Compile off | Compile on |
|---|---|---|---|---|
| width 128, context 64, 2 layers | 1.721 | 1.705 | 1241 | 1234 |
| width 256, context 128, 4 layers | 8.909 | 8.925 | 2800 | 2797 |

`kernel_analysis` GPU medians match within 1.4% (attention at N=512), with the
same scratch layout on both sides. As on the RTX 3060 Ti, each shape's first
process ran with reuse off on a driver cache that had not seen it (1.1 to 4.7 s)
and is left out of the compile medians. Compiles take about six times as long
as on the RTX 3060 Ti with sharing on and off alike; that difference is not
this option's, and this run does not explain it. The RTX 5070's 48 MB L2 holds
the small kernels' 1.76 MiB of scratch either way, where the RTX 3060 Ti's
4 MB may not, which would account for the speedup showing on only one of them
(a guess, not measured).

## Why the default changes

The default rests on memory, measured the same on both GPUs. Sharing takes 82
to 91% of the scratch away from the kernels that have scratch left to share,
and changes nothing where there is none. Run time is no worse on either GPU:
the RTX 3060 Ti ran the small kernels about 9% faster, and the RTX 5070 ran
them the same. Compile time moves by under 4 ms on the RTX 3060 Ti and within
noise on the RTX 5070.

Sharing is applied only after the runtime regenerates the kernel's source from
its plan and finds it identical, and two bindings share only if the first's
last read comes before the second's producer (`docs/cuda.md`, "Scratch sharing
versus allocation retention"). The hardware suites pass with it on by default.
