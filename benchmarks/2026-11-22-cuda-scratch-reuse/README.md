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
| `results-user1pc.txt`, `kernel-analysis-user1pc-*/` | this machine's run |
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

## Why the default changes

Sharing is applied only after the runtime regenerates the kernel's source from
its plan and finds it identical, and two bindings share only if the first's
last read comes before the second's producer (`docs/cuda.md`, "Scratch sharing
versus allocation retention"). The hardware suites pass with it on by default.
On the kernels with scratch left to share it takes 82 to 91% of their scratch
away and makes the small ones faster, for about 1 to 4 ms of compile; where
there is nothing to share it changes nothing.
