# CUDA kernels without a host copy of their inputs

Card #159. #141 (PR #255) moved CUDA programs, and so `jit()` functions, to
`version` checks. A CUDA kernel from `Kernel::compile` still kept a host copy of
every input and compared it with the input on every run. Now a kernel uploads
a bound tensor only when its `version` moved or its binding changed, as Nerve
and WebGPU kernels already did, and keeps no copy.

| File | What |
|---|---|
| `kernel_inputs.cpp` | the three cases below. Before each round it checks a NaN-poisoned output against a kernel that uploads every input on every run (`reuse_device_buffers = false`) and checks that the round's input change reached the output, and exits 1 otherwise |
| `run.sh` | runs each case on two builds, `BEFORE` and `AFTER`, alternating them, 3 processes per case and side, into `results.txt` with each process's peak host memory. Each process holds the quiet lock exclusively and the GPU lock |
| `results.txt` | its output |

```sh
BEFORE=OLD/build/release/intellect AFTER=build/release/intellect \
  benchmarks/2026-11-19-cuda-kernel-inputs/run.sh
```

anja: Ryzen 7 7800X3D (16 threads, DDR5), RTX 5070 (driver 595.99.02, NVRTC
12.8), GCC 15.2.0, release builds, default schedule. Before is main `31d045b`;
after is this change. Each process times 9 rounds of 16 runs; a row is the
median of its rounds, and the tables give the range of the three processes'
medians.

## Kernel: 16 float32 weights of 4096 x 4096 (1 GiB)

Each run writes its `[1, 4096]` input through `values()` and multiplies it
through all 16 weights, like a decode step.

| | Before | After |
|---|---|---|
| Per run | 38.93 to 38.98 ms | 2.977 to 2.980 ms |
| Upload (`CudaTimings::upload_ms`) | 35.93 to 35.98 ms | 0.013 ms |
| Kernels (`execution_ms`) | 2.96 to 2.97 ms | 2.95 ms |
| Peak host memory | 2.43 GiB | 1.43 GiB |

Before, the run was the comparison: 1 GiB against its copy in 35.9 ms, two
reads at 60 GB/s. After, a run takes as long as its kernels, and the 1 GiB
copy is gone from host memory.

## Span: the same kernel with layer 0's weight bound as a borrowed span

| | Before | After |
|---|---|---|
| Per run | 38.85 to 39.06 ms | 5.47 to 5.49 ms |
| Upload | 35.85 to 36.06 ms | 2.50 to 2.51 ms |

A span has no `version`, so every run uploads its 67 MB, at 27 GB/s. Before,
every run compared it, along with the other 1 GiB.

## Call: a `jit()` function given the same [16384, 4096] input (268 MB) on every call

The function's code is the same on both sides, so before and after measure
one path and show its spread.

| | Per call | Upload | Kernel |
|---|---|---|---|
| Input passed to each call, before | 12.37 to 12.47 ms | 11.31 to 11.41 ms | 1.02 ms |
| Input passed to each call, after | 12.22 to 12.53 ms | 11.16 to 11.47 ms | 1.02 to 1.03 ms |
| The tensor captured instead of passed | 1.07 to 1.08 ms | 0 | 1.06 ms |
| `memcmp` of 268 MB with a copy | 8.96 to 9.23 ms | | |

Since #255, a call uploads every input passed to it. Before #255 it compared
each with a pinned host snapshot and skipped an unchanged one; the `memcmp`
row, a comparison with a heap copy, stands in for that. So a caller that
passes the same large tensor every call pays about 11 ms of upload where it
paid about 9 ms of comparison, and no longer holds a second copy of the
input. That difference does not earn a change: a version check on call inputs
would extend the rule that a write through a kept span goes unseen to every
input a caller passes, and a tensor that stays the same between calls is what
capture is for. Captured, it costs no upload, and a call takes its kernel time.
`docs/cuda.md` says so under unchanged inputs.

## Stable Diffusion on CUDA still runs out of memory, before any input copy

`examples/webgpu/stable_diffusion.cpp --cuda` runs its UNet as one
`Kernel::compile` kernel, so its 3.4 GB of widened weights had a second host
copy from the first run. That copy was not what filled this machine's 29 GB.
With this change, under an 18 GB memory limit and no swap
(`systemd-run --user --scope -p MemoryMax=18G -p MemorySwapMax=0`), the
example printed `generated diffusor: 1228 stages in 0.6 s` and the kernel OOM
killer stopped it 78 s later at the limit, without `compiled diffusor`: the
memory goes to compiling the 1228-stage kernel, before its first run, where
the host copy used to be made.
