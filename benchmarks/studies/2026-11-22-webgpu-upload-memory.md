# Host memory during a WebGPU kernel's first upload

Card #171. `intellect benchmarks/suite/diffusion.cpp --device webgpu` peaked
at 10.3 GB of host memory for a UNet with 3.4 GB of float32 weights. Each
`QueueWriteBuffer` copies its bytes into a Dawn staging buffer that Dawn
frees only after the GPU has run the copy, and a kernel's first run queued
every weight before it submitted. Now `write_buffer` submits and waits for
the queue whenever 64 MiB of writes are in flight.

| File | What |
|---|---|
| `memtrace.py` | runs a command and samples its process tree every 50 ms: VmRSS split into anonymous, file and shared memory, VmHWM, and the machine's used memory (`MemTotal - MemAvailable`) against its value at the start |
| `upload_probe.cpp` | a kernel's first run over 16 inputs of 64 MB (1 GiB): VmHWM before and after it, and how long it took |
| `results-budget.txt` | the probe at four budgets, from a build with a temporary variable for the budget |
| `run.sh` | the diffusion suite program under `memtrace.py` twice per build and the probe three times per build, alternating `BEFORE` and `AFTER`, into `results.txt` and `trace-*.tsv` |

```sh
INTELLECT_DAWN=path/to/libwebgpu_dawn.so benchmarks/2026-11-22-webgpu-upload-memory/run.sh OLD_CHECKOUT .
```

anja: Ryzen 7 7800X3D, 29 GB, RTX 5070 (driver 595.99.02), Dawn
`v20261016.190333` on Vulkan, GCC 15.2, release builds. Before is main
`2390260` (with `benchmarks/2026-11-22-wgsl-buffer-cap/cap.patch`, which
changes nothing unless its variable is set); after is this change. Each run
held the quiet lock exclusively and the GPU lock.

## Where the copies were

Main, from `trace-before-2.tsv`, in GB:

| Moment | RssAnon | RssFile | RssShmem | VmRSS | Machine's used memory, over start |
|---|---|---|---|---|---|
| Before the first run of the step | 3.46 | 0.22 | 0.03 | 3.71 | 3.51 |
| End of its uploads | 3.46 | 3.44 | 3.25 | 10.15 | 6.79 |
| After the GPU ran the copies | 3.46 | 0.28 | 0.08 | 3.81 | 3.59 |

The weights are the 3.46 GB of anonymous memory, and they never change. The
file and shared columns rise together during the uploads and fall when the
GPU has run them: that is Dawn's staging. The machine's used memory rises by
3.3 GB during the uploads, one copy, so VmRSS counts each staging page twice,
once as file memory and once as shared memory. The "three copies" the card
saw in VmHWM are two in RAM.

After the first run the process holds 3.81 GB, 0.1 GB more than before it.
Neither kernels nor programs keep a host copy of an uploaded input: a kernel
records each input's tensor and `version`, and a program its upload flags and
versions.

## After

| | Before | After |
|---|---|---|
| Peak VmHWM, diffusion suite program | 10.28 GB, 10.28 GB | 3.90 GB, 3.94 GB |
| Peak machine's used memory, over start | 7.1 GB, 6.8 GB | 3.7 GB, 3.6 GB |
| `unet-step`, median of 15 steps after 3 warm-ups | 0.234, 0.219 s | 0.233, 0.233 s |
| Probe: VmHWM rise over 1 GiB | 2051, 2052, 2051 MB | 255, 256, 256 MB |
| Probe: first run | 352.7, 347.5, 353.0 ms | 345.6, 341.0, 345.1 ms |

The timed steps come after the warm-ups, so the weights stay on the GPU and
each step uploads only its 64 KB latent; the step does not measure this
change, and its median differs from process to process. The probe
times a first run: over 1 GiB of inputs it took 341 to 346 ms with the change
and 348 to 353 ms without it.

## The budget

With a temporary environment variable for the budget, three rounds of the
probe gave (VmHWM rise, first run; `results-budget.txt`):

| Budget | Rise | First run |
|---|---|---|
| 16 MiB | 64 MB | 337 to 353 ms |
| 64 MiB | 256 MB | 322 to 327 ms |
| 256 MiB | 640 MB | 320 to 321 ms |
| 1024 MiB | 2050 MB | 318 to 321 ms |
| main | 2050 MB | 327 to 330 ms |

In each round 64 MiB took 3 to 8 ms (1 to 2%) longer than 1024 MiB, which
never drains here, and 16 MiB 5 to 11% longer. 64 MiB holds a quarter of what
256 MiB does. The draining needed the empty `QueueSubmit`: waiting on
`OnSubmittedWorkDone` alone left the staging allocated, because the writes
had not been submitted.

## The check

`webgpu.hardware` fails on Linux when a kernel's first run over 1 GiB of
inputs raises the process's peak memory by 512 MB or more. On main it fails
with `raised peak memory by 2047 MB, under 512`. The bound is relative to one
run rather than a peak for a whole program, so it does not depend on what
else the process holds, and its margins (256 MB with the change, 1024 MB or
more without it) hold whether a driver counts a staging page once or twice.
A peak bound on the suite program would depend on the driver's accounting
and on the suite's other allocations, so this directory records the suite's
peak instead.
