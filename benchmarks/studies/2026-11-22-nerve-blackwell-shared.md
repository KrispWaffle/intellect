# Nerve: shared memory on Blackwell, as libcuda sizes it

For #130. With task chasing on, the RTX 5070's descriptors still differ from
libcuda's in one field the RTX 3060 Ti's do not: each block's shared memory.
In `descriptors-same-kernel-rtx5070.txt` libcuda gives each mean-kernel block
1,536 bytes (`SHARED_MEMORY_SIZE_SHIFTED7` 0xc) and Nerve 2,560 (0x14). On the
RTX 3060 Ti both give 1,536.

## Why

The driver reserves 1 KiB at the start of every block's shared memory. Code
for sm_86 places a kernel's variables from offset 0 of its own window, and its
`.nv.shared.<kernel>` section holds only them: 512 bytes for the mean kernel's
`float part[128]`. Code for sm_90 and later places them after the
reservation, and the section holds both. NVRTC with Nerve's options gives:

| Kernel | sm_86 section | sm_90, sm_100, sm_120 section |
|---|---:|---:|
| no shared variables, alone in its file | none | none |
| no shared variables, beside kernels that have some | 0 | 0x400 |
| `float part[128]` (the mean kernel) | 0x200 | 0x600 |
| `float t[2048]` | 0x2000 | 0x2400 |

The sm_120 code for `t[2048]` addresses it from 0x400 (`UMOV UR4, 0x400`).
Every such cubin also has a `.nv.shared.reserved.0` section; sm_75 and sm_89
cubins have none. Nerve added the 1 KiB reservation to the section's size, so
on Blackwell it counted the reservation twice.

The cubin reader (`src/backends/nerve/cubin.cpp`) now takes the reservation
out of each kernel's section when the cubin has a `.nv.shared.reserved`
section, so `static_shared_bytes` is the kernel's own variables on every
target, and a launch asks for the reservation once: 1 KiB for a kernel
without shared variables, and 1,536 bytes for the mean kernel, which is what
libcuda's RTX 5070 descriptors give the add-one and mean kernels.
`nerve.unit` checks a 1,024-byte array for both targets; without the change it
reads 2,048 on sm_120 and fails.

## Results

RTX 5070 (Ryzen 7 7800X3D, driver 595.99.02), at `818b1d2`, the same code as
this head, on a just-restarted idle machine (one-minute load 1.00 at the start
of pass 1). Medians of three passes, in µs per call, with the three pass
medians in brackets (`passes-rtx5070.txt`, `summary-rtx5070.txt`):

| Case | 1 KiB extra, as before | As libcuda sizes it |
|---|---:|---:|
| 64 add-one launches | 42.95 (42.95, 42.95, 43.06) | 42.97 (42.97, 42.94, 43.04) |
| 64 mean launches | 105.69 (105.34, 105.69, 105.71) | 105.70 (105.70, 105.69, 105.70) |
| Adam step | 56.15 (55.73, 56.15, 56.47) | 56.07 (56.16, 55.78, 56.07) |
| Adam step, program `run()` | 54.83 (54.45, 54.83, 55.17) | 54.74 (54.83, 54.48, 54.74) |

- **No timing moves.** Each difference is smaller than the spread between one
  setting's own passes. For the mean chain that was expected, since its 12
  blocks of 128 threads fill an SM's threads either way; that the step does
  not move either suggests none of its kernels is limited by shared memory
  (inferred from the timings, not profiled).
- **It is kept as a correction.** Nerve now asks for the shared memory the
  code uses, as libcuda does. The RTX 5070's descriptors now differ from
  libcuda's only where the RTX 3060 Ti's do, and in
  `FREE_CTA_SLOTS_EMPTY_SM`, which made no difference
  ([task chasing](2026-11-22-nerve-task-chasing.md#results)).
- No stale read in 8.39e10 checks with Nerve's settings; the control read
  252,699,367 (`stress-rtx5070.txt`). Every round matched the host bit for
  bit, all 2,750 losses of every step run equal CUDA's, and the Nerve tests
  and `nn.resident_training.nerve` passed (`tests-rtx5070.txt`).

## Reproduce

```sh
cmake --preset release -DINTELLECT_ENABLE_CUDA=ON
cmake --build --preset release --parallel 4 --target intellect_core
benchmarks/2026-11-22-nerve-task-chasing/run.sh build/release out NERVE_EXTRA_SHARED=1024 NERVE_EXTRA_SHARED=0
```

`NERVE_EXTRA_SHARED=1024` gives every block the 1 KiB Nerve asked for before
this change, so the two settings compare the old and new descriptors in one
build ([`run.sh`](2026-11-22-nerve-task-chasing.md#reproduce),
[`knobs.py`](https://github.com/KrispWaffle/intellect/blob/bench-archive-2026-11/benchmarks/2026-11-22-nerve-chain-barrier/knobs.py)).
