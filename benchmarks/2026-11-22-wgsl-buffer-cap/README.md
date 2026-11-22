# What the 8-buffer WGSL cap costs native Dawn

Card #120. The planner caps a WGSL stage at 8 storage buffers, the number
every browser allows (`cap_wgsl_reads` in `src/compiler/schedule.cpp`).
Native Dawn runs the same plans, so a stage that would bind more runs as two
or more there. This measures which plans the cap changes and what that costs
on the RTX 5070, whose Dawn device allows 16 buffers per stage.

| File | What |
|---|---|
| `cap.patch` | for this experiment only: reads the cap from `INTELLECT_EXP_WGSL_READS` instead of 7, and prints `EXP cap split` to stderr each time the cap splits a stage |
| `sweep.cpp` | plans every shared numeric, schedule, strict, lane and one-output case, the gradients of an MLP, layer norm, RMS norm, attention, five convolutions and four pools, PR #201's binding cases and two large wide graphs, as WGSL under `Baseline` and `Default`, and prints each plan's stages and widest binding. With `--time` it runs the named plans on Dawn: 20 warm-up runs, then the median of 15 rounds of 50 runs, and the largest relative error against the CPU |
| `run.sh` | lists every plan with the cap at 7 reads and at 15, then times the plans that differ, 3 rounds alternating the caps |
| `results-sweep-diff.txt`, `results-plans.txt` | its output |

```sh
git apply benchmarks/2026-11-22-wgsl-buffer-cap/cap.patch   # in a scratch checkout
cmake --preset release && cmake --build --preset release --target intellect
INTELLECT_DAWN=path/to/libwebgpu_dawn.so benchmarks/2026-11-22-wgsl-buffer-cap/run.sh .
```

anja: Ryzen 7 7800X3D, RTX 5070 (driver 595, Dawn `v20261016.190333` on
Vulkan), GCC 15.2, release build of main `2390260` with `cap.patch`, each run
holding the quiet lock exclusively and the GPU lock.

## Which plans change

Of 1498 plans (749 graphs under two schedules), 23 change when the cap is
the device's 16 buffers instead of 8: the numeric cases `inputs_9` and
`inputs_12`, which add 9 and 12 inputs, PR #201's binding cases, which exist
to exceed the cap, and the two large graphs, which do the same at 4 MB a
tensor. Each loses one or two stages. No MLP,
norm, attention, convolution or pool gradient changes, and with the cap
lifted to 1000 two binding cases bind 17 and 19 buffers, which this device
refuses.

No real workload reaches the cap. With the split counter on, these print no
`EXP cap split`:

- `examples/webgpu/stable_diffusion.cpp --webgpu` (text model, the 1499-stage
  denoising step, decoder), and with the cap at 1000 the step keeps its 1499
  stages and writes the same PNG, byte for byte.
- `examples/webgpu/gpt2.cpp --webgpu`, whose `intellect emit` output is also
  byte-identical with the cap at 7 and 15.
- `examples/webgpu/smollm_chat.cpp --webgpu` with SmolLM2-360M and
  SmolLM2-1.7B, which runs as a resident program.
- every `benchmarks/suite` program with `--device webgpu`: kernels, training,
  compile, llm and diffusion.

A control run of `sweep.cpp` prints 82 splits.

## What the extra stages cost

Median microseconds per run, the range over 3 processes; every plan matches
the CPU under both caps (largest relative error 2.8e-6).

| Plan | Stages, 8 / 16 | 8 buffers | 16 buffers | Ratio |
|---|---|---|---|---|
| `inputs_9`, `inputs_12` (4 plans) | 2 / 1 | 39.5 to 41.4 | 32.2 to 38.0 | 1.17 to 1.22 |
| binding cases with 4x64 tensors (15 plans) | 2-4 / 1-2 | 39.9 to 51.4 | 32.4 to 52.3 | 1.00 to 1.22 |
| `concat` of 12 tensors of 4 MB (2 plans) | 2 / 1 | 3786 to 3875 | 3652 to 3702 | 1.04 to 1.06 |
| sum of 12 products of 4 MB tensors (2 plans) | 3 / 1 | 397 to 410 | 392 to 401 | 1.02 to 1.03 |

The ratio compares each plan's median process under the two caps.
`results-plans.txt` has every row. A small kernel's run is a submit and a
readback of about 33 us; each extra stage adds about 3 to 7 us to it. On the
large graphs the extra stage writes an intermediate and reads it back, 4 to 6% of a
concat's time and 2 to 3% of the products'.

The Stable Diffusion step takes 0.217 to 0.218 s with either cap (steps 2 to 6
of two 6-step runs per cap, fp16 weights), since its plan does not change.

## Decision

One cap for both. The cap changes no plan of any model intellect runs on
WebGPU, and on the graphs built to exceed it the cost is a few microseconds a
run or 6% at most. Giving native Dawn the device's limit would make the
native plan and the exported page's plan differ for the same graph, so a
native run would no longer check what the page runs, and it would add a
planner option for a limit that is 16 here, not unlimited. `docs/webgpu.md`
records this under the limits.
