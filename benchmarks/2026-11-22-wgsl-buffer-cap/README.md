# What the 8-buffer WGSL cap costs native Dawn

Card #120. The planner caps a WGSL stage at 8 storage buffers, the number
every browser allows (`cap_wgsl_reads` in `src/compiler/schedule.cpp`).
Native Dawn runs the same plans, so a stage that would bind more runs as two
or more there. This measures which plans the cap changes and what that costs
on the RTX 5070, whose Dawn device allows 16 buffers per stage.

| File | What |
|---|---|
| `cap.patch` | for this experiment only: reads the cap from `INTELLECT_EXP_WGSL_READS` instead of 7, and prints `EXP cap split` to stderr each time the cap splits a stage |
| `sweep.cpp` | plans every shared numeric, schedule, strict, lane and one-output case, the gradients of an MLP, layer norm, RMS norm, attention, five convolutions and four pools, PR #201's binding cases and two large wide graphs, as WGSL under `Baseline` and `Default`, and prints each plan's stages and widest binding. With `--time` it runs the named plans on Dawn, 20 warm-up runs and then the median of 15 rounds of 50 runs, then runs once more with NaN in its host and device outputs and exits 1 unless that matches the CPU within 1e-4 relative |
| `run.sh` | lists every plan with the cap at 7 reads and at 15, then times the plans that differ, 3 rounds alternating the caps; fails when no plan differs |
| `models.sh` | counts the cap's splits in real WebGPU programs: Stable Diffusion and GPT-2 with both caps, SmolLM2, every `benchmarks/suite` program, and `sweep.cpp` as a control, which fails unless it splits |
| `results-sweep-diff.txt`, `results-plans.txt`, `results-models.txt` | their output |

```sh
git apply benchmarks/2026-11-22-wgsl-buffer-cap/cap.patch   # in a scratch checkout
cmake --preset release && cmake --build --preset release --target intellect
export INTELLECT_DAWN=path/to/libwebgpu_dawn.so
benchmarks/2026-11-22-wgsl-buffer-cap/run.sh .
for group in examples suite control; do benchmarks/2026-11-22-wgsl-buffer-cap/models.sh . path/to/models $group; done
```

anja: Ryzen 7 7800X3D, RTX 5070 (driver 595, Dawn `v20261016.190333` on
Vulkan), GCC 15.2, release build of main `2390260` with `cap.patch`, each run
holding the quiet lock exclusively and the GPU lock.

## Which plans change

Of 1498 plans (749 graphs under two schedules), 23 change when the cap is
the device's 16 buffers instead of 8: the numeric cases `inputs_9` and
`inputs_12`, which add 9 and 12 inputs, PR #201's binding cases, which exist
to exceed the cap, and the two large graphs, which do the same at 4 MB a
tensor. Each loses one or two stages. No MLP, norm, attention, convolution
or pool gradient changes.

No real workload reaches the cap. `results-models.txt` counts no
`EXP cap split` in:

- `examples/webgpu/stable_diffusion.cpp --webgpu` with its fp16 weights: the
  526-stage text model, the 1499-stage denoising step and the 265-stage
  decoder. With the cap at 15 the stage counts are the same, the PNG is the
  same byte for byte, and steps 2 to 6 take 0.219 to 0.220 s under both caps.
- `examples/webgpu/gpt2.cpp --webgpu`, whose `intellect emit` output, 402
  entry points, is the same with the cap at 7 and 15.
- `examples/webgpu/smollm_chat.cpp --webgpu` with SmolLM2-360M and
  SmolLM2-1.7B, a resident program.
- every `benchmarks/suite` program with `--device webgpu`: kernels, training,
  compile, llm and diffusion.

The same counter prints 82 splits while `sweep.cpp` plans its graphs.

## What the extra stages cost

Median microseconds per run, the range over 3 processes. Every timed plan
matches the CPU under both caps (largest relative error 2.8e-6).

| Plan | Stages, 8 / 16 | 8 buffers | 16 buffers | Ratio | Difference |
|---|---|---|---|---|---|
| `inputs_9`, `inputs_12` (4 plans) | 2 / 1 | 39.8 to 40.7 | 32.5 to 34.5 | 1.18 to 1.22 | 6.0 to 7.1 us |
| binding cases with 4x64 tensors (15 plans) | 2-4 / 1-2 | 39.9 to 54.3 | 32.8 to 42.5 | 1.00 to 1.20 | 0.1 to 6.8 us |
| `concat` of 12 tensors of 4 MB (2 plans) | 2 / 1 | 3801 to 3934 | 3663 to 3733 | 1.05 to 1.06 | 176 to 208 us |
| sum of 12 products of 4 MB tensors (2 plans) | 3 / 1 | 400 to 403 | 393 to 400 | 1.01 to 1.02 | 4.9 to 8.2 us |

The ratio and the difference compare each plan's middle process under the
two caps. `results-plans.txt` has every row. A small kernel's whole run, a
submit and a readback, takes about 33 us with one stage; the cap's extra
stages add up to 7 us to it, and some add nothing measurable. On the large
graphs the extra stage writes an intermediate and reads it back: 5 to 6% of
the concat's run and 1 to 2% of the products'.

## Decision

One cap for both. The cap changes no plan of any model intellect runs on
WebGPU. On the graphs built to exceed it, it adds up to 7 us to a small
kernel's run and 6% to the large concat's. Giving native Dawn the device's limit would make the
native plan and the exported page's plan differ for the same graph, so a
native run would no longer check what the page runs, and it would add a
planner option for a limit that is 16 here, not unlimited. `docs/webgpu.md`
records this under the limits.
