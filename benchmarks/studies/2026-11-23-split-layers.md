# One model's layers on the GPU and the CPU

Card #187. A model bigger than the GPU's memory can still use the GPU for the
layers that fit. This folder decodes SmolLM2-1.7B with layers 6 to 17 of its 24
on the GPU and the other 12 on the CPU, and compares it with all-CPU and
all-GPU decoding. The split is `place()`: `smollm::place_layers` places those
layers' weights and caches on the GPU, the decode step is one resident `jit()`
function compiled for the CPU, and the function cuts itself where the devices
change ([one model on two devices](../../docs/api.md#one-model-on-two-devices)).

| File | What |
|---|---|
| `decode.cpp` | loads the bf16 checkpoint, compiles SmolLM2's cached decode step, prefills an 18-token chat prompt, decodes `--tokens` greedy tokens to warm up, then times `--rounds` rounds of `--tokens` tokens. `--gpu-layers N` puts the last N layers on the GPU and the rest on the CPU, and `BEGIN:END` a range. `--logits FILE` writes every step's logits and `--compare FILE` checks them against another run's |
| `run.sh` | holds the machine's quiet and GPU locks, then runs each side in 3 processes, taking turns (into `$OUT` when that is set, for a later comparison): CPU, CUDA, CUDA split, and WebGPU and WebGPU split when `INTELLECT_DAWN` is set. It samples the GPU's used memory every 0.2 s, and every process compares its logits with the first CPU process's. It ends with one profiled process each for the CPU, CUDA and the CUDA split |
| `results.txt` | its output. In the profile at the end, a `function` row times each whole call and its `program` row the call's stages alone |

```sh
INTELLECT_DAWN=build/dawn/libwebgpu_dawn.so INTELLECT=build/release/intellect \
  benchmarks/2026-11-23-split-layers/run.sh MODEL_DIR
```

## Results

anja: Ryzen 7 7800X3D (16 threads, DDR5), RTX 5070 (12 GB, driver 595.99.02,
NVRTC 12.8, Dawn v20261016.190333 on Vulkan), GCC 15.2.0 for the library and
clang 21.1.8 for the JIT, release build at this card's head, context 512,
default schedule, bf16 weights, 2026-11-23. Each side ran 9 rounds of 32
tokens in 3 processes, and the CPU 12 rounds in 4. No other build, test or
GPU job ran: the script held the quiet lock exclusively.

| Layers | Tokens/s, median (range) | Peak GPU memory | Peak host memory |
|---|---|---|---|
| All on the CPU | 13.27 (13.15 to 13.34) | none | 3.87 GiB |
| All on CUDA | 126.29 (123.59 to 126.59) | 3,844 MiB | 3.79 GiB |
| 6 to 17 on CUDA, the rest on the CPU | 22.93 (22.45 to 23.04) | 1,928 MiB | 3.99 GiB |
| All on WebGPU | 105.82 (103.88 to 107.44) | 3,713 MiB | 4.02 GiB |
| 6 to 17 on WebGPU, the rest on the CPU | 22.36 (22.20 to 22.42) | 1,797 MiB | 4.13 GiB |

GPU memory is the whole card's used memory from `nvidia-smi`, which was 18 MiB
before the run. Host memory is the process's peak from `/usr/bin/time`. The
host keeps every weight in each row, because the checkpoint's tensors stay
loaded after a GPU function uploads its own. Since #189 they do not:
[2026-11-24-mapped-weights](2026-11-24-mapped-weights.md) runs this script
before and after that change.

Every process printed the same 128 tokens. At each of the 128 positions, every
logit of the GPU and split runs was within 1.14e-6 of the position's largest
logit in the first CPU run, and the other CPU runs printed `the same bits`.
`decode.cpp` fails when a step leaves a logit that is not finite, all zeros or
the logits of the step before, and `--compare` fails on a difference over 1e-4
of the largest logit or another greedy token.

## Where a split token's time goes

The split is 1.73 times the CPU alone and far from the GPU alone, and the
profile says why. With layers 6 to 17 placed on CUDA, the step is four
programs: the CPU's first layers, the GPU's layers, the CPU's last layers, and
one stage that copies the logits out. Per call, from `intellect profile` (one
process per side, 8 timed tokens after a 25-token prefill and warm-up, fastest
call):

| Per token | All CPU | All CUDA | Split |
|---|---|---|---|
| CPU program, the embedding and layers 0 to 5 | | | 17.3 ms |
| CUDA program, layers 6 to 17 | | | 3.8 ms |
| CPU program, layers 18 to 23 and the logits | | | 21.3 ms |
| CPU program, the copy of the logits | | | 0.01 ms |
| The whole token | 73.5 ms | 7.8 ms | 42.5 ms |

Each cell is the fastest of its program's 33 calls, so a column's sum is a
calculation, not one measured token. The four fastest calls add up to
42.5 ms, and the timed rounds took 43.6 ms a token, so nothing else in a token
costs much. The fastest CUDA call took 3.85 ms and the fastest run of its
stages 3.77 ms. The 0.08 ms between them should be the uploads of the values
the CPU hands over (the hidden state, and the position's rotary and mask
rows) and the download of what the GPU hands back, which is inferred from the
code, not timed. The CPU's programs take 38.6 ms by their fastest calls, 89%
of the 43.6 ms token. A split therefore gains what its GPU layers stop
costing the CPU and no more: 12 layers here are about half of 73.5 ms.

The last CPU program is slower than the first, likely because it also
projects the hidden state onto the 49,152-row embedding for the logits. Its
stages were not timed one by one here.

Before `place()` existed, this script timed the same split written by hand
as three resident `jit()` functions with the hidden state passed between
them: 22.88 tokens/s on this machine the same day. The function's own cut
costs nothing that shows.
