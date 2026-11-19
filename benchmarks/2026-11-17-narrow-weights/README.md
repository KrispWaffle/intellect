# SmolLM2 decode with bf16 weights

Card #138. SmolLM2-1.7B's checkpoint is bf16, and `nn::load` widened it to
6.8 GB of float32 that every decoded token reads. With
`nn::load(path, nn::HalfFloats::Keep)` the weights stay bf16 and each kernel
load widens them exactly, so a run reads half the weight bytes and computes the
same bits. This folder measures decode tokens per second with both.

| File | What |
|---|---|
| `decode.cpp` | loads the checkpoint with bf16 weights, or float32 with `--f32`, compiles SmolLM2's cached decode step (`examples/webgpu/smollm.hpp`, resident `jit()`), prefills an 18-token chat prompt, decodes `--tokens` greedy tokens to warm up, then times `--rounds` rounds of `--tokens` tokens. The last line hashes every logit of every step |
| `run.sh` | runs bf16 and `--f32` alternately, 3 processes each, under the quiet and GPU locks, into `results-DEVICE.txt` |
| `results-cpu.txt`, `results-cuda.txt`, `results-webgpu.txt` | its output on the CPU, on CUDA and on WebGPU |

```sh
INTELLECT=build/release/intellect benchmarks/2026-11-17-narrow-weights/run.sh cpu MODEL_DIR
INTELLECT=build/release/intellect benchmarks/2026-11-17-narrow-weights/run.sh cuda MODEL_DIR
INTELLECT_DAWN=path/to/libwebgpu_dawn.so INTELLECT=build/release/intellect \
  benchmarks/2026-11-17-narrow-weights/run.sh webgpu MODEL_DIR
```

## CPU

anja: Ryzen 7 7800X3D (16 threads, DDR5), GCC 15.2.0 for the library and the
JIT, release build, context 512, default schedule. 9 rounds of 32 tokens per
side, 3 processes each, alternating, with no other build, test or GPU job on
the machine. Every bf16 and f32 process printed the same 128 tokens and the
same logits hash, `1417e8a75070eb00`: the bf16 run is bit for bit the float32
run.

| Weights | Tokens/s, median (range) | Peak host memory (`/usr/bin/time`) |
|---|---|---|
| float32 | 1.59 (1.58 to 1.59) | 14.0 GB |
| bf16 | 2.43 (2.39 to 2.44) | 7.3 GB |

1.53x. Most of it is not the kernels reading fewer bytes. `intellect profile`
on one process per side (8 tokens, not timed above) splits a token like this:

| Per token | float32 | bf16 |
|---|---|---|
| kernels | 256 ms | 226 ms |
| the rest of the call | 438 ms | 220 ms |

The rest of the call is the resident program copying every captured weight
into its own slot on every call, which halves with the bytes. The kernels gain
only 1.13x because they are not bound by memory: the MLP's down projection
fuses `silu(gate) * up` into its row loop, so each of its 2048 rows recomputes
all 8192 `expf` calls. That stage takes 6.1 ms per layer for 67 MB of float32
weights (11 GB/s); its 24 layers take 146 of the 226 bf16 milliseconds.

## CUDA

The same machine and build, RTX 5070 (driver 595.99.02, NVRTC 12.8), run
right after the CPU rounds with the driver's cache warm. Every process printed
the same 128 tokens as on the CPU and the same logits hash,
`c538387f12821ec6`, which differs from the CPU's because CUDA adds sums in
another order.

| Weights | Tokens/s, median (range) |
|---|---|
| float32 | 4.14 (4.11 to 4.15) |
| bf16 | 8.03 (7.65 to 8.04) |

1.94x, and again mostly outside the kernels. Per token, from
`intellect profile` (8 tokens, one process per side):

| Per token | float32 | bf16 |
|---|---|---|
| kernels, GPU execution | 13.6 ms | 10.1 ms |
| the whole call | 322 ms mean, 241 ms fastest | 166 ms mean |

The kernels read the weights 1.34x faster. The rest of each call is host work
that scales with the weights' bytes: a resident CUDA program compares every
captured input with a pinned host snapshot on every call, to skip uploading
the ones that did not change, so each token compares 6.8 GB of float32 or
3.4 GB of bf16 (inferred from the code and the time, not profiled). Without
that comparison, decode on this GPU would be bound by its 10 to 14 ms of
kernels.

## WebGPU

Card #160. The same machine, RTX 5070 with Dawn on Vulkan (driver 595.99.02),
release build at this card's head, 2026-11-19, with no other build, test or
GPU job running: each process held the machine's quiet lock exclusively. Every
bf16 and f32 process printed the same 128 tokens as on the CPU and the same
logits hash, `4ae17c146311260c`: WebGPU too computes the bf16 run bit for bit
as the float32 one. The hash differs from CUDA's and the CPU's because each
backend adds its sums in its own order.

| Weights | Tokens/s, median (range) |
|---|---|
| float32 | 66.5 (66.0 to 66.9) |
| bf16 | 104.8 (103.3 to 105.8) |

1.58x. Per token, bf16 takes 9.5 ms to read 3.42 GB of weights and float32
15.0 ms to read 6.84 GB. If both stream their weights at one rate, the extra
3.42 GB cost 5.5 ms, 622 GB/s or 93% of the card's 672 GB/s, and about 4 ms of
each token does not grow with the weights: the stages' dispatches, attention
over the cache and the logits' readback. That split is inferred from these two
points; `intellect profile` does not time WebGPU programs.
