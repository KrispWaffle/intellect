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
| `results-cpu.txt` | its output on the CPU |

```sh
INTELLECT=build/release/intellect benchmarks/2026-11-17-narrow-weights/run.sh cpu MODEL_DIR
```

## Results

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
