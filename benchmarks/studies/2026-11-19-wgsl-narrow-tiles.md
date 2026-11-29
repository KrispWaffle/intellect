# f16 and bf16 weights in WGSL convolutions

Card #160. With its fp16 weights kept, Stable Diffusion's WebGPU step took
0.40 s against 0.23 s with them widened to float32, so the example widened at
load. In a convolution the invocations of a workgroup read the same weights,
and each widened every weight it read on every step: a dozen integer
operations and a branch for f16, against one load of a float32.

Two changes make the step as fast with fp16 weights as with float32:

- A stage widens an f16 or bf16 element that aligned groups of its invocations
  share once per workgroup, into a tile of workgroup memory that a chunk of its
  outermost reduction loop reads (`src/backends/webgpu/render.cpp`,
  [output blocks](../../docs/webgpu.md#output-blocks)). f16 tiles start at
  groups of 2 invocations; bf16, which widens in three operations, at groups of
  64, below which its tile lost (6.6 ms per element against 8.0 ms tiled at
  1280 channels, 8x8). A stage with tiles and fewer than 2^16 invocations runs
  workgroups of 128, which ran the 8x8 to 32x32 convolutions 1 to 8% faster
  than 256 and the 64x64 ones 3% slower.
- The f16 widening no longer branches on the exponent. A subnormal is
  computed as `f32(m) * 2^-24`, exact and normal; the branch made per-element
  f16 convolutions up to 1.5 times slower.

The weights' exact bits survive both: every image and every hash below matches
float32 weights widened on the host.

| File | What |
|---|---|
| `convs.cpp` | a chain of 8 of the UNet's 3x3 convolutions at one resolution with float32, f16 or bf16 weights, the same random values rounded to each; prints the median of 15 runs and a hash of the output's bits |
| `run.sh` | times `convs.cpp` at the four UNet resolutions with each weight type on two builds, interleaved, 2 passes, into `results-convs.txt` |
| `sd.sh` | generates a 20-step image with the example's fp16 weights kept and with `--f32` on two builds, 2 processes each, into `results-sd.txt`, and prints each process's median step |

```sh
INTELLECT_DAWN=path/to/libwebgpu_dawn.so benchmarks/2026-11-19-wgsl-narrow-tiles/run.sh BEFORE/intellect AFTER/intellect
INTELLECT_DAWN=path/to/libwebgpu_dawn.so benchmarks/2026-11-19-wgsl-narrow-tiles/sd.sh BEFORE/intellect AFTER/intellect sd-v1-5
```

## Results

anja: RTX 5070 with Dawn on Vulkan (Linux, driver 595.99.02), Ryzen 7 7800X3D,
GCC 15.2.0, release builds of main `31d045b` (before) and this card's head
(after), 2026-11-19. Each process held the machine's quiet lock exclusively.

Stable Diffusion 1.5, `examples/webgpu/stable_diffusion.cpp`, the prompt "a
lighthouse on a cliff at sunset", 20 steps, seed 0; median of steps 2 to 20:

| Build, weights | Step | Decoding |
|---|---|---|
| before, float32 (`--f32`) | 0.224 s, 0.225 s | 0.368 s, 0.371 s |
| before, fp16 kept | 0.400 s, 0.397 s | 0.649 s, 0.642 s |
| after, float32 (`--f32`) | 0.225 s, 0.225 s | 0.368 s, 0.369 s |
| after, fp16 kept | 0.223 s, 0.224 s | 0.321 s, 0.321 s |

All eight images are the same file (md5 `f674cc50…`). The example now keeps
the fp16 weights: the step matches float32, the VAE decodes 13% faster, and
the UNet's weights take 1.7 GB of GPU memory instead of 3.4 GB.

`convs.cpp`, ms, median of two interleaved passes; the hashes of each weight
type are equal before and after:

| Channels, side | float32 | f16 before | f16 after | bf16 before | bf16 after |
|---|---:|---:|---:|---:|---:|
| 1280, 8 | 6.9 | 14.4 | 8.0 | 6.6 | 6.6 |
| 1280, 16 | 15.2 | 50.1 | 17.0 | 19.2 | 16.9 |
| 640, 32 | 14.7 | 35.4 | 14.4 | 18.3 | 14.3 |
| 320, 64 | 13.3 | 31.3 | 12.7 | 16.2 | 12.5 |

At 8x8 and 16x16 an f16 chain is still 13 to 16% slower than float32 by
itself: these stages run 80 to 160 workgroups on 48 SMs, so the barriers
around each chunk's fill have little work beside them to hide behind. In
Stable Diffusion's step the 32x32 and 64x64 convolutions, where tiles beat
float32 by 2 to 5%, make up for them. Tiles that double-buffer the next
chunk's elements ran 16x16 2% faster but 32x32 and 64x64 19 to 28% slower in
an exploratory run, and were dropped.
