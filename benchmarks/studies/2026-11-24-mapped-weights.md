# Host memory of weights that live on the GPU

Card #189. `place()` (#187) keeps some of a model's weights on a GPU, but the
host held every weight as well: `nn::load` read the whole checkpoint into
memory. Now `nn::load` maps the file, and a GPU that keeps its copy of a
mapped tensor asks the OS to take the tensor's host pages back
([checkpoint files](../../docs/api.md#checkpoint-files)). This folder runs
[the split-layers benchmark](2026-11-23-split-layers.md) before and after
that change: SmolLM2-1.7B, with layers 6 to 17 of its 24 placed on the GPU in
the split rows.

| File | What |
|---|---|
| `run.sh` | runs `../2026-11-23-split-layers/run.sh` from a checkout of the commit before the change with that checkout's release build, then from this checkout with its own |
| `results-before.txt`, `results-after.txt` | their output |

```sh
INTELLECT_DAWN=build/dawn/libwebgpu_dawn.so \
  benchmarks/2026-11-24-mapped-weights/run.sh MODEL_DIR BEFORE_CHECKOUT
```

## Results

anja: Ryzen 7 7800X3D (16 threads, DDR5, 29 GB), RTX 5070 (12 GB, driver
595.99.02, NVRTC 12.8, Dawn v20261016.190333 on Vulkan), Linux 7.0 on ext4,
GCC 15.2.0 for the library and clang 21.1.8 for the JIT, release builds,
context 512, default schedule, bf16 weights, 2026-11-24. Before is `cda96bb0`,
the head of #187's pull request; after is this change. Each side ran 9
rounds of 32 tokens in 3 processes, and the CPU 12 rounds in 4. Each of the
two runs held the quiet lock exclusively and the GPU lock. Earlier runs that
day had read the checkpoint, so it should have been in the page cache for
both; the logs do not record that.

| Layers | Peak host memory, before | After | Tokens/s, median, before | After |
|---|---|---|---|---|
| All on the CPU | 3.87 GiB | 3.87 GiB | 13.25 | 13.25 |
| All on CUDA | 3.79 GiB | 0.74 GiB | 125.62 | 126.34 |
| 6 to 17 on CUDA, the rest on the CPU | 3.99 GiB | 2.49 GiB | 22.91 | 22.77 |
| All on WebGPU | 4.01 GiB | 0.95 GiB | 105.94 | 105.63 |
| 6 to 17 on WebGPU, the rest on the CPU | 4.13 GiB | 2.44 GiB | 22.41 | 22.28 |

Host memory is the largest of each side's processes' peaks from
`/usr/bin/time`, which counts the pages of a mapped file that the process
holds. The checkpoint's safetensors header lists 3,422,752,768 bytes of
tensors (3.19 GiB), all bf16, of which layers 6 to 17 are 1,610,711,040 bytes
(1.50 GiB). The CUDA split's peak fell by 1.50 GiB, those layers' bytes, and
the WebGPU split's by 1.68 GiB. With every layer on CUDA the peak fell by
3.05 GiB, short of the 3.19 GiB of tensors. A CUDA program syncs its uploads
after every 64 MiB and gives pages back at each sync, so some weights are in
memory at any moment of the upload; what the remaining 0.74 GiB holds was not
broken down. The CPU row reads every weight on every token, so it holds them
all, as before.

Peak GPU memory is the same before and after in every row (3,844 and 1,928 MiB
through CUDA, 3,713 and 1,797 MiB through WebGPU). Every process of both
builds printed the same 128 tokens. Logits were compared within a build, not
across the two: in each, every logit of the GPU and split runs at each of the
128 positions was within 1.14e-6 of the position's largest logit in that
build's first CPU run.

Tokens/s ranges, before and after: CPU 12.80 to 13.34 and 13.15 to 13.31,
CUDA 123.37 to 126.46 and 123.45 to 126.59, CUDA split 22.40 to 23.00 and
22.68 to 22.93, WebGPU 104.89 to 107.61 and 104.15 to 108.19, WebGPU split
22.07 to 22.49 and 22.16 to 22.36. Each after range overlaps its before range.

## The first token

| Prefill and first token, median | Before | After |
|---|---|---|
| All on the CPU | 1.42 s | 1.44 s |
| All on CUDA | 0.29 s | 0.48 s |
| 6 to 17 on CUDA, the rest on the CPU | 0.85 s | 0.95 s |
| All on WebGPU | 1.31 s | 1.52 s |
| 6 to 17 on WebGPU, the rest on the CPU | 1.35 s | 1.45 s |

`decode.cpp` starts this timer after `nn::load` returns. Before, `load` had
copied the file into memory by then; now the first call pages the file in as
it reads or uploads each weight, so that work moved under the timer. How long
`load` itself took before was not measured here, so these rows do not say
whether a process reaches its first token sooner or later than it did.
