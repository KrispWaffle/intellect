# Where WebGPU attention time goes, and what fusing more of it buys (card #122)

PR #215 (#91) fused unmasked attention with heads of at most 80 and at least
64 queries on WebGPU. Card #122 listed what it left: wider heads and the
VAE, vec4 loads, masked attention, the exported page's memory and timing,
and a 7 µs slowdown nobody explained. This folder measures each on today's
`main` (`e4c7480a`) and on the branch that fuses masked attention, and is the
record the docs cite.

## How it measures

`intellect profile` times a WebGPU kernel as a whole, not its stages, so
`stage-times.patch` (kept out of the tree, as #91's was) adds GPU timestamps:
with `INTELLECT_WEBGPU_STAGE_TIMES=FILE` each dispatch runs in its own
compute pass with a timestamp at its start and end, and the process writes
one row per stage at exit (calls, total, mean, min and median in µs). The
patch also labels each stage's WGSL with what it computes (`stored masked
[12x256x256] d64`, `fused ...`), and adds two knobs for this folder only:
`INTELLECT_WEBGPU_STORED_ATTENTION=1` stores every attention's scores (the
plans before #215), and `INTELLECT_WEBGPU_ATTENTION_MAX_HEAD=N` moves the
head limit and lifts the split-keys limits. Without its variables the patch
changes nothing a run does. It applies to the branch head; `vec4.patch` on
top of it binds `q`, `k` and `v` as `array<vec4<f32>>`.

| File | What |
|---|---|
| `locked.sh` | runs a command holding the quiet lock exclusively and then the GPU lock, after asking for a quiet window with `/tmp/intellect-quiet.wanted` |
| `share.py`, `compare.py` | total a stage table by kernel and attention class; tabulate `kernels.sh` runs |
| `llm_profile.sh`, `profiles.sh` | stage tables of GPT-2 and SmolLM2 chat and of Stable Diffusion, on `main` and the branch |
| `attention.cpp` | attentions at the shapes the models use, plus head and query sweeps, each compiled for WebGPU and called for a second untimed before 20 timed calls |
| `kernels.sh` | each shape of `attention.cpp` stored, fused and fused with vec4 loads, three processes back to back, with the GPU's clocks logged before each |
| `steps.sh` | the suite's `diffusion`, `llm` and `kernels` programs and SmolLM2-360M's chat with `--no-cache`, `main` against the branch |
| `sd_steps.sh` | 5 Stable Diffusion steps with `main`'s plans and with every attention stored (item 5) |
| `decode.sh` | the suite's `llm` program stage by stage, with the branch's plans and with every attention stored |
| `page.sh` | the exported Stable Diffusion page in headless Chromium and the native example, sampling the GPU's used memory |
| `handback.sh`, `handback2.sh` | the RTX 3060 Ti runs on user1pc |

anja: Ryzen 7 7800X3D, RTX 5070 (driver 595.99.02), Dawn on Vulkan, release
builds, every timing under `locked.sh`. user1pc: i7-12700, RTX 3060 Ti
(driver 575.57.08), Chrome 157's Dawn; its runs are in `rtx3060ti/` (first,
superseded: one process per variant over all shapes, means including
warm-up), `rtx3060ti-2/` and `rtx3060ti-3/` (kernels and decode stages),
`rtx3060ti-4/` and `rtx3060ti-5/` (the suite's `llm` program, unpatched).
The 3060 Ti's SmolLM2-360M decode reads at two levels for the same binary,
about 51.5 tok/s in `rtx3060ti-5/` and 65 to 70 in the runs before it (as
in card #192 on that hybrid CPU), so its tok/s compare only within one pass.

## Where the time is (`stages/`, RTX 5070, `main`)

GPU time per call, summed over each kernel's stages:

| Program | GPU per call | Stored attention | Share |
|---|---:|---:|---:|
| Stable Diffusion UNet step | 229 ms | heads of 160: 1.25 ms (64x64 and 32x32 already fused: 23.6 ms) | 0.5% |
| VAE decode, once per image | 267 ms | single head of 512: 5.3 ms | 2.0% |
| CLIP text encoder, twice per image | 10.4 ms | masked, 77 tokens: 0.37 ms | 3.6% |
| GPT-2 chat, context 256, every token | 14.4 ms | masked, 256 queries: 0.90 ms | 6.2% |
| SmolLM2-360M chat `--no-cache`, every token | 78.6 ms | masked, 3 x 512 queries: 7.75 ms | 9.9% |
| SmolLM2-360M cached decode, every token | 5.5 ms | masked, 3 queries: 1.68 ms | 30% |
| SmolLM2-1.7B cached decode, every token | 12.0 ms | masked, 1 query: 1.85 ms | 15% |
| suite `kernels.attention-1024x8` | 1.67 ms | masked, head 128: 0.80 ms | 48% |

So the masked attention is the one that matters where users wait, and the
cached decode step, whose attention has 1 to 3 query rows, the most. The
wider heads and the VAE are a rounding error.

## Item 1: wider heads and the VAE (settled: not built)

`kernels/` (RTX 5070) and `rtx3060ti-2/kernels/` with the head limit moved,
µs, median of two passes:

| Attention | 5070 stored | 5070 fused | 3060 Ti stored | 3060 Ti fused |
|---|---:|---:|---:|---:|
| 8 heads of 64, 1,024 positions | 679 | 247 | 2,519 | 1,061 |
| 8 heads of 80 | 685 | 366 | 2,892 | 1,280 |
| 8 heads of 96 | 714 | 454 | 2,984 | 1,518 |
| 8 heads of 112 | 876 | 611 | 3,249 | 2,201 |
| 8 heads of 128 | 874 | 802 | 3,651 | 2,945 |
| 8 heads of 160 | 1,054 | 1,251 | 4,281 | 4,405 |
| SD 16x16 self, 256 queries, head 160 | 185 | 284 | 825 | 1,010 |
| SD 16x16 cross, 77 keys | 104 | 112 | 429 | 462 |
| SD 8x8 self, 64 queries | 52 | 76 | 191 | 281 |
| VAE, 4,096 positions, head 512 | 5,695 | 91,600 | 19,403 | 203,168 |

One invocation per query row keeps its row of `q` and its output in
registers; at 160 they spill and the tile holds 8 keys, so every Stable
Diffusion shape with a head of 160 and the VAE lose on both GPUs. Heads of 96
to 128 win at 1,024 queries, but no example has a head between 81 and 159,
so the limit stays at 80, where both GPUs win. A kernel that splits a head
across invocations could at most save what the stored attentions take, 1.25
ms of a 0.22 s step and 5.3 ms of a once-per-image decode, so it is not
built.

## Item 2: vec4 loads (settled: not adopted)

The browser runtime rewrites only `var<storage, read>` to `read_write` for
shared scratch, so a `vec4` binding would pass through it; that was not the
obstacle. `vec4.patch` binds `q`, `k` and `v` as `array<vec4<f32>>` when
every read is aligned. Fused time, scalar against vec4, µs:

| Attention | 5070 | 5070 vec4 | 3060 Ti | 3060 Ti vec4 |
|---|---:|---:|---:|---:|
| SD 64x64 self | 3,856 | 3,694 | 17,044 | 15,555 |
| SD 32x32 self | 609 | 710 | 2,621 | 2,452 |
| GPT-2, 256 | 47.5 | 46.0 | 288.8 | 282.6 |
| CLIP, 77 | 21.8 | 19.4 | 101.4 | 99.3 |
| suite 1024x8, head 128 | 880 | 861 | 2,831 | 3,393 |

It gains 9% at 64x64 on the RTX 3060 Ti and 4% on the RTX 5070, but loses 16%
at 32x32 on the 5070 and 20% for a head of 128 on the 3060 Ti. On a Stable
Diffusion step it nets about 0.25 ms of 0.22 s on the 5070, so the bindings
stay scalar.

## Item 3: masked attention (done for 64 or more queries; a decode step's stays stored)

The branch fuses `softmax(matmul(q, k) * c (or / c) + mask)` with any mask
that is an input, a stored value or a view of one and broadcasts into the
scores, and reads `q`, `k` and `v` in place when they are views of a matmul
epilogue (GPT-2's and CLIP's projections add a bias, and `008de754`, the
first handback's head, fused neither). SmolLM2's `--no-cache` graph masks
with a `[3 x 512, 512]` copy of the causal rows so its scores keep the
matmul's shape. A cached decode step's attention, with 1 to 3 query rows,
stays stored: `split-keys.patch` (on top of `d1fb702e`) gave it a workgroup
per row that splits the keys, and it is measured below but not adopted.

Kernels, µs, the median of the calls after a second of warm-up, two passes
that agree within 2% (`kernels-2/`, `rtx3060ti-3/kernels-2/`):

| Attention | 5070 stored | 5070 fused | 3060 Ti stored | 3060 Ti fused |
|---|---:|---:|---:|---:|
| GPT-2, 12 heads of 64, 256 positions | 93.1 | 47.0 | 435 | 292 |
| CLIP, 12 heads of 64, 77 tokens | 43.2 | 21.6 | 154 | 104 |
| SmolLM2-360M recomputing 512 positions | 281 | 159 | 1,393 | 740 |
| SmolLM2-360M decode, 3 rows of 512 keys, split keys | 48.0 | 34.3 | 139 | 118 |
| SmolLM2-1.7B decode, 1 row of 512 keys, split keys | 66.7 | 31.2 | 251 | 128 |

`rtx3060ti/`'s second pass read the first three fused rows at 132, 47 and
312 µs, half of these, with stored rows unchanged. That run made one process
per variant over every shape and averaged every call; the third run's
second of warm-up reproduces the second run's readings (289, 101, 737) within
2%, so those are the kernel's, and the earlier pass caught a GPU left fast by
the shape before it.

Split keys, µs (stored, split):

| Rows of keys | 5070 | 3060 Ti |
|---|---|---|
| 1 of 1,024 | 66, 56 | 223, 219 |
| 3 of 1,024 | 69, 59 | 232, 224 |
| 4 of 1,024 | 72, 56 | 242, 224 |
| 4 of 512 | 51, 32 | 156, 117 |
| 6 of 512 | 52, 32 | 159, 197 |
| 8 of 1,024 | 72, 101 | 245, 375 |
| 16 of 1,024 | 77, 149 | 262, 713 |
| 1 of 2,048 | 100, 103 | 339, 399 |
| 3 of 2,048 | 104, 115 | 349, 411 |
| 1 of 4,096 | 179, 198 | 581, 763 |

A workgroup per row reads the head's keys and values once per row, so the
cost grows with rows times keys where the stored matmuls' does not: at most
4 rows of at most 1,024 keys won on both GPUs. Inside the suite's decode step
(`decode/`, `rtx3060ti-3/decode/`, under the patch), the split attention
took 32 x 32 µs a token against 1.7 ms for the stored stages on the 5070,
and 32 x 125 µs against 4.14 ms on the 3060 Ti. Without the patch, the
suite's SmolLM2-360M decode ran at 211 and 223 tok/s against main's 195 and
186 on the 5070 (`07666fd8`), and at 65.7 and 65.1 against 51.7 (a cold
outlier) and 67.1 on the 3060 Ti (`rtx3060ti-4/`, `273b7416`; 66.5 at
`07666fd8` against main's 69.5 in `rtx3060ti-2/`). A plan cannot tell the
GPUs apart, so the split is out.

Whole programs, `main` against the head (`76fdc1fe` on the RTX 3060 Ti,
`05e08b59` after review on the RTX 5070, with the same plans for these
programs; neither patched): one
unrecorded run of each, then three passes in one lock hold each, the side
that runs first alternating (`llm-5070/`, `rtx3060ti-5/`), tok/s:

| RTX 3060 Ti (`rtx3060ti-5/`) | GPT-2 main | GPT-2 head | SmolLM2-360M main | SmolLM2-360M head |
|---|---|---|---|---|
| pass 1, main first | 26.48 | 26.73 | 51.65 | 51.51 |
| pass 2, head first | 26.66 | 26.49 | 52.47 | 51.36 |
| pass 3, main first | 26.45 | 26.94 | 51.63 | 51.37 |

| RTX 5070 (`llm-5070/`) | GPT-2 main | GPT-2 head | SmolLM2-360M main | SmolLM2-360M head |
|---|---|---|---|---|
| pass 1, main first | 122.8 | 126.0 | 190.8 | 194.4 |
| pass 2, head first | 120.9 | 131.2 | 181.8 | 187.7 |
| pass 3, main first | 123.0 | 129.9 | 169.9 | 188.7 |

On the RTX 3060 Ti the head is level with main: GPT-2 0.7% up and
SmolLM2-360M 1.0% down on average. On the RTX 5070 GPT-2's suite decode,
which recomputes a masked attention over 64 positions, is 5% faster in every
pass. SmolLM2-360M's decode plan is main's on both GPUs, so its moves are the
machines' spread.

GPT-2's chat at context 256 (`profiles/`) goes from 14.38 to 13.83 ms of GPU
a token (attention 0.90 to 0.54 ms), CLIP's encoder from 10.47 to 10.20 ms.
SmolLM2-360M's chat with `--no-cache` ran at 12.3 tok/s against 11.8 in both
passes of `steps/`, where `diffusion.unet-step` (no masked attention) and
`kernels.attention-1024x8` (a head of 128, which stays stored) did not move.

## Item 4: the exported page (settled: measured)

`page/` (`page.sh`), headless Chromium 141, RTX 5070, fp16 weights from a
local server, one process of two 20-step images and then the native example:

| | main | branch |
|---|---|---|
| GPU memory, peak during the page | 3,122 MiB | 3,122 MiB |
| GPU memory, peak during the native example | 3,144 MiB | 3,144 MiB |
| page step, median of 40 | 0.431 s | 0.431 s |
| page image, prompt to pixels | 9.20, 9.04 s | 9.10, 9.03 s |

The page needed 6.9 GB before #215. The load times in the reports (15 to 23
s) read a freshly exported 2.1 GB from disk and are not comparable with
`2026-11-22-sd-browser`'s 4.7 s from the page cache.

## Item 5: the 7 µs after #215 (settled: not reproducible)

#215 timed each stage by submitting it alone and waiting for the queue, and
found the two 64-query head-160 attentions 7 µs slower per call (0.126
against 0.118 ms) with identical WGSL. On GPU timestamps (`sd-steps/`, two
passes, 5 steps each, `main`'s plans against every attention stored, which
is the plan before #215), those attentions take 37.0, 37.1 µs and 37.0,
37.2 µs (self) and 40.5, 40.5 µs and 40.5, 40.4 µs (cross) per step: the same
within 0.2 µs. Their whole time on the GPU is about a third of what #215's
method read; the rest was the host's submit and wait around each stage, and
the 7 µs came from there, not from the GPU's work. The same runs give the
step's GPU time: 217.5 and 218.4 ms fused against 292.1 and 292.3 ms stored.
