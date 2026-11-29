# A resident state its step scatters into, updated in place (#179)

A decode step keeps its key and value caches as resident `jit()` state and
computes `next = scatter(cache, position, row)`. Until this change the scatter
copied the whole cache into a second buffer and then wrote the row, on every
token, and every cache held two buffers. Now a program can give the cache and
its new value one buffer and write only the row
([states updated in place](../../docs/api.md#states-updated-in-place)).

| File | What |
|---|---|
| `decode_step.cpp` | a resident step that writes one row into each of 16 caches of `[8, 4096, 128]`, 16.8 MB each. Without `--attention` its output only reads the written rows back, so a call is the scatters and little else; with it each pair of caches is a layer's keys and values, which an attention of one query row reads whole. It times 50 calls after 5 warm-ups, then downloads the caches and compares every element with what a host loop wrote, bit for bit, and exits 1 on a difference or if the rows were not written. It prints the process's peak host memory and, on a GPU, what `nvidia-smi` reports for the process and for the GPU's used memory over its value at the start. `--stages 1` times each CUDA launch with events. `--in-place 0\|1` sets `FunctionOptions::in_place_states` |
| `run_passes.sh` | the program and the suite's `llm.cpp` through two Release builds, main's and this change's, on each device, two passes, the second in reverse order, each row in its own process |
| `smollm_stages.cpp` | the GPU time of each kind of stage of a cached decode of SmolLM2-360M's shape on CUDA, the graph of the suite's `smollm2-360m-decode` |
| `results-in-place-everywhere.txt`, `passes-in-place-everywhere.log` | the timed rows below, and the load each run started at |
| `stages.txt` | the stage times below, from the branch as it is |

```sh
INTELLECT_DAWN=path/to/libwebgpu_dawn.so ./run_passes.sh \
    BEFORE/build/release/intellect AFTER/build/release/intellect
```

## Conditions

anja: Ryzen 7 7800X3D (16 threads), 29 GB, RTX 5070 (driver 595.99.02), Dawn
on Vulkan, GCC 15.2, clang 21.1.8 as the JIT compiler, Release builds, 2026-11-25.
Before is main `7fb5f744`.

The rows were measured on this branch while every backend updated in place:
its `in_place_states` then defaulted to on for CUDA and Nerve as well, the
one condition in `trace_program` (`src/runtime/function.cpp`). They are what
decided the default. In the branch as it is, a CUDA or Nerve row labelled
"in place" is `decode_step.cpp --in-place 1`, which `run_passes.sh` now runs
beside the default, and the default there is the copy, the same stages as
main's. The suite's `llm.cpp` takes no such option, so its CUDA and Nerve
rows in place need that condition changed back to reproduce;
`smollm_stages.cpp --in-place 1` times the same graph's stages in the branch
as it is. In the results file `before` is main and `after` is that build.

Each run held `/tmp/intellect-quiet.lock` exclusively, then
`/tmp/intellect-gpu.lock`, and started once the one-minute load was below
1.5. The 32 decode-step runs started at loads of 1.21 to 1.37, in two passes.
The suite's decode has one pass on every device and a second only for the
CPU in place: from then on another project's solvers kept the load above 3,
`pass2 before cpu suite` gave up after five minutes (exit 75), and the rest
were not run. Those second-pass rows are unmeasured.

## The step, 16 caches of `[8, 4096, 128]`

Median milliseconds per call, pass 1 and pass 2:

| Device | Step | Copy (main) | In place |
|---|---|---|---|
| CPU | scatters only | 12.417, 12.417 | 0.0126, 0.0131 |
| CPU | with the attention | 21.51, 21.57 | 9.62, 9.56 |
| CUDA | scatters only | 0.926, 0.926 | 0.0767, 0.0768 |
| CUDA | with the attention | 2.088, 2.088 | 2.287, 2.290 |
| Nerve | scatters only | 0.903, 0.903 | 0.0492, 0.0492 |
| Nerve | with the attention | 2.059, 2.058 | 2.257, 2.253 |
| WebGPU | scatters only | 1.856, 1.851 | 0.162, 0.163 |
| WebGPU | with the attention | 3.294, 3.297 | 2.581, 2.555 |

Memory, the same in both passes (scatters only; the attention adds 32 MiB to
each GPU figure and 34 MB to the CPU's):

| Device | Measure | Copy (main) | In place |
|---|---|---|---|
| CPU | peak host memory of the process | 807 MB | 551 MB |
| CUDA | GPU memory of the process | 676 MiB | 420 MiB |
| Nerve | GPU memory of the process | 677 MiB | 421 MiB |
| WebGPU | GPU memory of the process | 530 MiB | 274 MiB |

Each device holds 256 MiB less in place: the 16 second buffers. The host
figure includes the 16 host tensors the program builds the caches from.

On the CPU the copies were the step: 16 of them took 12.4 ms, and the step
with the attention lost that much. On WebGPU a cache was copied twice, once by
its scatter stage and once after the run, when the new value was copied over
the state.

## Why the attention got slower on CUDA and Nerve

The step with the attention takes 0.2 ms longer in place on CUDA and Nerve,
in both passes. Timing each launch of the CUDA step with events
(`--stages 1`, which makes the launches direct and the step itself a little
slower), in milliseconds per call:

| Stage | Launches | Copy (main) | Copy (this branch's default) | In place (`--in-place 1`) |
|---|---|---|---|---|
| `scatter_8x4096x128` | 16 | 0.605 | 0.605 | 0.061 |
| `permute_8x128x4096`, the keys transposed | 8 | 0.600 | 0.600 | 0.616 |
| `matmul_8x1x4096`, the scores | 8 | 0.074 | 0.074 | 0.070 |
| `div_8x1x4096`, the softmax | 8 | 0.051 | 0.051 | 0.051 |
| `matmul_8x1x128`, the weights times the values | 8 | 0.827 | 0.827 | 1.567 |

The scatters cost a tenth of what they did. The matmul of the attention's
weights with the value cache costs twice as much, and that is more than the
scatters saved. It is a scalar stage: each of its 1,024 threads adds 4,096
terms in order, and each term's load waits for the one before. With the copy,
the scatter had written the whole value cache just before, so those loads
came from the GPU's own cache; in place they come from memory. The stage that
transposes the keys reads its cache in any order and barely changes.

These columns are in `stages.txt`. They were measured once each with the
branch as it is, under the shared quiet lock and the GPU lock while the
machine was busy: the times are the GPU's, between events on its stream.

## A whole decode: SmolLM2-360M's shape at context 512

`benchmarks/suite/llm.cpp`, workload `smollm2-360m-decode`: 32 layers, 64
caches of `[5, 512, 64]` (0.66 MB each), tokens per second. Pass 1, and pass 2
where it ran:

| Device | Copy (main) | In place | The workload without state, `gpt2-124m-decode` |
|---|---|---|---|
| CPU | 52.5 | 59.9, 59.5 | 17.1 and 17.3, 17.3 |
| CUDA | 347.4 | 312.2 | 178.5 and 178.2 |
| Nerve | 341.6 | 307.0 | 181.5 and 181.9 |
| WebGPU | 200.4 | 193.4 | 128.8 and 119.6 |

The CPU decodes 14% more tokens per second. CUDA and Nerve decode 10% fewer.
Per token on CUDA, timed per launch as above by `smollm_stages.cpp`
(`stages.txt`): the 64 scatters take 0.277 ms with the copy and 0.276 ms in
place, about 4 us each, a launch; the 32 value matmuls (`matmul_5x3x64`) go
from 0.400 to 0.795 ms; and all launches together from 4.11 to 4.45 ms. At
this size the copy cost nothing to remove.

WebGPU's decode fell 3.5% between two runs whose workload without state fell
7%, so its row shows no change beyond the pair's noise. At a cache of 2 MB
(`decode_step.cpp --context 512 --caches 32 --attention 1`, 200 calls, twice,
not under the exclusive lock) WebGPU took 1.055 and 1.054 ms with the copy and
1.069 and 1.062 ms in place, and CUDA 0.663 and 0.663 ms against 0.767 and
0.768 ms.

## What the defaults follow from

- **C on the CPU: in place.** Every row is faster and the process holds the
  caches once.
- **WebGPU: in place.** The large step is faster, the small one unchanged
  within noise, and the GPU holds the caches once.
- **CUDA and Nerve: the copy, unless `in_place_states` asks.** In place saves
  the second buffers, 256 MiB here, and makes a decode slower: 10% on
  SmolLM2-360M's shape, 10% on this step with the attention. A model whose
  caches' second buffers decide what fits on the GPU can ask for it.

The slowdown belongs to the value matmul, whose threads wait on one load at a
time, and not to the scatter: a schedule for that matmul that does not depend
on a warm cache would make in place the faster choice on CUDA too.
