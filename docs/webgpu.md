# WebGPU execution

intellect generates WGSL in every build and runs it through
[Dawn](https://dawn.googlesource.com/dawn), Chrome's WebGPU implementation,
when Dawn is installed. The same kernels export to a folder that runs in a
browser with WebGPU and nothing else installed.

Source generation never needs Dawn. intellect loads Dawn when a program first
asks for a WebGPU device, so a build without Dawn compiles, links, and runs
everything else. An explicit WebGPU request without Dawn fails; it never falls
back to the CPU.

## Install Dawn

intellect is built against the `webgpu.h` of one Dawn release
(`src/backends/webgpu/dawn/webgpu.h`), which `webgpu_dawn_release` names and
`intellect doctor` prints, and loads a library built from that release. Dawn's
C interface changes between releases, so a library from another release can
fail to load or misbehave. `scripts/fetch_dawn.py` writes `dawn-release.json`
beside the library it unpacks, and intellect refuses a library whose
`dawn-release.json` names another release.

`scripts/fetch_dawn.py` downloads that library, prebuilt from the release by
[dawn-prebuilt](https://github.com/KrispWaffle/dawn-prebuilt), and checks its
SHA-256:

```sh
python scripts/fetch_dawn.py --output build/dawn
```

| Platform | Library | Backend | Needs |
| --- | --- | --- | --- |
| Linux x64 | `libwebgpu_dawn.so` | Vulkan | glibc 2.38+ (Ubuntu 24.04 or newer), a Vulkan driver |
| macOS on Apple silicon | `libwebgpu_dawn.dylib` | Metal | macOS 13+ |
| Windows x64 | `webgpu_dawn.dll`, `dxcompiler.dll` | D3D12 | Windows 10+, the Visual C++ runtime |

Then point intellect at the library the script prints, for example:

```sh
export INTELLECT_DAWN=$PWD/build/dawn/libwebgpu_dawn.so
```

On other platforms, build Dawn from source at the same release with
`-DDAWN_BUILD_MONOLITHIC_LIBRARY=SHARED` and point `INTELLECT_DAWN` at it.

intellect looks for Dawn in this order:

1. The file `INTELLECT_DAWN` names.
2. `webgpu_dawn.dll`, `libwebgpu_dawn.so`, or `libwebgpu_dawn.dylib` through
   the platform's library search: the executable's directory and `PATH` on
   Windows, `LD_LIBRARY_PATH` and the system directories on Linux.

Programs that `intellect` compiles run from its cache, so set
`INTELLECT_DAWN` rather than relying on the copy beside `intellect.exe`.

Check the setup with the CLI:

```sh
intellect doctor
intellect list devices --probe
```

`doctor` prints the Dawn library it loaded and its adapters, or why Dawn did
not load. `list devices` shows one `webgpu:N` row per adapter, and `--probe`
runs `x * 2 + 1` on each.

Dawn and the Vulkan drivers it loads may print their own warnings to stderr,
such as a limit Dawn reduced or a device node the driver cannot open. intellect
leaves them in place. Its own messages start with `intellect:` or `viz:`.

## Run a kernel

Pass `Device::webgpu()` where you would pass `Device::cpu()` or
`Device::cuda()`:

```cpp
#include "intellect.hpp"
#include <iostream>

int main() {
    auto x = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    auto w = tensor({3, 2}, {1, 0, 0, 1, 1, 1});
    auto kernel = Kernel::compile(matmul(x, w), Device::webgpu());
    for (float value : kernel.run())
        std::cout << value << ' ';
    std::cout << '\n'; // 4 5 10 11
}
```

Adapter 0 is the one Dawn picks for high performance. Adapter 1, when it is a
different device, is the one it picks for low power, such as an integrated GPU
beside a discrete one. `webgpu_adapters()` lists them and
`webgpu_availability(n)` says whether one can run. On Windows intellect uses
Dawn's D3D12 backend, on Linux Vulkan, and on macOS Metal.

A WebGPU `jit()` function compiles a `Kernel` per output. With
[`resident`](api.md#updating-captured-tensors) set, it compiles one program for
every output and keeps its `write_back` tensors on the device between calls.
`Optimizer::compile` on a WebGPU device compiles the loss and each update as
separate kernels, as with assembly. `nn::compile_resident` supports the CPU and
CUDA only and rejects a WebGPU device.

### What a run does

Compiling creates one compute pipeline per stage, each from a module that
holds only that stage, and allocates every buffer once. Scratch buffers whose
lifetimes do not overlap share storage: each buffer takes the smallest free
slot that already fits it. Stable Diffusion's denoising step needs 0.38 GB of
scratch this way, beside 3.4 GB of weights; it needed 3.5 GB before
[fused attention](#attention). The device requests the adapter's
largest limits, because some kernels bind more than WebGPU's 128 MiB default:
GPT-2's 154 MB token embedding table, for example.

Each `run()` or `run_into()` uploads the inputs that may have changed,
dispatches all stages in one compute pass, and reads the output back. An input
counts as changed when its tensor's writable `values()` was called since the
last run (an optimizer's in-place update counts too), when `bind_input()` or
`reset_inputs()` changed what it reads, or always when it is a borrowed
span. Writing through a span that an earlier `values()` call returned is not
seen: call `values()` again before writing a run's new values. Skipping
unchanged weights matters: GPT-2's 500 MB of weights took about 130 ms to
upload on every token. A training step that updates only the last layer of a
784-256-256-10 MLP uploads 0.91 MB per step, where uploading every kernel input
took 3.04 MB
([measurement](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-15-webgpu-step-uploads.md)).

Dawn copies every buffer write into a staging buffer that it keeps until the
GPU has run the copy, so uploads wait for the queue whenever 64 MiB of writes
are in flight. Without that wait, the first run of the Stable Diffusion step
in `benchmarks/suite` held a staging copy of all 3.4 GB of its float32
weights, and its process peaked at 10.3 GB; now it peaks at 3.9 GB, 0.2 GB
above what it holds before the run. A first run over 1 GiB of inputs takes
as long as before
([measurement](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-webgpu-upload-memory.md)).
Neither kernels nor programs keep a host copy of an input after uploading it.

### Threads

Dawn does not synchronize calls on one device, so every call intellect makes
on a device, from compiling a kernel to reading its output back, holds that
device's mutex. Kernels on one adapter can therefore be compiled, run and
destroyed on several threads; their calls take turns. A destructor releases
its buffers and pipelines without the mutex, because Dawn locks what an
object's last release reaches. Do not run or rebind one kernel from two
threads at once.

Adapter requests and device creation hold one mutex for the process:
`webgpu_adapters()`, `webgpu_availability()` and the first compile on an
adapter. Dawn creates its Vulkan connection on an instance's first adapter
request without a lock, so eight threads making the first requests at once
crashed the process in 20 of 20 runs on an RTX 5070 before intellect
serialized them
([measurement](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-29-webgpu-threads.md)).

When Dawn loses a device, a later run on it fails with `device lost:` and
Dawn's reason. Dawn reports the loss inside the call that notices it, on that
call's thread, which already holds the device's mutex. That is measured for a
forced loss on Vulkan; on Metal, Dawn's source leaves a loss its completion
handler sees to a later call that processes it.

## Generate WGSL

`generate(expression, {Backend::WGSL})` returns one WGSL module with an entry
point per stage, `kernel_stage_0`, `kernel_stage_1`, and so on. Each entry
point declares only the buffers its stage binds, in group 0 from binding 0:
the buffers it reads, in argument order, then the one it writes.
`GeneratedKernel::launches` gives each stage's buffers, workgroup count, and
`source`, a module with only that stage's entry point and the helper functions
it calls.

Most stages use 256 invocations per workgroup, one per output.
`ScheduleMode::Default` gives three kinds of stage another shape. The first
two follow the WebGPU rules of
[the default recipe](performance.md#the-default-recipe):

- A matmul, or a sum or mean of a product over axes other than the trailing
  ones, as `nn::conv2d` is, takes an [output block](#output-blocks): each
  invocation computes up to 8 by 4 outputs, as lanes that the
  [transformation](performance.md#loop-transformations) `Unroll` adds.
  Every output still adds its terms in the sequential order.
- A reduction of 64 or more contiguous terms gets one workgroup of 64, 128, or
  256 invocations per output: the [transformation](performance.md#groups)
  `{Group, 1, n}`. The invocations read neighboring terms and add their
  partial results in a tree, so a sum rounds differently from the sequential
  loop. A min or max carries the step of each invocation's selection through
  the tree, so the first NaN and the later of tied terms, signed zeros
  included, win as in the sequential loop, and it matches `Baseline` bit for
  bit ([numerical behavior](#numerical-behavior)).
- An attention, `matmul(nn::softmax(scores), v)`, masked or not, runs as
  [one stage that stores no scores](#attention): an invocation per query row
  and a workgroup of 64 rows.

`ScheduleMode::Baseline` keeps every stage at one invocation per output.

```sh
intellect --emit wgsl emit matmul
intellect --emit wgsl run matmul
```

### Output blocks

One invocation per output loads both operands of every product itself, so a
matmul or convolution spends most of its time loading. An output block gives
each invocation `m` x `n` outputs instead: `m` neighbors along one output
axis times `n` along a later one, each an `Unroll` of that axis.
Each output has its own accumulator and adds its terms in the scalar order,
and one load of a factor serves every output along an axis the factor does
not vary over. The invocation reads the storage buffers directly and uses no
workgroup memory.

- A matmul blocks its output rows by its columns. The rows share each load of
  the right operand, and the columns each load of the left.
- A sum or mean of a product `f * g` blocks the innermost output axis that
  only `g` varies over by the innermost that only `f` varies over. For
  `nn::conv2d` these are the output channels, which share the input window,
  and the output columns, which share the weights. A sum with one such axis
  takes lanes along it alone.

`Default` takes 8 lanes along the outer axis and 4 along the inner. It halves
a count until it divides its axis, then halves the larger count while the
stage would run fewer than 2^14 invocations. A stage left with one lane, such
as a matmul under 2^15 outputs or one whose output rows and columns are both
odd, keeps one invocation per output, as do min and max.

Measured on an RTX 5070 with Dawn on Vulkan (Linux, driver 595), one stage at
a time, the median of 12 runs after 2 warm-ups:

| Stage | One per output | 8 x 4 block | Speedup |
| --- | ---: | ---: | ---: |
| matmul, 8192 x 320 x 320 | 0.95 ms | 0.25 ms | 3.9x |
| matmul, 2048 x 1280 x 1280 | 3.82 ms | 0.80 ms | 4.8x |
| matmul, [16, 4096, 40] by [16, 40, 4096] | 10.77 ms | 2.89 ms | 3.7x |
| matmul, [16, 4096, 4096] by [16, 4096, 40] | 11.13 ms | 3.96 ms | 2.8x |
| 3x3 convolution, `x` [2, 320, 64, 64] to 320 channels | 7.08 ms | 1.54 ms | 4.6x |
| 3x3 convolution, `x` [2, 1280, 16, 16] to 1280 channels | 7.60 ms | 1.89 ms | 4.0x |
| 1x1 convolution, `x` [2, 320, 64, 64] to 320 channels | 0.99 ms | 0.24 ms | 4.1x |
| 3x3 convolution, `x` [1, 256, 256, 256] to 256 channels | 36.5 ms | 7.16 ms | 5.1x |

Blocks of 4 x 8 ran the 3x3 convolutions of 16x16 to 64x64 outputs 10 to 14%
faster than 8 x 4, but 1x1 convolutions and matmuls half as fast, and 8 x 8
and 4 x 4 ran no faster than 8 x 4. A tile of both operands in workgroup
memory, as the [CUDA matmul](performance.md#strict-tiled-matmul) uses, ran
matmuls 12 to 17% faster than 4 x 4 blocks, slower than 8 x 4, and
convolutions 1.4 to 1.9 times slower. With few invocations the GPU idles: a
3x3 convolution to [2, 1280, 8, 8] took 1.48 ms in 5,120 invocations of 8 x 4
and 0.87 ms in 20,480 of 2 x 4.

Three more rules serve these stages, in every mode:

- A reduction's steps run as nested loops, one for each axis the sum's index
  divides by, so a convolution's terms need no division. In flat loops the
  3x3 convolutions above ran 1.3 to 1.5 times slower.
- A WGSL plan stores a value that a reduction reads more than once per
  element, the first elementwise value or permute under a factor that is
  broadcast over the outputs, as the
  [store rule](performance.md#stored-and-recomputed-values) decides, and
  always such a permute. A convolution without padding reads each input
  element once per output channel and kernel tap, so a producer fused into it
  runs that often. A 1x1 convolution of 320 channels over a group norm's
  result, [2, 320, 64, 64], took 13.7 ms with the norm's division in every
  term. Read through a permute, neighboring invocations load addresses a
  stride apart: the same convolution over a [2, 4096, 320] value permuted to
  channels first took 4.0 ms in blocks, against 0.62 ms with the permute
  stored, its copy included. Padded inputs were stored already
  ([reduction prologues](performance.md#reduction-prologues)).
- Neighboring invocations that read one element of an
  [f16 or bf16 input](operations.md#narrow-inputs), as a convolution's
  output columns read its weights, would each widen it on every step. When an
  input's index is a sum of loop variables times constants and aligned groups
  of invocations read the same element, the stage runs its outermost reduction
  loop in chunks: the workgroup widens every element a chunk reads once into
  a tile of workgroup memory, at most 16 KiB, between two barriers, and the
  terms read the tile. Groups of 2 invocations or more get a tile for f16,
  whose widening takes about a dozen operations, and of 64 or more for bf16,
  whose widening takes three. Inputs of 8 bits or fewer get no tiles: no
  tile was timed for them. A stage with tiles keeps the invocations past
  its outputs so that the whole workgroup reaches each barrier, and skips
  their stores; one with fewer than 2^16 invocations runs workgroups of 128,
  so that twice as many hide each other's barriers. Elements that no two
  invocations share, as a decode mat-vec reads its weights, are widened as
  they load. A chain of 8 of Stable Diffusion's 3x3 convolutions, `x`
  [2, C, S, S], ran in (ms, median of two interleaved passes of 15 runs):

  | C, S | float32 | f16 per element | f16 tiles | bf16 per element | bf16 tiles |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | 1280, 8 | 6.9 | 14.4 | 8.0 | 6.6 | 6.6, per element |
  | 1280, 16 | 15.2 | 50.1 | 17.0 | 19.2 | 16.9 |
  | 640, 32 | 14.7 | 35.4 | 14.4 | 18.3 | 14.3 |
  | 320, 64 | 13.3 | 31.3 | 12.7 | 16.2 | 12.5 |

  The per-element columns are the loads before tiles, when the f16 widening
  also branched on the exponent; the branch alone made these convolutions up
  to 1.5 times slower. Widened per element or through a tile, every element
  keeps its exact bits, so the results match float32 weights widened on the
  host
  ([benchmarks/studies/2026-11-19-wgsl-narrow-tiles.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-19-wgsl-narrow-tiles.md)).

An explicit plan may put a block on any WGSL stage whose compute is a nonempty
matmul, sum, mean, min or max: `unroll_axis(stage, axis, lanes)` returns the
stage's schedule with `lanes` neighbors along output axis `axis`. Each count is
2 or more and divides its axis, and a stage has at most 64 lanes, along any
number of axes. Edit the plan, then regenerate the source and launches
together with `generate_wgsl`:

```cpp
#include "intellect.hpp"
#include "backends/webgpu/render.hpp" // not included by intellect.hpp
#include <utility>

GeneratedKernel k = generate(matmul(a, b), {Backend::WGSL}); // [512, 64] by [64, 256]
auto &stage = k.plan.stages[0];
stage.schedule = {};                       // Default's own lanes
stage.schedule = unroll_axis(stage, 0, 4); // 4 rows
stage.schedule = unroll_axis(stage, 1, 4); // by 4 columns
WgslCode code = generate_wgsl(k.plan, k.kernel_name);
k.source = std::move(code.source);
k.launches = std::move(code.launches);
auto kernel = WebGpuKernel::compile(std::move(k));
```

A blocked launch dispatches enough workgroups for one invocation per group of
lanes, `outputs / lanes` of them.

### Attention

Stored, an attention writes a tensor of its scores' size three times, as
the scaled scores, their exponentials and the probabilities: at 64x64,
Stable Diffusion's self-attention writes [2, 8, 4096, 4096] floats, 1 GiB,
each time. `ScheduleMode::Default` instead runs
`matmul(nn::softmax(matmul(q, k) * scale + mask), v)` as one stage, which a
plan prints as `schedule=wgsl_attention`. Each invocation computes one query row.
It keeps the row of `q` and its output row in registers, and its workgroup of
64 rows of one head copies the keys and values to workgroup memory a tile at a
time. For each tile, the invocation scores the tile's keys, adds the mask's
entries for them, raises its running
maximum to theirs, multiplies its sum and output by `exp(old maximum - new
maximum)`, and adds each key's `exp(score - maximum)` and its weighted value.
It divides by the sum at the end. This is an online softmax.

A plan's stage reason reads `masked attention with an online softmax over N
keys` when a mask adds to the scores.

The planner fuses an attention when all of these hold:

- The scores are `matmul(q, k)`, or that product times or divided by a scalar
  constant, plus a mask or not, and the softmax is `nn::softmax` over their
  last axis. The mask broadcasts into the scores' shape as any elementwise
  operand does, so GPT-2's `[256, 256]` causal mask serves its 12 heads.
- Nothing outside the attention reads the scores, the softmax or its parts.
  An attention that also returns its weights keeps them stored.
- `q`, `k`, `v` and the mask are inputs, stored values (such as GPT-2's and
  CLIP's projections, a matmul plus a bias), or reshapes and permutes of them,
  which the stage reads in place. A `q` or `k` computed by an elementwise
  operation is stored first. A computed mask fuses only when the plan stores
  it anyway: the suite's `where(less(i, j), -1e9, 0)` mask, which every head
  reads, is a `[1024, 1024]` stage before its attention, and a gathered mask
  is a stage of its own. When the planner instead inlines a mask, as it
  usually does one computed elementwise with the scores' full shape and read
  once, the scores stay stored.
- The key head and the value head are 1 to 80 wide, there are at least 64
  queries, and the scores would hold at most `INT_MAX` elements. A wider head
  is not worth fusing ([below](#wider-heads)), and neither is a cached decode
  step's attention of a few query rows ([below](#few-queries)).

`nn::log_softmax`, a mask or scale applied to the scores in another order,
`ScheduleMode::Baseline` and every other backend keep the scores stored. So
do the VAE's single head of 512 and Stable Diffusion's attention at 16x16 and
8x8, with heads of 160.

A tile holds the largest power of two of keys, up to 64 and up to the key
count rounded up to a power of two, whose keys and values fit the 16 KiB of
workgroup storage that WebGPU guarantees: 32 keys at a head of 40 and 16 at
80. The stage unrolls the work of a tile and a head into flat
statements. It dispatches one workgroup per 64 queries of each head.

The stage reorders the sums of the scores' dot products, of the softmax and
of the output, and rescales the last two whenever the maximum grows, so its
results round differently from `Baseline`'s, which
[`SumOrder::Strict`](performance.md#graph-optimization-versus-schedules)
forbids. With special values it mostly gives what the stored plan gives: a
NaN in a row of `q` makes the row NaN, a row whose scores are all `-inf`
gives NaN, and `-inf` scores before a finite one weigh 0, so a causal
mask's `-inf` entries weigh 0 and a row it masks entirely gives NaN. Two
cases differ.
The stage divides by the sum only at the end, so values of `v` near the
float32 maximum can overflow to `inf` where the stored plan stays finite. And
an infinite value in `v` makes the outputs it weighs infinite even where the
stored plan's weight for it underflows to 0, which gives NaN there. The
stage's scalar program, which the linearizer still emits and checks,
recomputes the row's maximum and sum for each output instead of storing
them.

On an RTX 5070 with Dawn on Vulkan (Linux, driver 595), Stable Diffusion's
attention takes, per block and per denoising step, with each stage submitted
and waited for alone (median of 3 runs, which spread by under 1%):

| Attention | Stored | Fused |
| --- | ---: | ---: |
| 64x64 self, 4096 queries and keys, head 40 | 17.38 ms | 3.89 ms |
| 64x64 cross, 77 keys | 0.64 ms | 0.17 ms |
| 32x32 self, 1024 queries and keys, head 80 | 1.68 ms | 0.64 ms |
| 32x32 cross, 77 keys | 0.33 ms | 0.11 ms |

Stored, the 64x64 self-attention is six stages: the scaled scores 2.72 ms,
their maximum 1.78 ms, the exponentials 3.60 ms, their sum 1.77 ms, the
division 3.59 ms and the product with `v` 3.93 ms. The step stores 0.38 GB
of scratch instead of 3.5 GB, and its peak GPU memory fell from 8.5 to
5.5 GiB.

Timed on the GPU instead, with a timestamp before and after each stage (the
median of the calls after a second of warm-up, in two processes that agree
within 2%), a masked attention takes half to two thirds of its stored time
on an RTX 5070 and an RTX 3060 Ti:

| Attention | 5070 stored | 5070 fused | 3060 Ti stored | 3060 Ti fused |
| --- | ---: | ---: | ---: | ---: |
| GPT-2's, 12 heads of 64 over 256 positions | 93 µs | 47 µs | 435 µs | 292 µs |
| CLIP's, 12 heads of 64 over 77 tokens | 43 µs | 22 µs | 154 µs | 104 µs |
| SmolLM2-360M recomputing 512 positions | 281 µs | 159 µs | 1,393 µs | 740 µs |

The stored times include the copies of `q` and `k` into their matmuls'
layouts, which the fused stage reads in place. On the RTX 5070 a GPT-2 chat
token at a context of 256 takes 13.8 ms of GPU instead of 14.4, and CLIP's
encoder 10.2 ms instead of 10.5
([benchmarks/studies/2026-11-26-webgpu-attention-share.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-26-webgpu-attention-share.md)).

### Few queries

A cached decode step's attention has one query row per head, three for
SmolLM2-360M's grouped heads, and is 15% to 30% of a SmolLM2 token's GPU
time on an RTX 5070. A row per invocation would leave 63 of a workgroup's
64 idle, so a variant that gave each row a workgroup and split its keys
among the invocations was built and measured
([`split-keys.patch`](https://github.com/KrispWaffle/intellect/blob/bench-archive-2026-11/benchmarks/2026-11-26-webgpu-attention-share/split-keys.patch)).
Its kernel beat the stored stages at up to 4 rows of up to 1,024 keys on
both GPUs (SmolLM2-1.7B's took 31 µs against 67 stored on the 5070, and 128
against 251 on the 3060 Ti), and the suite's SmolLM2-360M decode ran 13%
faster with it on the RTX 5070, but 3% slower on the RTX 3060 Ti, where in
that step it took 125 µs a layer against 129 µs for the stored stages. A plan cannot tell the two GPUs
apart, so it is not adopted, and a decode step's attention stays stored.

### Wider heads

An invocation keeps its row of `q` and its output row in registers, so a
wider head spills them and holds fewer keys per tile. With the limit moved,
8 heads over 1,024 queries and keys took, stored against fused, on the RTX
5070: 679 against 247 µs at a head of 64, 685 against 366 µs at 80, 714
against 454 µs at 96, 876 against 611 µs at 112, 874 against 802 µs at 128
and 1,054 against 1,251 µs at 160; the RTX 3060 Ti agreed, with 160 a loss
of 3%. Stable Diffusion's heads of 160 lose at its sizes on both, 185
against 284 µs at 256 queries and 52 against 76 µs at 64 on the 5070, and
the VAE's single head of 512 over 4,096 positions takes 5.7 ms stored and
92 ms fused (19 and 203 ms on the 3060 Ti). No model in the examples has a
head between 81 and 159, so the limit stays at 80.

A stage that splits a head across invocations could fuse the rest, but at
most it saves what those attentions take stored: Stable Diffusion's heads of
160 take 1.25 ms of a 0.22 s step, and the VAE's attention 5.3 ms of a 0.27 s
decode, once per image. So it is not built.

The stage packs scalar loads of `q`, `k` and `v` into `vec4`s, from
`array<f32>` bindings, or `array<u32>` ones that widen as they load for
narrow inputs. Binding float32 ones as `array<vec4<f32>>`
saved 4% at Stable Diffusion's 64x64 on the RTX 5070 and 9% on the RTX
3060 Ti, but cost 16% at 32x32 on the 5070 and 20% at a head of 128 on the
3060 Ti, about 0.25 ms of a 5070 step on balance, so the bindings stay
scalar.

## Export for the browser

`export_webgpu(kernel, dir, runtime_inputs)` writes a generated WGSL kernel
into a folder:

| File | Contents |
| --- | --- |
| `NAME.json` | Buffers, stages with each stage's WGSL module, named inputs, the output, and the limits the kernel needs. |
| `NAME.safetensors` | Every other input's current values. |
| `intellect-webgpu.js` | The browser runtime that loads and runs them. |

`runtime_inputs` names the inputs a page sets on each run, such as token ids,
each tensor under one name. Every other input is stored with the values it
holds. An [f16 or bf16 input](operations.md#narrow-inputs) is stored as
`F16` or `BF16` with its bits unchanged, and a u8, u4, e2m1, e4m3 or e8m0
input as `U8`, a one-dimensional tensor of its bytes. Its buffer in `NAME.json` names its
`storage` and its number of `elements`; the runtime checks the stored
tensor's size against them and uploads its bytes as they are, and the kernels
widen each element as they load it, so the page holds the weights in a half,
a quarter or an eighth of the GPU memory float32 takes. A float32 input is stored as float16 when float16
holds every one of its values bit for bit, as a mask of 0 and -infinity, and
as float32 otherwise, so a page computes on the values the program held and
gives the logits a native run gives. The runtime widens these float16 values
back to float32 when it loads. A float32 checkpoint downloads in half the
bytes once it is rounded to bf16 at load
([`nn::Float32s::RoundToBF16`](api.md#checkpoint-files), `--bf16` in the GPT-2
programs), which changes its values. An input
whose values are all +0 is not stored, since a new WebGPU buffer starts
zeroed. A page passes `Float32Array`s, so export refuses a narrow tensor
named in `runtime_inputs`.

`export_webgpu(name, output, state, dir, runtime_inputs)` writes a program
with state instead, in the same files. `state` pairs each ARRAY tensor the
page keeps on the GPU with its new value, as a
[resident](api.md#updating-captured-tensors) `jit()` function's `write_back`
does. The output and the new values compile together into one program of
WGSL stages, and each run computes them all from the old state, reads the
output back, then copies each new value over its state on the GPU. An
exported program copies also where a resident function would
[update a state in place](api.md#states-updated-in-place). A state
must be float32, since each run writes float32 values over it, and starts
with its tensor's current values, also when `runtime_inputs` names it:
a run that passes it overwrites it, and a run that does not keeps it.
`NAME.json` lists each state's buffer, its new value's buffer and its shape
under `state`, and the loaded object's `state` repeats that list.

`intellect export` runs a program with an export folder:

```sh
intellect export examples/webgpu/gpt2_chat.cpp path/to/gpt2 -o examples/webgpu/out/gpt2-chat
python -m http.server --directory examples/webgpu/out/gpt2-chat
```

The program reads the folder with `export_directory()`, which is empty
when the program runs any other way, and writes it with `export_webgpu()`
along with any page files it copies there. The CLI runs the program in a fresh
folder and copies its files into `-o` only after a successful exit. A program
that writes nothing fails. `-o DIR` is also accepted after the program's
arguments. Exporting does not need Dawn or a GPU.

In a page, `loadKernel(name)` from `intellect-webgpu.js` fetches the two
files, requests a device with the adapter's largest limits, and returns an
object whose `run({input: Float32Array})` resolves to the output. Each array
holds exactly its input's element count; `run()` rejects one of another
length:

```js
import { loadKernel } from './intellect-webgpu.js';
const gpt2 = await loadKernel('gpt2');
const logits = await gpt2.run({ tokens, last });
```

It fetches with `cache: 'no-cache'`, so the browser asks the server whether a
cached file is current; `python -m http.server` answers an unchanged file with
304. Load a page's other files with the module's `fetchFile(url)` for the same
reason. Pages served one after another from one address share file names such
as `vocab.json`, and a plain `fetch` can reuse another page's cached copy
without asking. A worker script and the modules it imports take no cache
option, so the example pages fetch `worker.js` and those modules with
`cache: 'no-cache'` before they start the worker, which refreshes the cached
copies.

[gpt2_chat/](https://github.com/KrispWaffle/intellect/tree/main/examples/webgpu/gpt2_chat)
holds the chat page `gpt2_chat.cpp` exports: a Web Worker runs the tokenizer,
the model, and sampling, and the page streams each token as it arrives.

[gpt2.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/webgpu/gpt2.cpp)
prints GPT-2's `--top` most likely next tokens for a prompt, or for each line
you type when you give none. It runs on CUDA when CUDA is available and on the
CPU otherwise. Pass `--webgpu` to run it on WebGPU:

```sh
intellect examples/webgpu/gpt2.cpp path/to/gpt2 --webgpu The capital of France is
```

Both GPT-2 programs take `--bf16`, which rounds the float32 checkpoint to bf16
as it loads ([`nn::Float32s::RoundToBF16`](api.md#checkpoint-files)):
half the memory, and logits within 0.72% of the largest one.

## SmolLM2 chat

GPT-2 only continues text.
[smollm_chat.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/webgpu/smollm_chat.cpp)
chats with a model trained to follow instructions,
[SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)
(`config.json`, `model.safetensors`, `vocab.json`, and `merges.txt`; the
other SmolLM2 instruct sizes load too):

```sh
intellect examples/webgpu/smollm_chat.cpp path/to/SmolLM2-360M-Instruct
intellect export examples/webgpu/smollm_chat.cpp path/to/SmolLM2-360M-Instruct -o examples/webgpu/out/smollm-chat
```

SmolLM2 is a Llama model, and
[smollm.hpp](https://github.com/KrispWaffle/intellect/blob/main/examples/webgpu/smollm.hpp)
composes its RMSNorm, rotary positions, grouped-query attention, and SwiGLU
from intellect's operations. Each message becomes a turn in SmolLM2's chat
template. Its tokenizer is GPT-2's, except that every digit is its own piece.
The terminal program and the page in
[smollm_chat/](https://github.com/KrispWaffle/intellect/tree/main/examples/webgpu/smollm_chat)
share `gpt2_chat`'s tokenizer.

The terminal program and the page keep each layer's keys and values for a fixed context,
512 tokens by default, in a [resident](api.md#updating-captured-tensors)
`jit()` function: one call runs one token at its position, writes that
position's keys and values into the caches with `scatter`, and attends over
the caches with later positions masked. Shapes stay fixed, so the function
compiles once. A prompt runs one token per call, and a reply runs each token
once as it is sampled. When a conversation outgrows the context, its oldest
turns are dropped and the system prompt stays; the turns after the system
prompt then run again, since their positions moved. In this step each linear
layer is a sum over the weight's rows, `sum(weight * x, {1})`, which reads the
weight in place: `matmul(x, transpose(weight))` stored a transposed copy of
every weight on every token.

`nn::load` keeps SmolLM2's bf16 weights, so they stay
[bf16](operations.md#narrow-inputs) on every device and in the browser
export, and each token reads half the bytes. Every load widens
them exactly, so the logits are the same as from float32 weights: on an
RTX 5070 through Dawn, SmolLM2-360M gave the same logit bits from bf16 and
widened weights for five cached tokens. `--f32` widens them on every device.
Cached decoding of SmolLM2-1.7B on that GPU ran at 105 tokens/s with bf16
weights and 66 tokens/s with float32, with the same logits
([benchmarks/studies/2026-11-17-narrow-weights.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-17-narrow-weights.md)).

`--no-cache` instead compiles one forward pass over the whole context and runs
it again for every token, as `gpt2_chat` does. `intellect export` writes the
cached step with `export_webgpu`'s state, and the page's worker runs the
tokens its caches lack, as the terminal program does.
`webgpu.smollm_cache` runs both on a small random model and compares their
logits at every position, including after a dropped turn and at a full
context.

`--gpu-layers N` runs the last N layers on the GPU and the rest of the model
on the CPU, as llama.cpp's `--n-gpu-layers` does, for a model whose weights
do not all fit in the GPU's memory. `--gpu-layers BEGIN:END` runs layers
BEGIN up to END - 1 there instead. The embedding, which also projects the
logits, stays on the CPU. The option needs the cache, and `intellect export`
refuses it. It [places](api.md#one-model-on-two-devices) those layers'
weights and caches on the GPU and compiles the step for the CPU, and the
step splits itself where the devices change. With layers 6
to 17 of SmolLM2-1.7B's 24 on an RTX 5070 and the other 12 on a Ryzen 7
7800X3D, greedy decoding ran at 22.9 tokens/s through CUDA and 22.4
through WebGPU, against 13.3 on the CPU alone and 126 and 106
on the GPU alone. Through CUDA the GPU held 1.9 GiB instead of 3.8 GiB, and every
logit at 128 positions stayed within 1.2e-6 of the position's largest logit
in the all-CPU run
([benchmarks/studies/2026-11-23-split-layers.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-23-split-layers.md)).
`nn::load` [maps the checkpoint](api.md#checkpoint-files), so the host can
give back the bf16 weights of the layers on the GPU: that split's process
peaked at 2.49 GiB of host memory through CUDA, where it held 3.99 GiB while
the host kept every weight
([benchmarks/studies/2026-11-24-mapped-weights.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-24-mapped-weights.md)).
The split's CPU programs take 38.6 of its 43.6 ms per token, going by their
fastest calls, so it gains what the GPU's layers stop costing the CPU and no
more. `webgpu.smollm_cache` and
`cuda.smollm_cache` decode a small random model split this way and compare
with an all-CPU decode.

On an RTX 5070 with Vulkan on Linux, context 512, `--temperature 0` and
float32 weights on the GPU, as `--f32` gives, the same four-message
conversation gave the same replies token for token both ways. Each later
reply, its prompt included, ran at:

| Model | `--no-cache` | Cache | One cached token | GPU memory, `--no-cache` / cache |
| --- | --- | --- | --- | --- |
| SmolLM2-360M-Instruct | 11.6 to 12.3 tokens/s | 58 to 117 tokens/s | 6.0 ms | 1.7 / 1.7 GB |
| SmolLM2-1.7B-Instruct | 3.1 to 3.3 tokens/s | 24 to 50 tokens/s | 14.9 ms | 7.2 / 7.0 GB |

The first reply also uploads the weights. The page in headless Chromium 141
gave the same four replies for SmolLM2-360M, with the temperature set to
nearly 0 in its worker, at 22 to 103 tokens/s against 10.9 to 12.3 for the
page that runs the whole context, also with float32 weights on the GPU. The
page downloads 724 MB of bf16 weights and keeps them as bf16 on the GPU,
instead of 1.45 GB of float32. The runtime writes each tensor to its GPU
buffer as its bytes arrive, so the page never holds the whole file, and it
loads SmolLM2-1.7B's 3.4 GB: in headless Chromium 141 on the RTX 5070 it
loaded in 4.8 to 6.6 s from a local server and decoded 128 tokens greedily with
the same logits, bit for bit, as the terminal program, at 76 to 79 tokens/s
against its 105
([benchmarks/studies/2026-11-19-smollm2-browser.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-19-smollm2-browser.md)).
With `--temperature 0`, an 80-token reply matched a float32 NumPy port of
Hugging Face's Llama token for token.

## Stable Diffusion

[stable_diffusion.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/webgpu/stable_diffusion.cpp)
generates a 512x512 image with Stable Diffusion 1.5 from the diffusers
files of
[stable-diffusion-v1-5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)
(`text_encoder/`, `unet/`, `vae/`, and `tokenizer/`; the fp16 files load too):

```sh
intellect examples/webgpu/stable_diffusion.cpp path/to/sd-v1-5 "a horse in space" -o horse.png
```

It compiles three fixed-shape kernels and drives the loop from the host: CLIP's
text encoder (77 token ids to `[1, 77, 768]`), one DDIM step (the UNet at
batch 2 with and without the prompt, classifier-free guidance, and the update
to the next latent `[1, 4, 64, 64]`), and the VAE decoder (latent to
`[3, 512, 512]`), whose output the host writes as a PNG. GroupNorm, SiLU,
GEGLU, nearest 2x upsampling, and attention are composed from intellect's
operations in the example. Everything computes in float32, and the example
keeps the fp16 files' weights as [f16](operations.md#narrow-inputs),
which the kernels widen as they load: the UNet holds 1.7 GB of weights on the
GPU instead of 3.4 GB. `--f32` widens them to float32 at load instead, and
gives the same image. On an RTX 5070 each step takes 0.224 s either way, and
decoding 0.32 s with f16 weights against 0.37 s; before
[f16 tiles](#output-blocks) a step with f16 weights took 0.40 s
([benchmarks/studies/2026-11-19-wgsl-narrow-tiles.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-19-wgsl-narrow-tiles.md)).

On an RTX 5070 with Vulkan on Linux, a 20-step image takes about 14.5 s:
compiling the three kernels 3 s (7 s before the driver has cached their
shaders), each step 0.23 s after a first of 1.2 s, decoding 0.37 s, and the
rest loading weights (measured with float32 weights). Before [fused attention](#attention) a step took
0.30 s and the image about 16 s. Before [output blocks](#output-blocks) a
step took 1.31 s, decoding 2.0 s, and the image 39 s.

To run it in a browser instead, export it and serve the folder:

```sh
intellect export examples/webgpu/stable_diffusion.cpp path/to/sd-v1-5 -o examples/webgpu/out/sd-web
python -m http.server --directory examples/webgpu/out/sd-web
```

The page in
[stable_diffusion/](https://github.com/KrispWaffle/intellect/tree/main/examples/webgpu/stable_diffusion)
takes a prompt, step count, guidance scale, and seed, and draws the image on a
canvas with a download link. A Web Worker runs a port of the CLIP tokenizer and
the same DDIM loop, so the three kernels and their 2.1 GB of float16 weights
share one GPU device and one pool of scratch memory (`createScratch()`). The
page needed about 6.9 GB of GPU memory before
[fused attention](#attention) and 3.1 GB since: in headless Chromium 141 on
an RTX 5070 the GPU's used memory peaked at 3,122 MiB while it loaded and
drew two images, against 3,144 MiB for the native example's 20 steps and
decode
([measurement](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-26-webgpu-attention-share.md)).
With less free, it reports the error instead of drawing. Its noise generator differs from the C++ example's, so
one seed gives different images in the two. In headless Chromium 141 on an
RTX 5070, the page loads its weights from a local server in 4.6 to 4.8 s,
takes 0.43 s a step, and turns a prompt into a 20-step image's pixels in
9.0 s
([measurement](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-sd-browser.md));
timed again with the memory above, a step took a median 0.431 s and an image
9.0 to 9.2 s. Native Dawn runs the same step in 0.22 s.

## Numerical behavior

WGSL does not promise IEEE-correct rounding, so WebGPU results are compared
with host references within a tolerance rather than bit for bit. The WebGPU
tests run the shared numeric corpus with relative tolerance `1e-5`, or `1e-4`
for math functions, plus an absolute `1e-6`. On an RTX 5070 with D3D12 and
an RTX 3060 Ti with Vulkan:

- Subnormal inputs flush to zero. `log` of the smallest negative subnormal is
  `-inf` instead of NaN, and gradients that branch on a subnormal's sign
  treat it as zero.
- `sin` and `cos` reduce their argument by `pi / 2` and stay within 4 ulp of
  the exact result for `|x| <= 1e5`. Beyond that they return some value in
  `[-1, 1]`, and infinities and NaN return NaN.
- WGSL has no `erf`; intellect evaluates a polynomial within one float32 ulp.
- `pow` follows C's `powf` for negative bases, signed zeros, and the bases
  and exponents C fixes at 1, which WGSL's `pow` leaves undefined.
- The shader compiler may fuse a multiply and an add into one rounding. A sum
  of large products that cancels, or a result that divides by one, can then
  differ by more than the tolerance. On the RTX 3060 Ti with Vulkan (driver
  575) a convolution's `acc + x * w` loop fuses: an output of the numeric
  corpus's `conv2d_padded_bias` matches a sequential `fma` chain bit for bit,
  where the host reference rounds each product first, and the two differ by
  1.24 times the tolerance. `webgpu.hardware` holds that case to the bound any
  two orders of its sums share instead.
- On the RTX 3060 Ti with Vulkan the shader compiler folds `(x + y) - x` in
  one stage to `y`. float32 rounds `x + y` first, so the two differ by up to
  half an ulp of `x + y`, far beyond the tolerance of `y` when `|x|` is much
  larger.
- The same compiler adds terms it can compute from constants first, as
  `(x + c1) + c2` to `x + (c1 + c2)`, which can differ by an ulp.
- WGSL lets an implementation assume no infinity or NaN occurs. On D3D12
  infinities keep their sign and NaN stays NaN. On Vulkan the compiler folds
  `x - x` to 0, so softmax over a single `inf` or NaN gives 1 instead of NaN.
  An RTX 5070 with Vulkan on Linux (driver 595) also drops a store whose
  value it computes from an infinity that the shader holds as a constant, or
  computes from constants: `x * inf` and `x * exp(100)` write nothing, so the
  output keeps what its buffer held before the call. It folds `0 * x` to 0:
  leaky ReLU with slope 0 gives 0 for `-inf`, and `pow(-inf, 0.5)` gives NaN
  instead of `inf`. An infinity read from a buffer keeps its value.
- A min or max copies one of its terms, so the bit comparison holds: under
  `Default` and every group of 64 to 256 invocations over 2 or more terms, it
  gives `Baseline`'s bits for tied `-0` and `+0` and keeps the first NaN's
  payload, on an RTX 5070 with Vulkan on Linux (`webgpu.hardware`).

`tests/webgpu/hardware_tests.cpp` lists each corpus case that differs, with its
reason, and still runs it to check that every output whose reference is finite
is written.

A [narrow input](operations.md#narrow-inputs) binds as
`array<u32>`, two f16 or bf16 elements to a word, four u8, e4m3 or e8m0, or
eight u4 or e2m1. A u8 or u4 load shifts and masks its integer out of the word
and converts it, which is exact. An f16, bf16, e2m1, e4m3 or e8m0 load builds
the float32 bits with integer operations and `bitcast`s them, except that an
f16 subnormal, `m` times 2^-24, is `f32(m)` times 2^-24, and an e4m3 one `f32(m)`
times 2^-9, exact and a normal float32, so no float arithmetic touches a
subnormal, `-0`, infinity or NaN. The WGSL specification still lets an implementation
flush a subnormal that `bitcast` produces, where a float32 load keeps the
stored one, so a bf16 subnormal and e8m0's 0, 2^-127, are exact only on an
implementation that keeps them. Infinities, NaN and the sign of zero have the latitude any float32 value
has in WGSL. Every normal value is exact. On the adapters below, every pattern
of both types keeps its bits. `execution.storage_webgpu` reads every pattern of each type, and
every u8, u4, e2m1, e4m3 and e8m0 code, bit for bit on an RTX 5070 with Vulkan on Linux, and
`webgpu.browser` does in Chromium 141 on the same GPU, and on SwiftShader. A stage widens each element
once where several lanes of an output block read it, and once per workgroup
where its invocations share it ([output blocks](#output-blocks)).

## Limits

- An invocation adds the terms of its outputs sequentially; only a tree
  reduction splits a sum across invocations. Only an attention with heads of
  at most 80 and at least 64 queries [runs as one stage](#attention); another,
  such as a cached decode step's, stores its scores.
- An output block needs lane counts that divide its axes, so a matmul or
  convolution whose blocked axes are odd keeps one invocation per output.
- A stage binds at most 8 storage buffers, the number WebGPU guarantees, so
  an exported kernel runs on every adapter. A stage that would read more than
  7 stores part of its value as a stage of its own, the part that reads the
  most buffers that still fit: a `concat` of 12 tensors runs as two stages.
  When that part lies inside a fused epilogue and a
  [matmul epilogue](performance.md#matmul-epilogues) or
  [reduction epilogue](performance.md#reduction-epilogues) may end at it, the
  epilogue ends there and the rest of the chain becomes the next stage.
  Otherwise the matmul or reduction gets a stage of its own. Native Dawn runs
  the same plans, so a native run checks what an exported page runs, though
  its device may allow more: 16 on an RTX 5070 with Vulkan. No model
  intellect runs on WebGPU reaches the cap: Stable Diffusion, GPT-2, SmolLM2
  and every `benchmarks/suite` program plan the same with 16. On graphs built
  to exceed it, the extra stages add up to 7 µs to a small kernel's run and
  6% to a 12-way `concat` of 4 MB tensors
  ([measurement](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-wgsl-buffer-cap.md)).
- Each buffer may hold at most the adapter's `maxStorageBufferBindingSize`
  bytes. Compiling checks it, and the adapter's
  `maxStorageBuffersPerShaderStage` for a plan edited past 8 buffers.
- A stage's workgroup count must fit in two dimensions of
  `maxComputeWorkgroupsPerDimension`.
