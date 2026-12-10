# Performance schedules and benchmarks

This guide covers how a kernel's stages run: stage plans, the
[loop transformations](#loop-transformations) a stage's schedule is a list
of, [the default recipe](#the-default-recipe) that picks them, matmul and
reduction epilogue fusion, CUDA row groups and scatters, device residency and
verified scratch sharing, and [schedule search](#schedule-search). Everything
except the sums and means that `Default`
[reorders](#graph-optimization-versus-schedules) keeps the strict float32
contract described in [CUDA execution](cuda.md#stages-and-numerical-behavior).

A fast kernel is a recipe: CPU output blocks and lanes, split sums, CUDA
matmul tiles, reduction tiles, trees and output blocks are each a few
transformations of the stage's loop nest, written by a function such as
`unroll_flat`, `group_sum` or `shared_tile` and lowered by one linearizer.
`Default` picks each stage's recipe with one function, whose rules were each
measured on one or two machines, and the schedule search measures other
recipes, and plans no function writes, on the machine at hand. Three things
are [not transformations](#loop-transformations): CUDA row groups, scatters,
and the fold of a tree reduction's partials. Every schedule splits large C
stages across [CPU threads](#cpu-threads), and the lanes of a CPU block run
fused matmul epilogues.

Host CUDA calls upload only
[changed inputs](cuda.md#unchanged-inputs) and download their output on every
run. The explicit synchronous resident API does
not change that host behavior.

By default (`Precision::Strict`), no mode runs matmuls on Tensor Cores or
enables FMA. Qualifying CUDA matmuls use double-buffered `DEFINE_SHARED` operand
tiles (`16 KiB` for the 64x64x16 tile, within the 48 KiB per-block limit without
`cuFuncSetAttribute`) that overlap chunk `c + 1` global loads with chunk `c`
compute and reduce two `__syncthreads()` barriers per chunk to one, using
asynchronous `cp.async` copies on `sm_80+` and register-prefetched double
buffering on older targets while keeping `Baseline`'s exact float32 rounding.

An explicit opt-in `GenerateOptions::precision` (also available on
`GraphCompileOptions::precision`, defaulting to `Precision::Strict`) unlocks
fast-precision execution on CUDA:

- `Precision::FMA`: contracts multiply-adds into `__fmaf_rn` and compiles with
  `--fmad=true` over the double-buffered FP32 tiles.
- `Precision::TF32`: runs headerless inline-PTX `mma.sync` (`m16n8k8` TF32 with
  float32 accumulation) inside the double-buffered 64x64x16 tile on `sm_80+`,
  preserving fused matmul epilogues such as `relu(matmul + bias)` in one stage.
- `Precision::FP16` and `Precision::BF16`: run headerless inline-PTX `mma.sync`
  (`m16n8k16` with float32 accumulation) inside the double-buffered 64x64x16
  tile on `sm_80+`, preserving fused matmul epilogues.

On targets below `sm_80` (such as `sm_75`), Tensor Core modes and `cp.async` are
gated off before NVRTC compilation and fall back cleanly to double-buffered FMA
FP32 without emitting unsupported PTX. PTX disk cache keys include the NVRTC
compiler flags (`--fmad=false` vs `--fmad=true`) and source text, keeping strict
and fast-precision cache entries separate. Because PTX `mma.sync` accumulation
order and subnormal handling are hardware-defined, fast-precision modes trade
bit-exactness for throughput and are validated against float64 references using
error bounds relative to `sum_k |a b|` rather than bit-for-bit equality (see
the earlier unoverlapped studies in
[benchmarks/studies/2026-11-15-fma.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-15-fma.md)
and
[benchmarks/studies/2026-11-16-tensor-cores.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-16-tensor-cores.md)).
`Default` picks matmul tiles of
16x16, 32x32 and 64x64 outputs and the [reduction tile](#explicit-cuda-reduction-schedules)
of 64 outputs by 32 terms; other tiles are explicit plans or
[seeds of the search](#moves). Reassociated reductions exist only as CUDA
tree sum/mean stages, the sums of CUDA row groups, CPU split sums and WebGPU
workgroup sums.

## Graph optimization versus schedules

`GenerateOptions` has two independent settings:

- `optimize` (default `true`) rewrites the graph before planning. Its one
  rule folds `+`, `-`, `*` and `/` of two constants into a constant. It
  changes which operations exist.
- `schedule` (default `ScheduleMode::Default`) decides how the remaining
  stages execute. It never changes graph semantics.

Other rewrites were counted and left out. `x * 0`, `x - x`, `x + 0`,
`(x * c1) * c2` and `exp(a - log(b))`, the form of `exp(log_softmax(x))`,
occur in none of the 68 graphs that the training and basics examples, the
benchmark suite programs, and GPT-2 and SmolLM2 decoding optimize
([census](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-26-fp-leftovers.md)).
The first two would also turn a NaN or an infinity into 0 and hide a
diverging loss, and `cumsum` adds `+0` on purpose, to turn a `-0` sum into
`+0`.

All four combinations are valid. The CUDA runtime's `reuse_device_buffers`
setting is a third, separate axis: it changes allocation retention, and with it
whether host calls [skip unchanged inputs](cuda.md#unchanged-inputs), never the
plan. `reuse_scratch` separately permits verified lifetime sharing. The schedule
modes are:

- `Baseline`: one stage per matmul, axis reduction and the output, every stage
  scalar except [CPU](#cpu-scatters) and most [CUDA](#cuda-scatters) scatters,
  whose results match the scalar form bit for bit. Its only fusion is the
  [reduction prologue](#reduction-prologues): a
  reduction evaluates its single-consumer elementwise input in its own loop,
  and reads the [rows a gather picks](#gathered-rows) from the table there.
  It is the reference `Default` is compared with.
- `Default`, the default: fuses [matmul epilogues](#matmul-epilogues) such as
  `relu(matmul + bias)`, single-consumer elementwise reduction inputs, and
  same-shape reduction epilogues, on CUDA runs
  [row groups](#cuda-row-groups) such as layer normalization and softmax in one
  launch each, and on WebGPU runs an [attention](webgpu.md#attention) in one
  stage that stores no scores. It then gives each stage the transformations of
  [the default recipe](#the-default-recipe): lanes and split sums on C and
  LLVM, tiles, trees, blocks and output blocks on CUDA, output blocks and
  workgroup sums on WebGPU. Assembly stays scalar.

The two modes differ in results in one way, on every backend but assembly:
`Default` may add the terms of a sum or mean in another order than the scalar
loop, so those results may round differently from `Baseline`'s. A CUDA tree, a
CUDA row group, a C or LLVM split sum and a WebGPU workgroup sum do. A WebGPU
[fused attention](webgpu.md#attention) also reorders its matmuls' sums and
rescales its softmax's sum as its running maximum grows. No other operation
changes: min, max, other matmuls, elementwise operations, random draws,
gathers and scatters compute the bits `Baseline` computes from the same
operands. Each reordered sum has one fixed order, so repeated calls agree bit
for bit. `Baseline` is the only mode that keeps the scalar loop's bits
everywhere.

While no partial sum overflows, two orders of a float32 sum of n terms differ
by at most `2 n u sum|x|`, with u = 2^-24 and `sum|x|` the sum of the terms'
magnitudes. That is small against the magnitudes, but it can be many ulps of
the result when terms cancel or n is large. In the
[measurements](#cuda-reduction-launch-selection) below, a tree and
`Baseline`'s sum differed by at most 0.205 of that bound, and a sum of
1,048,575 terms by 1,423 ulps of its result. The measurements compared the two
orders with each other, not with an exact sum.

Neither order is the more accurate one for every input, and an order can
overflow where the other does not. Over 32 terms that start
`FLT_MAX, FLT_MAX, -FLT_MAX` and are otherwise 0, `Baseline` gives infinity and
a C split sum `FLT_MAX`; over terms that start `2^24, -2^24, 1`, `Baseline`
gives 1 and the split sum 0. The sequential order has the larger worst-case
bound, `(n - 1) u sum|x|` against about `(n / P + log2 P) u sum|x|` for P
partials.

`sum_order(mode, backend)` states the rule: whether the mode may combine a
sum's terms in another order than the scalar loop on that backend. It is
`SumOrder::Strict` under `Baseline` and always on assembly, and
`SumOrder::Reordered` under `Default` on C, LLVM, CUDA and WebGPU. A plan
from `plan_stages` reorders a sum only where it is `Reordered`; see
[loop transformations](#loop-transformations).

```cpp
GenerateOptions options{Backend::CUDA};
options.schedule = ScheduleMode::Default;
GeneratedKernel k = generate(matmul(a, b) + bias, options);
std::cout << pretty_print_plan(k.plan);
```

The `intellect` command line has no schedule option. Built-in graphs and
`intellect_kernel()` files use `Default`; ordinary programs choose schedules
through the C++ API.
There is no `GenerateOptions` setting for a stage's transformations, output
blocks or reduction chunks.
To request them, edit `GeneratedKernel::plan` and regenerate with `generate_c`,
`generate_llvm` or `generate_cuda`. Source generation still needs no compiler,
toolkit or device. Leave stages outside a schedule's supported shapes `Scalar`;
an explicitly illegal schedule is an error, not a request for silent fallback.

## Run and time both schedules

[`examples/basics/schedule.cpp`](https://github.com/KrispWaffle/intellect/blob/main/examples/basics/schedule.cpp) compares Baseline and Default
for `matmul(a, b) + bias`. Change `constexpr int n` to choose the square matrix
size; the example currently uses 4096. It prints both CUDA plans, compiles and
runs each schedule, and verifies every output against `2*n` plus that
schedule's bias, 10 for Baseline and 20 for Default, so neither schedule can
pass by reading the other's output.

```powershell
intellect examples/basics/schedule.cpp
ctest --test-dir build/cuda-msvc -C Release -R '^example\.schedule$' -V
```

Both need a CUDA-enabled build: `intellect` from it, and for CTest the build
directory. CTest configures runtime library discovery. See [CUDA setup](cuda.md) to configure a build first.
Without CUDA support or a usable device, the example prints the plans and exits
with 77; `--require` makes missing CUDA an error.

After one warm-up, it reports the average of 20 synchronous host calls for each
schedule and the Baseline/Default time ratio. Times include execution, output
downloads, and checking each input's `version`; the inputs do not
change, so only the warm-up uploads them. Compilation, warm-up, verification,
and printing are excluded. This is a simple end-to-end comparison; use the
[finite CUDA benchmark](benchmarks.md#cuda-schedules-and-buffer-reuse) for GPU-only
timings and measurements in rotating schedule order.

## Inspecting a plan

`GeneratedKernel::plan` is the `KernelPlan` that produced the source. To see
plans without generating code, call `plan_stages(root, backend, mode)` on a
lowered graph, as [examples/codegen/ir.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/codegen/ir.cpp) does for both modes and
for C and CUDA. Run `intellect examples/codegen/ir.cpp`; it needs no GPU.

`pretty_print_plan` prints one line per stage. For a 1024x1024x1024 matmul
plus bias on CUDA:

```text
Baseline:
stage 0 -> buffer 3 MATMUL %6 [1024,1024] schedule=scalar reads=[0,1] baseline scalar schedule
stage 1 -> buffer 4 ADD %7 [1024,1024] schedule=scalar reads=[2,3] baseline scalar schedule
Default:
stage 0 -> buffer 3 ADD %7 [1024,1024] schedule=split(0,1024)+local(0,16)+unroll(0,4)+local(3,16)+unroll(3,4)+share(6,16) compute=%6 reads=[0,1,2] strict 64x64x16 register-tiled matmul; fused matmul epilogue
```

Each `StagePlan` holds the stored `value`, the `compute` matmul, reduction,
gather or scatter (different from `value` only when fused; empty for a CUDA
row group, which evaluates its reductions itself), the destination buffer, the exact
sorted buffers it reads, its `StageSchedule` and a `reason`. A stage whose
schedule has [loop transformations](#loop-transformations) prints them as its
schedule, as in `schedule=split(0,64)+unroll(0,8)`. The reason says
why a stage has its schedule:

| Reason | Meaning |
|---|---|
| `baseline scalar schedule` | `Baseline` mode |
| `scalar elementwise or reduction stage` | an elementwise stage off WebGPU, or a C or LLVM reduction that takes no lanes or partials |
| `WGSL renders other stages as scalar loops` | a WebGPU elementwise stage, or a WebGPU matmul with a rank-1 operand, an empty output or zero K |
| `scalar gather or scatter stage` | a gather, or a WebGPU scatter or gather's table gradient |
| `CPU scatter by id position` | a C, LLVM or assembly [scatter](#cpu-scatters) or gather's table gradient, in every mode |
| `CUDA walk by id position` | a CUDA scatter or gather's table gradient on a tall table of narrow rows that the [walk's rule](#cuda-walks) takes, in every mode |
| `CUDA scatter by table row` | another CUDA [scatter](#cuda-scatters) or gather's table gradient whose rows pass the threshold, in every mode |
| `scalar scatter: rows below the CUDA scatter threshold` | another CUDA scatter with rows of 1, or of 2 to 7 with width x ids below 256 |
| `in-place scatter of a resident state` | a scatter into a resident `jit()` tensor that its program [updates in place](#in-place-scatters): on C and WebGPU, and on CUDA when asked |
| `scalar backend` | assembly |
| `vector matmul uses scalar promotion` | a rank-1 operand |
| `empty output or zero K` | nothing to tile |
| `matmul below measured tile threshold` | a CUDA matmul of fewer than 2^24 products and fewer than 24 tiles of 64x64 outputs, or of fewer than 16 output rows or columns |
| `strict 16x16x16 matmul` | tiled automatically: [`shared_tile(stage, 1)`](#blocks-and-shared-tiles) |
| `strict 64x64x16 register-tiled matmul` | tiled automatically, with at least 24 tiles of 64x64 outputs across all batches: `shared_tile(stage, 4)` |
| `strict 32x32x16 register-tiled matmul` | tiled automatically, with fewer, M and N of 32 or more, 17 or more tiles of 32x32 outputs and no right operand read in place through a view without the left one: `shared_tile(stage, 2)` |
| `matmul whose padded tiles exceed the int index range` | a matmul above its tile threshold whose output, padded to whole 16x16 tiles, has more than 2^31 - 1 positions; scalar |
| `strict 16x16x16 matmul reads a transposed operand in place` | ordinary 2D with M, N >= 32, tiled to read a transpose in place |
| `strict 64x64x16 register-tiled matmul reads a transposed operand in place` | the same, with at least 24 tiles of 64x64 outputs |
| `matmul too small for 4 CPU lanes` | a C or LLVM matmul whose N 8 does not divide, with fewer than 4 outputs |
| `CPU matmul output block` | a C or LLVM [output block](#cpu-matmul-selection) of 4 to 32 lanes, selected automatically: `unroll(0,N)`, on C also in two rows, `unroll(0,N)+split(0,M)+unroll(0,2)` |
| `split CPU sum` | a C or LLVM [split sum](#cpu-split-sums): `group(1,8)`, `group(1,16)` from 128 terms |
| `CPU output lanes` | a C or LLVM sum in [output lanes](#cpu-output-lanes): an `unroll` |
| `WGSL output block` | a WebGPU matmul or sum of a product in [output blocks](webgpu.md#output-blocks): one or two `unroll`s |
| `CUDA output block` | a CUDA sum of a product in an [output block](#cuda-output-blocks): one or two `unroll`s |
| `CUDA reduction tile` | a CUDA reduction in the [reduction tile](#explicit-cuda-reduction-schedules): `local`, `share` and, where 64 does not divide the outputs, `pad` |
| `reassociated tree sum`, `exact tree min/max` | a CUDA [tree reduction](#cuda-tree-reductions): one to three `group`s |
| `reduction below tree threshold` | a CUDA reduction of fewer than 32 terms, or with an empty output |
| `WGSL workgroup tree reduction` | a WebGPU reduction of 64 or more terms over trailing axes: one `group` of 64, 128 or 256 |
| `reduction below WGSL tree threshold` | a WebGPU reduction with an empty output or domain, or of fewer than 64 terms over trailing axes |
| `strided reduction keeps coalesced scalar loads` | a CUDA reduction over other than trailing axes with more than 1,024 outputs, or there an unfused sum or mean of fewer than 128 terms that takes 32-thread blocks; a WebGPU reduction over other than trailing axes that takes no output block |
| `..., in 32-thread blocks` | either of the two above as a sum or mean in [32-thread blocks](#cuda-reduction-launch-selection): `local(0,32)` |
| `scalar reduction of a fused producer` | a CUDA sum or mean that would take 32-thread blocks but evaluates a fused producer |
| `row group with tree sums` | a [CUDA row group](#cuda-row-groups) |
| `attention with an online softmax over N keys` | a WebGPU [fused attention](webgpu.md#attention), N the key count; `masked attention ...` when a mask adds to its scores |

A `; fused matmul epilogue`, `; fused reduction epilogue`, or `; fused reduction prologue`
suffix marks a fused stage.

Empty stages stay in the plan but emit no code or launch. CUDA launches match
the nonempty stages one to one, in order. Scalar launches have zero
`shared_bytes`. Tiled launches cover a T x T output tile, T = 16, 32 or 64, with a
physical block of `(256,1,1)` threads, `shared_bytes = 128 * T` and a grid of
`batches * ceil(M/T) * ceil(N/T)` blocks.

## Loop transformations

A stage runs a nest of loops: over the positions of its output and, inside
them, over the steps of its matmul (K) or reduction (the reduced elements in
row-major order), when it has one. `loop_nest(stage)` returns that nest as a
list of axes, outermost first. An axis runs one digit of the stage's flat
output index or of its step, the values `(index / stride) % extent`, and has a
kind. In a nest with [padded axes](#padded-axes) the output axes are the
digits of the padded index.

| Axis | Runs |
|---|---|
| `Loop` | output positions, one iteration each: CPU loops, or one CUDA thread or WebGPU invocation each |
| `Local` | output positions that are the threads of one CUDA block; see [blocks and shared tiles](#blocks-and-shared-tiles) |
| `Unroll` | output positions side by side in one iteration (lanes), each in its own accumulator, which adds its terms in the scalar order |
| `Reduce` | steps in order, each output in one accumulator |
| `Group` | steps dealt across partials, which fold after the loop; see [groups](#groups) |
| `Shared` | the steps of one chunk, whose operand tiles a block first copies to shared memory |

A stage starts with one `Loop` axis over its whole output and, with a matmul
or reduction, one `Reduce` axis over its steps. `StageSchedule::transforms`
lists the transformations applied to that nest, in order. Each names an axis
by its index in the nest it applies to, so a later transformation counts the
axes an earlier one added:

| Transformation | Effect |
|---|---|
| `{TransformKind::Split, axis, n}` | Cuts a `Loop` axis in two: an inner axis of `n` positions and an outer one of the rest. On its own it changes nothing the stage computes; it gives a later transformation its axis. `n` divides the axis and is less than it. |
| `{TransformKind::Unroll, axis, n}` | Turns the inner `n` positions of a `Loop` axis into an `Unroll` axis: `n` lanes. `n` is 2 or more and divides the axis; a stage has at most 64 lanes. Applied to the untransformed axis over the whole output, as in `{Unroll, 0, n}` alone, `n` need not divide: the stage then runs whole groups of `n` lanes and one last iteration, its tail, with a lane for each output left over. |
| `{TransformKind::Group, axis, n}` | Deals the steps of the `Reduce` axis across `n` partials, a power of two from 2 to 1024. The reduction has 2 or more steps. Applied again, it deals those groups in turn, up to three times; each [backend](#groups) takes its own sizes. |
| `{TransformKind::Local, axis, n}` | Turns the inner `n` positions of a `Loop` axis into a `Local` axis. `n` divides the axis; a nest's `Local` axes multiply to at most 1024 threads. |
| `{TransformKind::Share, axis, n}` | Cuts the `Reduce` axis into chunks of `n` steps, 2 to 1024, the last of them short when `n` does not divide the steps, and a `Shared` axis. |
| `{TransformKind::Pad, axis, n}` | Rounds the extent of a `Loop` axis up to a multiple of `n`, 2 or more, which does not divide it already. The positions past its end store nothing; see [padded axes](#padded-axes). A nest pads an axis once, takes no tail, and keeps its padded positions within 2^31 - 1. |

The linearizer lowers lanes, splits and a CPU's groups from the nest, so the
renderers need nothing new for them: a GPU renderer only maps the nest's loops
to the digits of its thread or invocation index, and deals a grouped
reduction's steps among the threads of a block. One schedule can hold several:
`{Split, 0, 64}, {Unroll, 0, 8}, {Unroll, 2, 4}` on a `[N, 8, 64]` output is 8
lanes along its second axis by 4 along its third. These helpers write the
common cases:

- `unroll_flat(lanes)` returns `{Unroll, 0, lanes}` alone: an
  [output block](#explicit-cpu-output-blocks) of neighbors of the flat output.
- `unroll_axis(stage, axis, lanes)` returns the stage's schedule plus the
  transformations for `lanes` neighbors along output axis `axis`.
- `group_sum(stage, partials = 8)` returns it plus one `Group` of its
  reduction, and `tree_reduction_schedule(threads, blocks)` the groups of a
  [CUDA tree](#cuda-tree-reductions).
- `shared_tile(stage, lanes, steps = 16)` returns a CUDA matmul's
  [tile](#blocks-and-shared-tiles), padded where it does not divide the
  output.
- `reduction_tile(stage, outputs = 64, steps = 32)` returns a CUDA
  reduction's [tile](#explicit-cuda-reduction-schedules), padded where its
  block does not divide the output count.

```cpp
auto generated = generate(sum(x * w, {2}), {Backend::C}); // [8, 64, 64] outputs
auto &stage = generated.plan.stages.at(0);
stage.schedule = {};
stage.schedule = unroll_axis(stage, 2, 8); // 8 lanes along the columns
auto code = generate_c(generated.plan, generated.kernel_name);
```

`validate_plan` rejects a transformation its nest does not allow, and:

- any transformation on assembly, or on a stage whose schedule is another
  kind than `Scalar`, a row group or a scatter; C, LLVM, CUDA and WebGPU
  lower them on `Scalar` stages;
- a padded axis off CUDA, or on a grouped reduction;
- lanes or partials on a stage without a matmul or reduction, or with an
  empty output or domain;
- partials on a matmul or together with lanes, and groups of other sizes than
  the [backend takes](#groups);
- `Local` axes or a shared chunk off CUDA; a shared chunk without `Local`
  axes, or on anything but a matmul or an unfused reduction over trailing
  axes that reads a stored operand; and on such a reduction more than one
  padded axis;
- a tail on CUDA or WebGPU, where every thread or invocation runs the same
  iteration.

Lanes never change a result: each output still adds its own terms in the scalar
order. A `Group` adds a sum's or mean's terms in another order, as CUDA row
groups do, and `reassociates(stage)` is true for exactly these schedules; a
grouped min or max keeps the scalar result. That is the one rule on sum order:
`validate_plan(plan, backend, SumOrder::Strict)` rejects a plan with such a
stage, and `plan_stages` validates its plan under `sum_order(mode, backend)`,
which is `Strict` under `Baseline`.
The default, `SumOrder::Reordered`, lets an explicit plan reorder any sum.

On CUDA these are transformations of a `Scalar` stage: output lanes
(`Unroll`), tree reductions (`Group`), the matmul tiles and the
[reduction tile](#explicit-cuda-reduction-schedules) (`Local`, `Share` and,
where the tile does not divide its axes, `Pad`), and the 32-thread blocks
of a sum or mean, which are `{Local, 0, 32}` on a reduction's nest: the scalar reduction with 32
neighboring outputs to a block instead of 256
([launch selection](#cuda-reduction-launch-selection)).

Four things are not transformations. Three are the other kinds of
`ScheduleKind`, none of which is a loop schedule; a stage of one takes no
transformation:

- `CudaTreeRow`, a [row group](#cuda-row-groups). It is a fusion of several
  reductions with their consumers in one stage, not a schedule of one
  operation's loops: the renderer writes the block for whatever the group
  holds, and its sums fold as a `Group` of the block's threads does. It
  stays a kind by decision.
- `CpuScatter`, `CudaWalk`, `CudaScatter` and `ScatterInPlace`, the
  [CPU](#cpu-scatters) scatter, the [CUDA walk](#cuda-walks), the
  [CUDA](#cuda-scatters) scatter and the [in-place](#in-place-scatters)
  scatter. A scatter iterates over id positions by parts of the table, not
  over a loop nest of its outputs, so the loop model is not extended to
  express it. They stay separate lowerings by decision. The CPU scatter,
  the CUDA walk and the in-place scatter are IR instructions. The CUDA
  scatter is a kernel the renderer writes, because the IR has no instruction
  for its [warp vote](#cuda-scatters).
- `WgslAttention`, a WebGPU [fused attention](webgpu.md#attention). Like a row
  group, it fuses two matmuls and two reductions with their consumers in one
  stage, and the renderer writes an online softmax for it. It stays a kind by
  decision.

The fourth is the fold of a tree reduction. Dealing a reduction's steps
across partials is the transformation `Group`, and the stage's IR names the
reduction a GPU deals among its threads (`StageDescriptor::reduction`). But
the code that combines those partials is not in the IR: the CUDA renderer
writes the warp shuffles, the fold of a block's warps through shared memory
and the split across blocks, and the WGSL renderer the fold through
workgroup memory. On C and LLVM, where the partials are accumulators of one
iteration, the fold is the stage's own instructions.

### Groups

A `Group` deals a reduction's steps across partials. With P the product of the
nest's `Group` extents, step `r` of a sum adds into partial `r % P`, each from
+0 in ascending `r`. The partials then fold along one `Group` axis after
another, the innermost first: along an axis of `n` partials, partial
`j + half` adds into partial `j` for `half` = `n / 2`, `n / 4`, ..., 1. One
group of 8 gives `((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7))`. So the
recipe fixes a sum's rounding, on every backend that takes it, and a min or
max folds to the result of the scalar loop.

Where the partials live is the backend's choice, and decides the groups it
takes:

| Backend | Partials | Groups it takes | Reductions |
|---|---|---|---|
| C, LLVM | accumulators of one iteration, each a copy of the stage's body | one of 2 to 64: a [split sum](#cpu-split-sums) | sum, mean |
| WebGPU | the invocations of one workgroup, folded through workgroup memory | one of 64, 128 or 256 | sum, mean, min, max |
| CUDA | threads: a [tree](#cuda-tree-reductions) | 32, the lanes of a warp, folded with shuffles; then 2 to 32 of those, a block's warps, folded through shared memory; then 2 to 32 of those, blocks, folded by the last to finish | sum, mean, min, max |

`group(1,32)+group(1,8)` is therefore a CUDA tree of 256 threads per output,
and `group(1,128)` a WebGPU workgroup of 128. Each GPU thread runs the scalar
reduction over its own steps: the linearizer emits that loop once and names it
in the stage's descriptor (`StageDescriptor::reduction`), and the renderer
starts each thread at its partial's first step and strides by P.

A reduction of one step takes no `Group` on any backend, and `validate_plan`
rejects one. A min or max over one term is that term and has no step loop
for the threads to share, so a CUDA tree or a WGSL workgroup would have
nothing to fold. More partials than steps are legal: a
partial that gets no step folds in its start value, +0 for a sum and the
first term for a min or max.

### Padded axes

A block, a number of lanes or a tile divides an axis only when the axis's
extent is a multiple of it. `{Pad, axis, n}` rounds a `Loop` axis up to the
next multiple of `n`: its first positions are the axis's own, and the rest
lie past its end. The output axes of the nest then run the digits of a padded
index, and `LoopNest::pads` lists each padded digit with the count of its
positions that are outputs. On a `[520, 517]` output,
`split(0,517)+pad(1,64)+pad(0,64)` is a nest of 576 rows by 576 columns, which
tiles of 64 by 64 divide.

A thread or lane at a position past the end of a padded axis computes as any
other and stores nothing. So that it reads no buffer out of bounds, it
computes at position 0 of that axis instead of its own. In the stage's IR
each padded digit goes through an `INDEX` instruction, which keeps the digit
where it is a position of the output and selects 0 elsewhere, and every index
of the lane, its operands' and its store's, is built from the selected
digits. The `STORE` names those `INDEX`es after its value and runs only where
none of them changed its digit; in CUDA source that is
`if (column < 517 && row < 520) output[...] = ...;`.

The IR verifier proves that the stores which run write each output element
exactly once. Each padded digit must be a mixed radix of loop indices and
lane offsets that no other digit and no other term of the index reads, so it
takes each value below its padded extent once; and the selected digits must
make, with the unpadded loops and lanes, the mixed radix of the output. A
mask does not excuse an index: a store or a load whose index can leave its
buffer is rejected whether or not a mask would skip it.

A padded axis is a CUDA transformation, of any stage but a grouped reduction;
C, LLVM, assembly and WebGPU reject it. Lanes divide a padded axis as blocks
do: `split(0,6)+pad(1,4)+unroll(1,4)` gives a sum 4 lanes along its 6
columns. A stage with a padded axis and no `Local` axis runs a thread per
iteration of the padded nest, in blocks of 256.

### Blocks and shared tiles

Without a `Local` axis a CUDA stage runs one thread per iteration, in blocks
of 256 in the order of its nest. `Local` axes say which iterations share a
block: together they count a block's threads, and the `Loop` axes count the
blocks. On a `[M, N]` output, `split(0,N)+local(0,16)+local(2,16)` makes each
block the 16 by 16 outputs of one tile. The linearizer then emits the program
of one thread (`StageDescriptor::local`), whose block index has the digits of
the `Loop` axes and whose index in the block those of the `Local` axes.

`Share` on such a stage's matmul runs K in chunks. For each operand, what a
block reads in one chunk is a tile: its coordinates are the block's `Local`
digits and lanes that the operand's index depends on, and the step in the
chunk, ordered as the operand orders them, so a tile's neighbors are the
operand's. Before a chunk, the block's threads deal the tile's elements among
themselves, each copying its share from the operand into the block's shared
memory, and after a barrier every thread reads its terms there. An element a
block needs many times is so loaded once. The copies, the barriers and the
shared arrays are instructions of the stage (`DEFINE_SHARED`, `BARRIER`, a
dealt loop), which the IR verifier checks and the renderer writes out as they
are. Every output still adds its products in ascending K, so a shared tile
matches `Baseline` bit for bit.

`Share` runs a reduction's terms in chunks the same way, where the stage
stores the reduction itself and the operand is stored and holds each output's
terms side by side: a reduction over trailing axes. The one operand's tile is
then the block's outputs by a chunk's terms, rows of the operand, so the
copies of a warp load neighbors that one thread per output would read a row
apart. `reduction_tile(stage)` writes it; see
[explicit CUDA reduction schedules](#explicit-cuda-reduction-schedules).

`shared_tile(stage, lanes, steps)` writes a matmul's tile: `Local` digits of
16 rows and 16 columns, `lanes` lanes 16 apart above each, and chunks of
`steps`. With 1 lane it is the [16x16x16 tile](#strict-tiled-matmul), with 4
the 64x64 register tile:

```cpp
auto generated = generate(matmul(a, b), {Backend::CUDA}); // [1024, 1024] outputs
auto &stage = generated.plan.stages.at(0);
stage.schedule = shared_tile(stage, 4);
// split(0,1024)+local(0,16)+unroll(0,4)+local(3,16)+unroll(3,4)+share(6,16)
auto code = generate_cuda(generated.plan, generated.kernel_name);
```

Where 16 times the lanes does not divide M or N, `shared_tile`
[pads](#padded-axes) the columns, then the rows, up to a multiple of it, and
the stage launches a block per tile of the padded output:

```cpp
auto generated = generate(matmul(a, b), {Backend::CUDA}); // [520, 517] outputs
auto &stage = generated.plan.stages.at(0);
stage.schedule = shared_tile(stage, 4);
// split(0,517)+pad(1,64)+pad(0,64)+local(0,16)+unroll(0,4)+local(3,16)+unroll(3,4)+share(6,16)
```

A tile's coordinates are digits of the padded rows and columns, so a block
at the edge of the output copies whole tiles too: a copy of an element past
the operand's rows or columns loads row or column 0 through an `INDEX`, and
only lanes that store nothing read it.

Lanes may lie along any loop axis of a tile, such as `unroll(0,2)` on the
batch of `split(0,289)+split(1,17)+pad(2,16)+pad(1,16)+local(1,16)+local(3,16)+share(5,16)`,
the 16x16 tile of a `[4,17,17]` matmul: each lane's operand tiles are then
another matrix's. The lanes of one tile must read each operand evenly spaced,
and those of a padded operand must step either its padded rows or columns or
the rest of its index, not both. The renderer rejects a plan that breaks
either rule, such as `unroll(0,2)` on the batch of the 2-lane tile of a
`[4,32,2]` by `[4,2,16]` matmul, whose lanes along the batch fall between its
lanes along the padded columns of the right operand. The lanes of a padded
reduction tile may likewise lie outside its padded axis.

The stage needs 1 to 8 lanes, a nonempty output of at least 2 rows and 2
columns, and K of at least 1, and each block's tiles must fit 48 KiB of shared
memory. A block need not be a tile: any run of the output that its operands'
axes divide will do, such as two whole rows. `Default` writes every matmul
tile with `shared_tile`.

Where a thread's share of a tile is a whole number of elements, the copy is
that thread's own few instructions; otherwise the block's threads deal the
elements in a loop. The renderer unrolls that loop and a chunk's steps. Both
choices are measured on the 64x64 register tile of a 1024x1024x1024 matmul,
where a handwritten kernel of the tile took 0.273 ms (`ablation.sh` in
[benchmarks/2026-11-12-cuda-shared-tiles](https://github.com/KrispWaffle/intellect/tree/bench-archive-2026-11/benchmarks/2026-11-12-cuda-shared-tiles);
ms):

| Copies | Steps as a loop | Steps unrolled |
|---|---:|---:|
| dealt in a plain loop | 0.313 | |
| dealt in an unrolled loop | 0.288 | 0.252 |
| the thread's own instructions | 0.267 | 0.228 |

A last chunk of fewer steps, where `steps` does not divide K, keeps the whole
tile's deal wherever the threads split a whole tile evenly: a copy past the
chunk's steps loads its first step through an `INDEX`, into an element
nothing reads, and every thread loads next to its neighbors as in a whole
chunk. Cut to its steps, a last chunk of one step fell to the block's first
16 threads, one warp loading a column of the left operand: a 64x65x80
matmul's 16x16 tile took 0.00197 ms so and 0.00136 ms with the whole deal
(`short-chunks-before.csv` and `ragged-pass1.csv` in
[benchmarks/studies/2026-11-13-cuda-ragged-tiles.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-13-cuda-ragged-tiles.md)).

A transposed right operand's columns lie K floats apart. Stored in the
operand's order, the threads of a warp, which differ in their column, would
read the same banks of shared memory: at 1024x1024x1024 the 64x64 tile then
took 0.358 ms on an RTX 5070. So the shared array keeps that coordinate
innermost and turns it by the step, which puts the copies, neighbors along
the step, on different banks too: 0.235 ms (`ablation-transposed.csv` in
the same shared-tiles directory).

The tiles of transformations replaced handwritten kernels of the same tiles,
which the CUDA renderer wrote as text. On an RTX 5070, over the shapes the
tiles divide and those they pad, the 64x64 tile took a median 0.83 of the
handwritten 64x64 tile's time, and the 16x16 tile 1.00 and 0.99 of the
handwritten 16x16 tile's. The programs and all passes are in
[benchmarks/2026-11-12-cuda-shared-tiles](https://github.com/KrispWaffle/intellect/tree/bench-archive-2026-11/benchmarks/2026-11-12-cuda-shared-tiles)
and [benchmarks/studies/2026-11-13-cuda-ragged-tiles.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-13-cuda-ragged-tiles.md).

## The default recipe

`ScheduleMode::Default` gives every stage its schedule through one function,
`default_recipe(stage, backend, stored, reason)` in
[src/compiler/recipe.cpp](https://github.com/KrispWaffle/intellect/blob/main/src/compiler/recipe.cpp).
It reads the stage, its stored `value` and its `compute`, and `stored`, the
values the plan's stages store, which is where the stage's own expression
ends. It returns the [transformations](#loop-transformations) of the stage's
nest, or one of the two schedules that are no transformation: a row group's
block and a scatter's lowering. The planner gives a WebGPU
[fused attention](webgpu.md#attention) its kind when it forms the stage.

The function tries the rules below in order, and the first that applies
decides. A stage no rule applies to keeps its untransformed nest, which a
plan prints as `scalar`. `Baseline` applies no transformation:
`baseline_recipe` keeps only the scatter lowerings of rule 2 in the first
table, whose results match the scalar stage bit for bit.

Each threshold is a named constant in `recipe.cpp`. The section linked
beside a rule names the measurement that set it, the one or two machines it
ran on, and the benchmark directory that holds its data.

The CUDA reduction rules also have a map that reruns as one command:
[benchmarks/studies/2026-11-24-recipe-shape-map.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-24-recipe-shape-map.md)
times, for each of 498 shapes of a sum over the trailing or the leading
axis, `Default`'s plan against the fastest plan that the
[schedule search](#schedule-search) reaches from it or from a neighbouring
shape. After changing `cuda_reduction`, build the Release tree with CUDA
on and, in that directory, run
`python3 run_map.py recipe1 recipe2 search map --out runs/DATE`, then
`python3 analyze.py runs/DATE > runs/DATE/map.md`; a new directory per run,
since the runner skips every cell its output directory holds. On an RTX 3060
Ti the cells take about 20 minutes of the machine; `--gap 0` leaves out the
pauses kept for other timers. Its README lists the cut-offs the map can judge and
its verdict on each.

The recipe needs only a stage and the stored values, so the planner asks it
about stages before a plan exists, and repeats no rule's condition:
[reduction prologues](#reduction-prologues) ask whether a CUDA reduction is a
tree, and view selection asks whether a matmul that read a transposed operand
in place would be [tiled](#strict-tiled-matmul), with its other operands
stored unless they are leaves or views too.

On every backend, before the rules of the stage's operation:

| # | Stage | Schedule | Measured in |
|---|---|---|---|
| 1 | CUDA: a stage without a compute whose expression is a row group | `CudaTreeRow`: one block per row, of the smallest power of two of threads from 32 to 256 that covers the row's columns | [CUDA row groups](#cuda-row-groups) |
| 2 | An unfused `scatter` or `scatter_add` with a nonempty result, off WebGPU | C, LLVM and assembly: `CpuScatter`. CUDA: `CudaWalk` where the [walk's rule](#cuda-walks) takes it, else `CudaScatter` for rows of 8 or more elements, or of 2 to 7 with width x ids of 256 or more, else scalar | [CPU scatters](#cpu-scatters), [CUDA scatters](#cuda-scatters) |
| 3 | A gather, or any other scatter | scalar | |

A C or LLVM reduction takes a rule only as a sum or mean with a nonempty
output; min and max stay scalar:

| # | Condition | Transformations | Measured in |
|---|---|---|---|
| 1 | 16 or more terms over trailing axes | `{Group, 1, P}`, P 8, or 16 from 128 terms; 8 when its terms call a math function | [CPU split sums](#cpu-split-sums) |
| 2 | 4 or more terms over other axes, and an output axis that 8 or 4 divides along which part of the operand is broadcast | an `Unroll` of 8 lanes, else 4, along the innermost such axis, preferring one whose lanes call no math function | [CPU output lanes](#cpu-output-lanes) |

"Over trailing axes" means adjacent reduction axes followed only by
dimensions of 1, so that an output's terms are neighbors in memory.

A matmul takes a rule, on any backend, only with operands of rank 2 or more,
a nonempty output and K of at least 1. On C and LLVM:

| # | Condition | Transformations | Measured in |
|---|---|---|---|
| 1 | 8 divides N | `{Unroll, 0, L}`, L the widest of 32, 16 and 8 that divides N; on C, where L is below N, 2 divides M and the host is not x86-64 without AVX-512, those lanes in two rows: `unroll_axis` of 2 along M after them | [CPU matmul selection](#cpu-matmul-selection) |
| 2 | 4 or more outputs | `{Unroll, 0, 4}` | [CPU matmul selection](#cpu-matmul-selection) |

A CUDA reduction:

| # | Condition | Transformations | Measured in |
|---|---|---|---|
| 1 | Over trailing axes, without a fused producer or epilogue: 32 to 256 terms that 32 divides, or a sum or mean of 16 terms over 8,192 or more outputs; an output count that 64 divides, and at least 128 outputs per term | the [reduction tile](#explicit-cuda-reduction-schedules), `reduction_tile(stage)`; for 16 terms, `reduction_tile(stage, 64, 16)` | [The tile against the tree](#the-tile-against-the-tree) |
| 2 | A nonempty output and 32 or more terms, over trailing axes or with at most 1,024 outputs, except a sum or mean over other axes of fewer than 128 terms that rule 3 takes | a tree: `Group`s of 32 lanes, then of warps, then of blocks, sized as [launch selection](#cuda-reduction-launch-selection) describes | [CUDA reduction launch selection](#cuda-reduction-launch-selection) |
| 3 | A sum or mean with a nonempty output and domain, at most 4,096 outputs and an output count that 32 divides | `{Local, 0, 32}`; scalar when the stage evaluates a fused producer | [CUDA reduction launch selection](#cuda-reduction-launch-selection) |
| 4 | A sum or mean of a product over other than trailing axes | an [output block](#cuda-output-blocks) of `Unroll`s, if it has 4 or more lanes | [CUDA output blocks](#cuda-output-blocks) |

A CUDA matmul:

| # | Condition | Transformations | Measured in |
|---|---|---|---|
| 1 | Both operands 2D, only the left read in place through a transposed view, rule 3's size threshold met or 16 dividing M, N and K with M of 32 or more and K of 1,024 or more, and either M of 64 or less with M x K of 2^21 or less, or M above 64 with K of 1,024 or more and N of M or more | scalar, so view selection copies the operand; the copy takes a tile | [Strict tiled matmul](#strict-tiled-matmul) |
| 2 | One operand read in place through a view, M and N of 32 or more, and either both operands 2D or the right operand among the views | a tile | [Strict tiled matmul](#strict-tiled-matmul) |
| 3 | M and N of 16 or more, and batches x M x N x K of 2^24 or more or 24 or more blocks of the 64x64 tile; or, below that, both operands 2D and none read in place through a view, 16 dividing M, N and K, K of 128 or more and M x N of 16,384 or more | a tile | [Strict tiled matmul](#strict-tiled-matmul) |

A tile is `shared_tile(stage, 4)`, the 64x64 register tile, where the output
has 24 or more of its blocks, `batches * ceil(M / 64) * ceil(N / 64)`, and its
padding to whole 64x64 tiles has at most 2^31 - 1 positions; it is
`shared_tile(stage, 2)`, the 32x32 tile, elsewhere where M and N are 32 or
more, the output has 17 or more of its blocks, `batches * ceil(M / 32) *
ceil(N / 32)`, and no right operand is read in place through a view without
the left one, and
`shared_tile(stage, 1)`, the 16x16 tile, otherwise. A matmul whose padding to
whole 16x16 tiles would have more positions than that stays scalar.

A WebGPU reduction:

| # | Condition | Transformations | Measured in |
|---|---|---|---|
| 1 | A sum or mean of a product with a nonempty domain, over other than trailing axes | an [output block](webgpu.md#output-blocks) of `Unroll`s | [Output blocks](webgpu.md#output-blocks) |
| 2 | A nonempty output and 64 or more terms over trailing axes | `{Group, 1, n}`: n is 64, doubled up to 256 while each invocation keeps 16 or more terms | [Generate WGSL](webgpu.md#generate-wgsl) |

A WebGPU matmul takes an [output block](webgpu.md#output-blocks) of its rows
by its columns where one has 2 or more lanes. A GPU output block is 8 lanes
along the outer axis by 4 along the inner, each halved until it divides its
axis, then the larger halved while the stage would run fewer than 2^14
threads or invocations.

Assembly lowers no transformation, so every assembly stage but a scatter is
scalar, and so is an elementwise stage on every backend.

## Matmul epilogues

`Default` evaluates the elementwise operations after a matmul in the
matmul's stage, so `relu(matmul(x, w) + b)`, GELU, a leaky relu, a backward
relu mask such as `matmul(dy, transpose(w)) * less(0, h)` and attention's
`matmul(q, transpose(k)) / s + mask` each take one stage. The stage ends at the
latest node where all of the following hold:

- every node from the matmul to the endpoint is elementwise (unary math,
  arithmetic, minimum/maximum, comparisons, `pow` or `where`, but not random
  numbers) and has the matmul's exact output shape;
- nothing outside the stage reads the matmul or any of those nodes but the
  endpoint, and a returned program output counts as such a reader;
- every other operand is a leaf, a value the `Baseline` plan already stores, or
  an expression built from those that no other stage reads, which the stage
  evaluates per output. Attention's mask `where(less(reshape(r, {n, 1}), c), -1e9, 0)`
  over two index vectors is such an expression.

A `Baseline` boundary inside the chain can only end it. Anything that broadcasts
the result to a larger shape, a reduction, a movement, a gather or a scatter also
ends it. When a reduction epilogue would evaluate a node of a matmul epilogue,
the matmul epilogue keeps it. Explicit plans may end the stage at any earlier
node where the same conditions hold, and may fuse `m1 + m2` into either
matmul's stage while storing the other matmul.

The fused stage computes the complete matmul (seeded with +0, ascending K) and
then evaluates each output's epilogue with the same scalar instructions as
`Baseline`'s separate stage: the same operations, operand order, separate
rounding, and minimum/maximum NaN and tie rules. So every fused epilogue
matches `Baseline` bit for bit. The CUDA tile and the C and LLVM output blocks
apply it to each finished accumulator. Non-leaf matmul operands remain
materialized. A fused stage removes one launch and one scratch buffer.

Against a separate epilogue stage, fusing ran `relu(m + b)` and `gelu(m + b)`
1.01 to 1.46 times as fast on C and LLVM, with the block kernels that
[lanes](#cpu-matmul-selection) have since replaced, on a Ryzen 7 7800X3D, and
`relu(m + b)` 1.05 to 1.09 times as fast on CUDA, on an RTX 5070. The program
and each run's results are in
[benchmarks/2026-11-09-matmul-epilogues](https://github.com/KrispWaffle/intellect/tree/bench-archive-2026-11/benchmarks/2026-11-09-matmul-epilogues).

## Stored and recomputed values

A stage evaluates every value it reads that no stage stores, in its own loop
and at its own indices. So a plan that does not store a value two stages read
evaluates it in both, and a reduction that reads a value through a broadcast
evaluates it once for every output that reads it, as `sum(W * m, {1})` with
`W` [N,K] and `m` [1,K] does for each of its N rows. Storing the value instead
costs a stage, a write and one load per read. Every plan, in both modes,
makes that choice by one rule, from the graph:

- `r` is how many times the loops would evaluate each element of the value
  if the plan does not store it: across its readers, each reader's element
  count over the value's, and 1 for a reduction that reads it as its operand.
  Two stages that each read it once make 2; the sum above makes N. A
  reduction's reads are counted through the views between it and the value,
  so a few outputs reading a slice of a longer value read the slice, not the
  value, more than once per element, and the plan stores the slice.
- `c` is what evaluating the value costs beyond the one load a stored copy
  costs its reader, summed over its operations down to inputs and stored
  values with the backend's costs below. Reshapes, permutes, slices and
  broadcasts cost nothing, so a view of an input or a stored value is never
  stored for being read. A `pad`'s bounds test and a random draw cost more
  than any store on every backend.
- The plan stores the value when `(r - 1) * c` is at least 4, and evaluates it
  in every reader otherwise. A value of more than `INT_MAX` elements, which no
  buffer holds, is always evaluated.

| Operation | Cost | CUDA reduction reading the value through a broadcast |
| --- | ---: | ---: |
| each input or stored value it loads after the first | 1 | 0 |
| add, subtract, multiply, absolute value | 1 | 0 |
| comparison, select | 2 | 0 |
| minimum, maximum: a comparison, a NaN test and a select | 4 | 0 |
| division, square root | 2 | more than any store |
| `exp`, `log`, `tanh`, `erf`, `pow`, `sin`, `cos` | more than any store | 0 |

So the pool backward's mask `equal(chosen, k)`, which both the upstream
gradient and the input gradient read, costs 2 and is read twice: each of the
two stages evaluates it from the stored kept position, and `max_pool2d`'s
backward takes 4 stages at every kernel size instead of `k * k + 4`.
`x - max` in `log_softmax` is evaluated in the sum and again in the output. A
sum on the CPU or WebGPU stores `silu(g) * u` as soon as two outputs read
it, and `g * u` once three do. A CUDA reduction that reads a value through a
broadcast evaluates its loads, arithmetic and math functions in time it
otherwise spends waiting on memory, while CUDA's correctly rounded division
and square root are long instruction sequences: it stores `silu(g) * u`,
which divides, and evaluates `exp(g) * u`.
WebGPU also stores a permute that a reduction reads more
than once per element, whose loads lie a stride apart
([output blocks](webgpu.md#output-blocks)).

The costs come from the sweeps in
[benchmarks/studies/2026-11-19-store-or-recompute.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-19-store-or-recompute.md),
which time a value read 2 to 2048 times per element, stored against
evaluated, in a sum that streams a large operand and in a 1x1 convolution
whose weights stay in cache, on every backend under both schedules. Against
the faster of the two plans, the rule's choice took 1.00 to 1.16 times as
long on average over each backend, schedule and layout. The rules before it,
which stored such a value only when it called a math function on the CPU,
always on WebGPU and never on CUDA, took 1.02 to 1.61 times as long, and
were faster than the rule only for `Baseline` C sums and `Default` CUDA
sums that stream a large operand, by at most 0.5%. Whether a store pays depends on more than these costs: on C a
minimum or maximum in a sum's loop stops the sum from vectorizing, LLVM
vectorizes it, and a sum that streams a large operand hides most of what
evaluating the value costs on every backend. So the rule takes the large
wins, up to 15 times on C and 5.5 on CUDA, and where it picks the slower
plan that plan takes at most 2.2 times as long. C kernels compute
intellect's own math functions inline, and a math call still counts as more
than any store there: rerun with `exp`, `exp(g) * u`, `tanh(g) * u`, `gelu`
and `silu` values on C `Default` and `Baseline`, and on LLVM `Default`
computing the same functions, at the baseline x86-64 target and with
`-march=native`, the stored plan ran 1.85 to 187 times as fast as evaluating
the value in the sum in all 360 rows, with geometric means of 7.5 to 20
([benchmarks/studies/2026-11-22-own-math.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-own-math.md)).

## Reduction prologues
## Reduction prologues

Every schedule can evaluate a single-consumer elementwise reduction input
inside the reduction loop, using the input's shape and ordinary broadcast
indexing. For example, eligible `mean(centered * centered, {-1}, true)` and
`sum(exp(shifted), {-1}, true)` no longer materialize the multiply or exponential.
Each removes one launch and one full-size scratch buffer. Shared producers and
returned program outputs stay materialized.

On CUDA, `Default` fuses every eligible producer of a sum or mean, apart from
the permute and random-draw rules below. A long sum over trailing axes is a
[tree](#cuda-tree-reductions), whose lanes evaluate the producer in parallel.
A sum or mean that [launch selection](#cuda-reduction-launch-selection) would
run in 32-thread blocks keeps 256-thread blocks when it evaluates a fused
producer, because the 32-thread blocks were measured on stored operands only;
its reason is `scalar reduction of a fused producer`. A min or max fuses its
producer when it is a tree, and on the scalar path above 1,024 outputs
(`cuda_minmax_scalar_prologue_output_cutoff`).

CPU backends fuse every eligible producer except a value the reduction reads
more than once per element that the
[store rule](#stored-and-recomputed-values) stores, such as one whose
evaluation calls `exp`, `log`, `tanh`, `erf`, `pow`, `sin` or `cos`. Fused,
the reduction would call those functions once for each output that reads the
value, so every mode stores it in a stage of its own first. SmolLM2's MLP
down projection in cached decode, `sum(W * m, {1})` with
`W` [2048,8192] and `m = silu(gate) * up` [1,8192], called `expf` 2048 times per
element of `m`. Its terms then call no math function, so under `Default` the
sum [splits](#cpu-split-sums) instead of staying sequential, which reorders its
additions as any split sum does; under `Baseline` the stored plan gives the
fused plan's bits. On a Ryzen 7 7800X3D with 16 threads, GCC 15.2 for C and
clang 21 for LLVM, release builds, median of 5 or 7 interleaved rounds:

| Sum | Fused | Stored |
|---|---|---|
| C `Default`, `W` [2048,8192] bf16 | 6.32 ms | 0.80 ms |
| C `Baseline`, `W` [2048,8192] | 6.15 ms | 0.72 ms |
| LLVM `Default`, `W` [2048,8192] | 71.0 ms | 2.3 ms |
| C `Default`, `W` [2,1024] | 0.0040 ms | 0.0029 ms |

Storing was faster at every shape timed, from 2 to 2048 outputs and 64 to 8192
terms, with `m` built from `silu`, `gelu`, `exp` or `tanh`: 1.3 to 34 times on
C, 2.0 to 34 times on LLVM. `intellect profile` of SmolLM2-1.7B's decode with
bf16 weights put its kernels at 226 ms per token before and 103 ms after. A
re-read value without such a call is stored when the rule's costs say so:
`g * u` once three outputs read it. CUDA stores one that divides or takes a
square root, as `silu(g) * u` does, and fuses the rest
([stored and recomputed values](#stored-and-recomputed-values)).

Every backend stores a `pad` that a reduction reads more than once per
element, because the reduction's operand has more elements than the pad, in a
stage of its own before the reduction. The plan finds such pads from the graph
before it chooses prologues, so a pad under a value it stores for other reasons
is stored too, and views of a stored pad count as views of stored data: a
window view two sums share is read in place by each, and the CUDA rules below
that keep a prologue's permute or random draw out of a sum's loop look only
above the stored pad. The sum's terms then read the padded values in place
instead of testing each padded coordinate, and on C and LLVM
[output lanes](#cpu-output-lanes) can go along its columns. A window-sum
convolution, as `nn::conv2d` is, reads each padded element once per kernel tap
and output channel. With C on 16 threads of the machine
[below](#output-lane-measurements), at `x` [8,32,32,32] and 3x3, the sum ran
1.93 ms over a stored padded input against 3.85 ms over the pad read in place,
where lanes could go only along the output channels, whose weights lie
`C * kH * kW` floats apart. Under `Baseline`, which has no lanes, storing the
pad ran `nn::conv2d` at that shape in 7.2 ms against 8.2 ms; at `x`
[1,64,56,56] and [1,3,32,32] it ran 8% slower in the median, within the
round-to-round range. On an RTX 5070 it ran `nn::conv2d` of `x` [1,64,56,56]
and `w` [64,64,3,3] in 0.140 ms against 0.357 ms, but of `x` [1,3,32,32] and
`w` [16,3,3,3] in 0.034 ms against 0.028 ms, under `Default` and `Baseline`
alike. On x86 assembly and WebGPU it is unmeasured. A pad read once per element
stays fused: storing the two pads of `sum(concat({a * b, a - b}, 1), {1})`, `a`
and `b` [4096,1024], made it 7.5 to 10.7 times slower with C and 1.5 to 2.8
times slower with LLVM.

The value a reduction reads more than once per element is the first
elementwise value, permute or slice under a factor that is broadcast over the
outputs, as a convolution without padding reads its input. The
[store rule](#stored-and-recomputed-values) decides whether a plan stores
it; WebGPU also stores such a permute (see
[output blocks](webgpu.md#output-blocks)), and an explicit plan on any
backend may store such a value. A
plan that stores such a value or a pad for another reason, such as two stages
reading it, still counts views of it as views of stored data: two
stages that read `expand(v)` each read it in place, and the plan does not store
the expand.

Every CUDA mode keeps a producer that draws random numbers, such as
`stateless_uniform` or `nn::dropout`, materialized: NVRTC 13.3 for compute_100
and compute_120 compiles a scalar loop over such a draw, at trip counts such as
23, 39 and 41, into an infinite loop.

`Baseline` gives every CUDA reduction one thread per output, fused or not, so
fusion moves the producer's work from a parallel stage into those threads'
loops. It keeps a producer of 256 or more terms per
output materialized when the reduction is a contiguous suffix with at most
4,096 outputs (`cuda_scalar_prologue_min_terms`,
`cuda_scalar_prologue_output_cutoff`); a reduction over other axes fuses at
any output count, so no schedule stores a convolution's products. The rule
adopts the broad regions of a sweep; the unmeasured lengths between sampled
shapes do not establish exact crossovers for arbitrary producer expressions.
Each sample below compares the Baseline plan with and without the
stored producer on an RTX 5070 (driver 610.88, CUDA 13.3, MSVC 19.44 Release):

| Reduction | Fused ms | Stored ms |
|---|---:|---:|
| `sum(a * b, {1})`, `[16384,256]` | 0.100 | 0.082 |
| `mean((p - t) * (p - t))`, 4M elements | 57.0 | 28.6 |
| `sum(a * b, {0})`, `[4096,64]` | 0.094 | 0.060 |
| `sum(a * b, {0})`, `[256,16384]` | 0.016 | 0.033 |
| `sum(exp(x), {1})`, `[65536,256]` | 0.289 | 0.551 |

Outside those regions fusion ran up to 2.7 times as fast. Within them,
single-input producers such as `exp` sometimes broke even or won. The third
row's region, 4,096 or fewer outputs of a sum over other axes, fuses anyway:
in the sweep, such sums of 4,096 or more products ran up to 1.8 times slower
fused, and most sums of 256 products ran 1.5 to 2.1 times faster.

On CUDA, a prologue whose input would be a [row group](#cuda-row-groups) of two
or more reductions stores that input as a row stage instead, as for the
all-element sum of a cross-entropy loss: the group takes one launch, where its
reductions stored separately would take at least three with the prologue. With
one reduction both take two launches and the prologue stores only per-row
values, so it keeps priority.

Reduction and matmul boundaries remain separate. A `reshape` or `permute` of the
producer joins the prologue as an index remap. On CUDA, a reduction without a
tree schedule gives neighboring outputs to neighboring threads, so it copies a
`permute` that would spread their loads further apart than reading the
reduction's input directly. For example, `Baseline` copies the
transpose in `sum(transpose(d * d), {0})` with `d` of shape `[256,16384]`,
which `Default` fuses into a tree of 256 outputs, and `Default` copies it with
`d` of shape `[16384,256]`, whose 16,384 outputs keep the scalar path. If
the input is a reduction epilogue, only its elementwise suffix moves into the
consuming loop; the earlier reduction stays materialized. A matmul epilogue that
ends at the reduction's input keeps priority over the prologue. Prologues
compose with reduction epilogues, CPU output lanes and CUDA tree/split
schedules; the [CUDA reduction tile](#explicit-cuda-reduction-schedules)
requires a materialized input.
Every schedule preserves the rounded operations, and min/max retain their NaN
and tie selection. `Baseline` also keeps the strict sum order, and `Default`
reorders sums and means as its
[contract](#graph-optimization-versus-schedules) says. Arithmetic NaNs follow the
existing [floating-point contract](operations.md#floating-point-behavior), which
does not specify their payload bits.

When the CUDA rules for random draws and spreading permutes would store a
reduction's whole operand, the plan stores instead the values nearest the
operand, through its views, that have fewer elements than the operand, and the
reduction fuses over them if the rules then pass. A convolution without padding
of `nn::dropout(x)` stores the dropout's output, and one of a permuted input
stores the permute: at `x` [1,64,8,8] and `w` [64,64,3,3] that is 4,096 floats
instead of 2,359,296 products, and at `x` [8,256,64,64] and `w` [256,256,3,3],
whose 18,138,267,648 products no buffer holds, planning no longer throws. A
reduction these rules accept keeps its plan.

### Gathered rows

A gather that a fused producer reads once is not stored either. The
reduction's loop reads the id, checks it as the gather does and loads the
table element, so `sum(gather(table, ids) * x, {2})` is one stage that reads
`table`, `ids` and `x`, and a table of narrow codes is decoded where it is
read. The rule, in every mode and on every backend:

- the gather has one reader, and every value between it and the reduction has
  one reader too, so the rows are read by this loop alone. `reshape`, `expand`
  and the other movements may sit in between, as in
  [`dequantize`](operations.md#quantized-weights) of gathered codes and
  scales, which is two such gathers;
- the gather may also be the reduction's operand itself, as in
  `sum(gather(table, ids), {1})`;
- its table and ids stay what a stored gather reads: inputs, or values with
  stages of their own;
- a stage that evaluates a [CUDA row group](#cuda-row-groups) reads stored
  gathers only, so cross entropy's label check keeps its stage there;
- a value the operand reads that is another stage's, such as a matmul's
  epilogue, reads stored gathers too.

A gather with two readers, one read by an elementwise stage, a matmul, another
gather or a scatter, and a returned one are stored as before. Fusing by itself
changes no sum's order: under one schedule the stage gives the stored plan's
bits. The schedule can differ on CUDA under `Default`, as for any fused
producer. A sum over stored rows may take a
[reduction tile](#the-tile-against-the-tree), which adds in the sequential
order. A sum that reads its gather takes a [tree](#cuda-tree-reductions) from
32 terms and the scalar loop below that, so `sum(gather(table, ids), {1})` of
4,096 rows of 32 may round differently than it did as two stages. It ran in
0.80 to 0.96 of their time at five shapes on an RTX 5070
([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-25-gather-load.md)).

A mixture of experts' mat-vec,
`sum(dequantize(gather(q, ids), gather(scales, ids), nullptr, 16) * x, {2})`
for 8 of 128 experts of `[2304, 2304]`, wrote the picked rows as 170 MB of
float32 and read them back; fused, it reads 21 MB of NVFP4 codes. On a Ryzen 7
7800X3D with 16 threads and an RTX 5070, release builds, three processes a
side taking turns, a call took:

| Table | CPU, stored | CPU, fused | CUDA, stored | CUDA, fused |
|---|---|---|---|---|
| NVFP4 (e2m1 codes, e4m3 scales) | 5.71 ms | 0.91 ms | 0.733 ms | 0.159 ms |
| MXFP8 (e4m3 values, e8m0 scales) | 5.77 ms | 0.77 ms | 0.725 ms | 0.115 ms |
| bf16 | 6.30 ms | 1.38 ms | 0.735 ms | 0.162 ms |
| float32 | 8.00 ms | 2.74 ms | 0.836 ms | 0.294 ms |

The CPU's gain depends on the split sum taking
[a whole register](#the-vectorizer-and-the-partial-sums): before that, the
fused NVFP4 loop decoded one code at a time and ran no faster than the copy
it replaced
([benchmark](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-25-gather-load.md)).

## Reduction epilogues

`Default` fuses a single-consumer chain of elementwise operations
above a reduction while each operation retains the reduction's exact shape.
Unary math and binary arithmetic/comparisons are supported; a binary side
input must be a leaf or an existing materialized boundary. That boundary stays
stored when the fused stage also holds its other readers, such as `t` in
`(sum(t - x, {0}, true) + t) - y`, whose reduction terms read `t` too.
Fusion stops before broadcast expansion, another reduction/movement, or a
shared intermediate. An operation that reads a value twice is one consumer of
it, so `s * s` ends the stage of its reduction `s`.
Returned program outputs remain materialized even when another output uses them.

For example, `sqrt(mean(x, {-1}, true) + eps)` computes the mean, adds epsilon
and takes the square root once per row. A later row broadcast reads that result.
Similarly, `log(sum(exp(x), {-1}, true))` takes one log per row. The original
operand order and rounded operations are preserved; division by a row value
is still division, not multiplication by a reciprocal. Baseline remains unchanged.

The fused result replaces the reduction's scratch buffer. This removes a launch
when the epilogue previously had its own stage; when it previously ran inside a
broadcast consumer, launch count stays the same and repeated row work is removed.
On CUDA a broadcast consumer such as `x / sqrt(mean(x, {-1}, true) + eps)` joins
the reduction in a [row group](#cuda-row-groups) instead, when the row is 32 to
4096 elements long.
Scalar reductions, including CUDA's 32-thread blocks, and CUDA
tree reductions support these epilogues. In a tree, only the final result lane
evaluates the epilogue after all partials are combined. CPU output lanes
evaluate it for each lane.
The CUDA [reduction tile](#explicit-cuda-reduction-schedules) runs no
epilogue.

Training selects a schedule through `CompileOptions::graph->schedule`
for both `Optimizer::compile()` and `nn::compile_resident()`. Both default to
`Default`, whose reordered sums and means reach the loss, gradients and
updates; `Baseline` keeps the scalar order. See
[resident training](resident-training.md) for an example.

## CUDA row groups

On CUDA, `Default` runs a row computation such as layer
normalization, softmax, log-softmax, `logsumexp` or the row part of a
cross-entropy loss in one launch. A row group is a stage that evaluates its
per-row reductions itself instead of reading them from buffers. Its schedule
kind is `ScheduleKind::CudaTreeRow`, whose sums and means fold across the
row's block. The planner gives a group this schedule when it forms it, and
`row_groups(plan)` in `compiler/schedule.hpp` returns the group of each such
stage. Selection, validation and rendering apply one legality rule:

- Every reduction in the group reduces the last axis of one operand shape
  `[lead..., C]` with `keepdims`, at rank 2 or more, with at least one row and
  32 <= C <= 4096. Only C = 256 and 512 were measured, in a prototype of this
  kernel; the named constants `cuda_row_min_columns` and
  `cuda_row_max_columns` bound an unmeasured envelope around them.
- Every other value the stage computes is unary, binary, a comparison,
  `where` or a random draw, at any shape that broadcasts into `[lead..., C]`,
  such as causal attention's `[L,S]` mask inside its `[H,L,S]` scores. A value
  whose last extent is C is computed at each column, and any other value once
  per row; a random draw is indexed in its own shape. An `expand`, identity
  reduction, `slice`, `pad`, matmul, gather or scatter inside the stage ends
  the group.
- The group reads inputs, constants, stored values, and `reshape` or `permute`
  views of inputs or stored values, at any broadcast shape. A row group
  therefore reads only its own row of anything it computes.
- A group writes `[lead..., C]`, or `[lead..., 1]` from two or more
  reductions. One reduction with a per-row result, such as
  `sqrt(mean(x, {-1}, true) + eps)`, keeps its
  [reduction epilogue](#reduction-epilogues).

Selection starts with every eligible reduction inside a group. Each reduction's
pass evaluates its operand again from the stage's inputs, so a group's work and
source grow with the square of its reductions: a legal group with more than
four (`cuda_row_max_reductions`) stores its earliest reduction in dependency
order until it fits. Norm, softmax, log-softmax and `logsumexp` need two, so
three stacked norms and a softmax keep the last norm and the softmax. A stage
that is not a legal group yields a [prologue](#reduction-prologues) when that
forms a group, and otherwise stores the reductions whose operand shape differs
from that of its latest reduction in graph order, such as a `[R,128]` row sum
added into a `[R,256]` softmax, or all of its reductions when none differs. The
graph is partitioned again until every stage passes. A reduction that another
stage also reads is stored and read from its buffer, as in training graphs
whose backward pass reuses the forward mean.

A row stage launches one block per row with `row_threads` threads, the next
power of two at or above C from 32 to 256, and no dynamic shared memory. For
each reduction in dependency order, all threads write its operand row to a
static shared buffer. For a sum or mean, each thread then adds its strided
columns from +0 with `__fadd_rn`, and the block
adds the partials in the [tree reduction](cuda.md#tree-reductions)'s fixed
order, so sums and means round differently from `Baseline` and repeat bit for
bit; a mean divides by the count as a constant division. Min/max fold across
the block as a tree reduction does:
every thread seeds with the first term, folds its strided columns while
tracking the column of its selection, and the block combines the partials with
the tree's exact rule, so the first NaN and the later of tied terms, signed
zeros included, win as in the sequential fold. Per-row values are
computed once per pass, before the column loop; each pass evaluates its
operand again from the stage's inputs rather than keeping it in shared memory.
A group's min and max match `Baseline` bit for bit.

`kernel_analysis --cuda --size 256` reports these launch counts:

| Case | Baseline | Default |
|---|---:|---:|
| norm | 5 | 1 |
| attention | 8 | 3 |
| attention_exp_log_softmax | 9 | 3 |
| loss | 10 | 3 |

Folding sums across the block is measured against a row group whose thread 0
adds each row in index order, the strict row kind this one replaced. On an
RTX 5070 (CUDA 12.8, Release, GPU events, medians of 7 samples, means of two
passes that agree within 0.3%), with only the row groups of each `Default`
plan switched between the two kinds, times in microseconds:

| Case | Strict rows | Tree rows | Tree / strict |
|---|---:|---:|---:|
| norm N=256 | 3.00 | 2.92 | 0.97 |
| norm N=512 | 7.99 | 5.55 | 0.70 |
| attention N=256 | 38.97 | 38.93 | 1.00 |
| attention N=512 | 94.38 | 93.32 | 0.99 |
| attention N=512, 8 heads | 129.78 | 121.43 | 0.94 |
| loss N=256 | 6.86 | 6.75 | 0.98 |
| loss N=512 | 13.41 | 10.99 | 0.82 |

No graph ran slower with tree rows, and no output element moved further from
`Baseline`'s than 3.9e-07 of the output's largest magnitude. The attention
times are mostly its matmuls. The program and both passes are in
[benchmarks/studies/2026-11-12-cuda-strict-sums.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-12-cuda-strict-sums.md)
(`row_groups.cpp`).

The cross-entropy loss sums each row's selected log-probability first, so its
row group writes `[N,1]` and the batch sum that follows adds N terms, not N x C.
Measured on an RTX 3060 Ti (CUDA 12.9, GCC Release) with
`kernel_analysis --cuda --case loss --size 512`, three alternating runs of 100
samples, device-resident GPU medians in ms:

| Loss, N=512 | Baseline |
|---|---:|
| one sum over N x C terms | 2.024 |
| row sums, then N terms | 0.266 |

Each row also adds a check that is +0, or NaN when its label names no class.
A gather of a zero table computes it in one more launch. A per-row count of
matching classes took no launch but a second pass over the N x C terms in the
row group, and cost more. Same setup, three alternating runs against the loss
without a check:

| Loss, N=512 | Baseline |
|---|---:|
| no label check | 0.266 |
| gather label check | 0.269 |
| per-row match count (two runs) | 0.355 |

An explicit plan may set a legal row group's `row_threads` to any power of
two from 32 to 256; its `compute` stays empty and other fields stay zero.
`validate_plan` rejects a row schedule on any other backend, on a stage that is
not a legal group or holds no unstored reduction, and the reverse: an unstored
reduction inside a stage without a row schedule.

## CUDA output blocks

A CUDA stage normally gives each output a thread, which loads both factors of
every product itself. For a convolution, a sum of products over input channels
and kernel taps, that is most of its time. `Default` therefore gives
a CUDA sum or mean of a product over axes other than the trailing ones the
[output block](webgpu.md#output-blocks) WebGPU takes, built from the same
[transformations](#loop-transformations): each thread computes a block of
neighboring outputs in registers, lanes along the innermost output axis each
factor is broadcast along, so one load of a factor serves every lane along
that axis. For `nn::conv2d` these are the output channels by the output
columns. Each output adds its terms in the scalar order, so results match
`Baseline` bit for bit, and the stage's reason is `CUDA output block`.

The block is 8 lanes along the outer axis by 4 along the inner, each halved
until it divides its axis, then the larger halved while the stage would run
fewer than 2^14 threads. A CUDA stage takes it from 4 lanes in all, and only
where [launch selection](#cuda-reduction-launch-selection) would otherwise
keep one thread per output in 256-thread blocks: sums over trailing axes,
trees and 32-thread blocks keep their schedules, and min and max take no
block. A fused `pad` in the lanes rules a block out, as on
the CPU; `nn::conv2d` stores its padded input first.

Measured on an RTX 5070 (CUDA 12.8), GPU events, medians of 7 samples with the
variant order rotating, the output of every call compared bit for bit with the
scalar stage's. Two passes agree within 1%, the last row within 4%; times are
ms.

| Sum | Scalar stage | Output block | Lanes | Block / scalar |
|---|---:|---:|---|---:|
| `conv2d` 3x3, `[2,320,64,64]` to 320 channels | 16.57 | 2.134 | 8 x 4 | 0.13 |
| `conv2d` 3x3, `[4,512,28,28]` to 512 | 16.25 | 2.509 | 8 x 4 | 0.15 |
| `conv2d` 1x1, `[2,320,64,64]` to 320 | 0.939 | 0.226 | 8 x 4 | 0.24 |
| `conv2d` 3x3, `[8,32,32,32]` to 64 | 0.1509 | 0.0703 | 8 x 4 | 0.47 |
| `conv2d` 3x3, `[2,8,128,128]` to 16 | 0.0397 | 0.0213 | 8 x 4 | 0.54 |
| `conv2d` 3x3, 2 groups, `[1,64,64,64]` to 64 | 0.0802 | 0.0465 | 4 x 4 | 0.58 |
| `conv2d` 3x3, stride 2, `[2,64,64,64]` to 128 | 0.1566 | 0.0944 | 4 x 4 | 0.60 |
| `sum(a * b, {2})`, `[4,128,256,1]` by `[4,1,256,128]` | 0.0187 | 0.0139 | 2 x 2 | 0.74 |
| `conv2d` 3x3, `[2,8,64,64]` to 16 | 0.0114 | 0.0085 | 2 x 4 | 0.75 |
| `conv2d` 3x3, `[1,64,56,56]` to 64 | 0.1194 | 0.0915 | 2 x 4 | 0.77 |
| `conv2d` 1x1, `[2,64,32,32]` to 64 | 0.0094 | 0.0087 | 2 x 4 | 0.93 |
| `sum(a * b, {2})`, `[8,64,64,1]` by `[8,1,64,64]` | 0.0032 | 0.0035 | 2 | 1.09 to 1.13 |

The last row is why a block needs 4 lanes: the 2 lanes the rule leaves that
sum ran slower than a thread per output, so it stays scalar. Smaller sums,
such as a 3x3 convolution of `[1,3,32,32]`, would run fewer than 2^14 threads
and stay scalar too. The programs and both passes are in
[benchmarks/2026-11-12-cuda-lanes](https://github.com/KrispWaffle/intellect/tree/bench-archive-2026-11/benchmarks/2026-11-12-cuda-lanes).

An explicit plan may unroll lanes on any CUDA stage whose compute is a
nonempty matmul, sum, mean, min or max, with `unroll_axis` as on
[the CPU](#cpu-output-lanes); the lanes must divide their axes, since a CUDA
thread runs no tail.

A CUDA matmul takes no output block. Over 291 shapes on an RTX 5070, the best
block of outputs in registers, without shared memory, took a median 1.37 of
the 64x64 tile's time where `Default` picks that tile, so no mode gives a
matmul one; [shared tiles](#blocks-and-shared-tiles) stage its operands
instead. `matmul_sweep.cpp` in the same cuda-lanes directory ran it.

## Strict tiled matmul

`Default` tiles a CUDA matmul stage by the last two CUDA matmul rules of
[the default recipe](#the-default-recipe):

- M >= 32, N >= 32, the matmul can read an operand in place through a view,
  and either both operands are ordinary 2D matrices or the right operand is
  among its views.
- M >= 16, N >= 16, and batches*M*N*K >= 2^24 (`cuda_tile_min_products`) or
  an output of 24 or more 64x64 tiles, where batches is the number of M x N
  matrices in the broadcast output, 1 for 2D operands. There is no minimum K.
  See
  [the tile size threshold](#the-tile-size-threshold) and
  [batched matmuls](#batched-matmuls).
- Below that, both operands are 2D and none is read in place through a view,
  16 divides M, N and K, K >= 128 (`cuda_aligned_tile_min_k`) and M*N >=
  16,384, 64 blocks of the 16x16 tile (`cuda_aligned_tile_min_blocks`). A view
  that would be read in place is copied, and the copy follows this rule.

Other matmuls stay scalar with a reason. Only
the tile reads a transposed operand in place, such as `k` in
`matmul(q, transpose(k))`; scalar matmuls and CPU output blocks copy it first
([shape operations](operations.md#shape-operations)). Taking the tile below
the size threshold saves that copy's launch, for example before attention's
`QK^T`. Against the copy and a scalar `QK^T`, that tile was timed only for
square attention at N = 32 to 256 with K = N, on an RTX 5070, where it ran no
slower; `cuda_transposed_tile_min_extent` keeps outputs of fewer than 32 rows
or columns on the copy. A
transpose that is copied anyway, such as one with two consumers, leaves its
matmul under the size threshold. A matmul of fewer than 32 output rows or
columns, and a batched one whose only view is its left operand, read a
transposed or permuted view in place only from the size threshold. With 32 or
more rows and columns, a batched matmul whose right operand is a view, such as
attention's per-head `QK^T` and `PV` over head views, or a batch of
`a @ transpose(b)`, is tiled in place below the threshold too: card #146 timed
it against main's copy and scalar matmul on 40 shapes, two passes on each GPU,
at 0.44 to 0.83 of the time on the RTX 3060 Ti and 0.43 to 0.86 on the RTX 5070.
Its batched left views alone ran 0.77 to 1.03, slower on two shapes, and keep
the copy.

A transposed left operand is copied where its copy tiles and the copy was
faster: a 2D matmul that would read only its left operand through a
transposed view is not tiled in place, so view selection copies the view and
the copy is tiled, where the copy tiles (from the size threshold, or below it
where 16 divides M, N and K, M is 32 or more and K is 1,024 or more,
`cuda_left_copy_aligned_min_m` and `cuda_left_copy_min_k`) and either M is 64
or less (`cuda_left_copy_max_m`) and the copy has at most 2^21 elements
(`cuda_left_copy_max_elements`), or M is larger, K is 1,024 or more and N is
M or more. View selection tells the recipe which operands it copied this way,
and below the size threshold only such a copy takes the tile: a transpose
stored because two matmuls share it, or because it transposes an expression,
keeps the scalar matmul it had. Card #146 timed this against main's plans on
the 55 shapes it changes, on both GPUs, two passes each: 0.49 to 0.97 of the
time on the RTX 3060 Ti (median 0.87) and 0.47 to 0.98 on the RTX 5070. It
covers the eight shapes card #107 left tiled in place below the size
threshold, with M and N of 32 or more (0.82 to 0.90 and 0.85 to 0.93), and
the ones past #107's extents: N above 1,024, K above 16,384 up to the copy's
bound, and M above 64 where N is at least M. At M of 64 and K of 65,536 the
copy gained no more than the spread of the timings on the RTX 3060 Ti (about
2%, against 11% on the RTX 5070), hence the bound. Where M is larger than 64
and N, as in an MLP's weight
gradient `dW1 = x^T dY` with M = 784, the tile in place was faster (up to 1.49
times faster at 2048x4096x64) and is kept; under the size threshold with M of
16 the copy only tied the scalar plan on the RTX 5070. A batched matmul and
one that reads both operands through transposed views still tile the views in
place: card #146 timed their copies on both GPUs, and no copy was faster on
every shape (the `beyond` set of
[benchmarks/studies/2026-11-14-cuda-matmuls.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-14-cuda-matmuls.md),
"Classes that keep main's plan"). Card #107's first form of the rule, within
M of 64, N of 1,024 and K of 16,384 from the size threshold, ran the 38 shapes
it copied in 0.44 to 0.93 of the time of their old tile in place on the RTX
3060 Ti (`left-copy-transposed.txt` in the same benchmark directory).

Where the matmul is tiled either way, the sweep of PR #185 timed reading a 2D
transposed view in place against copying the view, on an RTX 3060 Ti (CUDA
12.9), with M of 16 to 64, N of 16 to 1,024 and K of 256 to 16,384, two
passes, and on an RTX 5070 (NVRTC 12.8), two passes; every plan matched the
scalar stage bit for bit. A right operand read in place took 0.60 to 1.00 of
the copy's time where M or N is 16 to 31 (median 0.82; RTX 5070 0.54 to
1.00, median 0.80) and 0.63 to 0.99 where both are 32 or more (median 0.84;
RTX 5070 0.58 to 0.99, median 0.90), so `Default` keeps reading it in place.
A left operand read in place took 1.09 to 1.42 of the copy's time where M or
N is 16 to 31 (median 1.17; RTX 5070 1.14 to 1.71, median 1.20) and 1.08 to
1.42 where both are 32 or more (median 1.18; RTX 5070 1.08 to 1.65, median
1.17), so `Default` copies it. The sweep is the `transposed` set of
[benchmarks/studies/2026-11-14-cuda-matmuls.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-14-cuda-matmuls.md).

The tile is [`shared_tile`'s transformations](#blocks-and-shared-tiles),
padded where it does not divide M or N. A tiled matmul uses the 64x64x16
register tile when its output covers at least 24 tiles of 64x64
(`cuda_register_tile_min_blocks`), counting every batch; below that, the
32x32x16 tile where M and N are 32 or more (`cuda_wide_tile_min_extent`), its
output covers at least 17 tiles of 32x32 (`cuda_wide_tile_min_blocks`) and it
reads no right operand in place through a view without the left one, and the
16x16x16 tile otherwise
([the tile size threshold](#the-tile-size-threshold)). Each of the 64x64
tile's 256 threads keeps a 4x4 block of outputs in registers, so one
shared-memory read feeds four products. Fewer blocks than SMs leave the GPU
partly idle, which the larger tile cannot repay.

You can request a tile explicitly on any matmul stage with rank >= 2
operands, K > 0 and a nonempty output of at least 2 rows and 2 columns,
including batched and broadcast inputs below the threshold. Edit the plan,
then regenerate the source and launches together with `generate_cuda`
(declared in `backends/cuda/render.hpp`):

```cpp
#include "intellect.hpp"
#include "backends/cuda/render.hpp" // not included by intellect.hpp
#include <utility>

GeneratedKernel k = generate(output, options);
for (auto &stage : k.plan.stages)
  if (stage.compute && stage.compute->op == Op::MATMUL)
    stage.schedule = shared_tile(stage, 1); // the 16x16x16 tile
CudaCode code = generate_cuda(k.plan, k.kernel_name);
k.source = std::move(code.source);
k.launches = std::move(code.launches);
auto kernel = CudaJitKernel::compile(std::move(k));
```

Never compute launches yourself. `shared_tile` throws for a stage it cannot
tile: rank-1 operands, K = 0, an empty output and an output of one row or one
column, which has no axis to block. `generate_cuda` validates the plan, and
`CudaJitKernel::compile` checks that plan, launches and bindings agree and
that the shared memory fits the device; a tile's launch follows its stage's
nest, so the runtime needs the plan. The edited `reason` is not updated for
you; the benchmark rewrites it when it forces a tile.

Each thread accumulates its outputs, one in the 16x16 tile and 16 in the
64x64 tile, from +0 in ascending K with separate `__fmul_rn` and `__fadd_rn`.
A last chunk shorter than 16 steps runs only its own steps, and a lane past
the output's rows or columns stores nothing. The arithmetic order is the
scalar schedule's, so results match it bit for bit. The CUDA hardware tests
compare forced-tile and fused plans bitwise against the same host references
as the scalar schedule, and padded tiles against `Baseline` on the same
device over alternating input sets.

### Batched matmuls

A batched matmul, such as the `[heads, T, d]` products in
`nn::MultiheadAttention`, tiles from batches*M*N*K >= 2^24
(`cuda_tile_min_products`), or from 24 blocks of the 64x64 tile, with at
least 16 output rows and columns. There is no minimum K: attention's `QK^T`
has K equal to the head width. The 64x64 tile's block count includes the
batches, so 2x64x784x256, with 8 blocks, takes the 32x32 tile.

A sweep of 283 batched shapes on an RTX 5070, run twice, set the 2^24
threshold. From 2^24 up, every shape it tiles ran at least 5% faster than
scalar in both runs, but for one shape in a run that other work on the GPU
slowed. Below 2^24, a tile could win in one run and lose in the next. Outputs
of one row ran about 3 times slower on either tile, hence the 16-row and
16-column floor (`cuda_tile_min_extent`). The sweep and `analyze.py`, which
scores a candidate rule, are in
[benchmarks/2026-11-09-batched-tiles](https://github.com/KrispWaffle/intellect/tree/bench-archive-2026-11/benchmarks/2026-11-09-batched-tiles).

### The tile size threshold

A 2D matmul takes the threshold that [batched matmuls](#batched-matmuls) set:
`[M, K]` by `[K, N]` is the computation of a batch of one. Sweeps of the
scalar stage and the tiles over hundreds of 2D and batched shapes, two passes
each, score a rule by the shapes where its pick is not the fastest:

- `cuda_tile_min_products`, 2^24. On an RTX 5070, one threshold for 2D and
  batched matmuls replaced a 2D rule of K >= 128 and M*N*K >= 2^27, and its
  pick was slower than that rule's on no shape
  ([benchmarks/studies/2026-11-13-default-recipe.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-13-default-recipe.md)).
- `cuda_register_tile_min_blocks`, 24. On an RTX 3060 Ti, the 64x64 tile from
  24 of its blocks at any size, and below that the 16x16 tile from 2^24, ran
  each of the 47 shapes it changed in 0.36 to 0.93 of its time under that
  threshold alone. From 16 blocks the 64x64 tile lost, by up to 1.89 at
  4x65x97x81.
- `cuda_wide_tile_min_extent`, 32. Where the 16x16 tile was still picked, the
  32x32 tile ran 0.56 to 0.81 of its time on the 16 such shapes of the RTX 3060
  Ti sweep and 0.72 to 0.83 on the 5 the RTX 5070 timed. Over a left view read
  in place, alone or beside a right one, card #146 timed it on both GPUs on the
  32 shapes where it changes the plan after the left-view copy: 0.58 to 0.90 of
  the 16x16 tile's time on the RTX 3060 Ti and 0.71 to 0.94 on the RTX 5070.
  Over a transposed right view alone, 2D or batched, it was slower on some
  shapes, by up to 1.26 and 1.33, so such a matmul keeps the 16x16 tile.
  Attention's PV, whose right operand is a head view with contiguous rows, ran
  faster on it (0.61 to 0.63 and 0.74 to 0.84 on 4 shapes), but no program
  reads that view in place (the transformer copies it with its fused
  producer), and four shapes do not set a rule for such views, so PV keeps the
  16x16 tile in place too.
- `cuda_wide_tile_min_blocks`, 17. Those shapes all had 32 or more blocks of
  the 32x32 tile. Over a copied transposed operand on the RTX 3060 Ti, the
  32x32 tile ran 0.61 to 0.88 of the 16x16 tile's time on the 14 shapes with
  32 or more of its blocks, and 1.05 to 1.47 (median 1.38) on the 36 with 16
  or fewer, so those keep the 16x16 tile. Card #146 timed 17 to 96 blocks on
  both GPUs: from 17 to 23 blocks the 32x32 tile was slower than the 16x16
  tile on 16 of 29 shapes on the RTX 3060 Ti and on all 29 on the RTX 5070
  (1.13 to 1.38), from 24 to 31 on 6 and 30 of 49, and from 32 on 14 and 22 of
  173. The GPUs disagree from 17 to 31 blocks, and every other minimum or
  padding bound tried was slower on some shape on one of them, so the minimum
  stays 17 (the benchmark's README, "The 32x32 tile from 17 blocks").
- `cuda_aligned_tile_min_k` and `cuda_aligned_tile_min_blocks`, 128 and
  64. Below the size threshold, a 2D matmul of stored operands that the
  16x16 tile divides with no padded row, column or step ran faster tiled than
  scalar on both GPUs where its output has 64 or more of that tile's blocks:
  0.39 to 0.87 of the scalar stage's time on the 38 such shapes of card #146's
  `below` and `aligned` sets on the RTX 3060 Ti, 0.62 to 0.90 on the RTX 5070.
  With fewer blocks the tile took up to 1.02 times the scalar stage's time on
  the RTX 5070, and where 16 does not divide M, N or K it was slower on more
  than half the ragged shapes on both GPUs, by up to 1.66.

These sweeps are in
[benchmarks/studies/2026-11-14-cuda-matmuls.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-14-cuda-matmuls.md).

## CPU matmul selection

`Default` gives a C or LLVM matmul an output block: the
[transformation](#loop-transformations) `{Unroll, 0, lanes}`, which
`unroll_flat(lanes)` builds. It computes `lanes` neighbors of the flat output
side by side, each in its own accumulator, adding its products in ascending K
as the scalar schedule does, so results match `Baseline` bit for bit. The
native compiler keeps the accumulators in vector registers.

The two C and LLVM matmul rules of [the default recipe](#the-default-recipe)
pick the lanes. They are the same on both backends, and a batched or
broadcast matmul, such as attention's `[heads, T, d]` products, counts by the
K and N of one of its matrices ([batched CPU blocks](#batched-cpu-blocks)):

- Where 8 divides N, the block has the widest of 32, 16 and 8 lanes that
  divides N. Its lanes lie along one output row, share that row's element of
  the left operand and read neighboring elements of the right one. On C,
  where those lanes are fewer than N and 2 divides M, the block takes them in
  two rows, except on a host with 16 vector registers (x86-64 without
  AVX-512) where one matrix of the right operand holds fewer than 65,536
  elements (`cpu_two_matmul_rows`). The two rows share each element of the
  right operand they read
  ([lanes in two rows](#lanes-in-two-rows)).
- Elsewhere it has 4 lanes, from 4 outputs: a group of 4 may cross into the
  next row, where each lane reads its own operands, and a
  [tail](#loop-transformations) computes the outputs left over.
- A matmul of fewer than 4 outputs stays scalar.

Only nonempty matmuls with positive K whose operands both have rank 2 or more
qualify. A qualifying matmul
with a [matmul epilogue](#matmul-epilogues) stays blocked, and each lane
evaluates the epilogue after its sum. Vector matmuls
retain their automatic scalar schedules, and CPU sums and means use
[split sums](#cpu-split-sums) or [output lanes](#cpu-output-lanes). `Baseline`
stays scalar.

### When a matmul takes lanes

A sweep timed the scalar stage and lanes of each width on 220 shapes on each
of C and LLVM, on one thread of a Ryzen 7 7800X3D with GCC 15.2.0 and clang
21.1.8. Lanes along a row took 0.02 to 0.95 of the scalar stage's time on all
366 such shapes. Four lanes that cross rows took 0.28 to 0.82 of it from
K = 47, but below K = 32 they lost on some shapes, by up to 1.54 on LLVM, so
they started at K = 32 then. The rule picked the faster of
scalar and lanes on more shapes than the per-backend tables it replaced, and
no slower than them on any shape of that machine. `cpu_matmul_rule.py` and
every changed shape are in
[benchmarks/studies/2026-11-13-default-recipe.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-13-default-recipe.md).

With clang as the only JIT compiler and C compiled with `-march=native
-fno-unroll-loops`, the same shapes were timed again on 2026-11-22 on the
Ryzen, clang 21.1.8, three passes at one thread and two at 16. Taking lanes on
every shape picked the slower of scalar and lanes on 1 C shape (by 1.01) and 8
LLVM shapes (by up to 1.55) at one thread, against 18 C shapes (by up to
4.24) and 9 LLVM shapes (by up to 3.35) for the K = 32 floor, and at 16
threads on 1 shape per backend against 8 and 3. So 4 lanes no longer wait for
K = 32
([benchmark](https://github.com/KrispWaffle/intellect/tree/bench-archive-2026-11/benchmarks/2026-11-22-clang-defaults/cpu-matmul)).

The sweep of PR #185 timed the same shapes on an Intel Core i7-12700, one
thread, GCC 13.3.0 and clang 18.1.3. The rule still picked the faster on more
shapes than the tables, but 27 C shapes ran slower than under them, by up to
1.35. Each had lanes equal to N, which GCC 13.3 ran 5 to 8 times slower than
half as many lanes, while GCC 15.2 ran them fastest. The times and scores are
in
[benchmarks/studies/2026-11-14-cpu-matmul-lanes.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-14-cpu-matmul-lanes.md).

Every lane of a row reads the same left operand value. The loop vectorizer of
GCC 13 and 14 cannot vectorize that value across lanes, and where the lanes
are the whole row it vectorizes each lane's sum alone over four iterations
instead, shuffling its loads apart and spilling. Generated C therefore turns
that vectorizer off for GCC before 15 in a stage whose reduction loop has a
load that every lane reads, and their basic-block vectorizer keeps a vector
accumulator per four lanes. With it, GCC 13.3 ran the 74 matmuls of that
sweep whose lanes equal N in 0.12 to 0.36 of their former time, and on its
square shapes with N = 8, 16 and 32 half the lanes now take 1.04 to 2.33 times
as long as the whole row. GCC 15 and clang
compile the same code as before. The measurements are in
[benchmarks/studies/2026-11-17-c-lane-vectorizer.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-17-c-lane-vectorizer.md).

### Lanes in two rows

The [schedule search](#measured-selections) found C's and LLVM's 512^3 matmuls faster with 2
more lanes along a column after the 32 lanes of a row,
`unroll(0,32)+split(0,16)+unroll(0,2)`. The i7-12700 sweep above timed that
move, `unroll_axis` of 2 along M after the rule's lanes, on every shape: on
the 105 per backend whose lanes are 8 or more and fewer than N, with M even,
it took 0.63 to 0.99 of the lanes' time on C (median 0.96, none slower), and
0.65 to 1.60 on LLVM (median 1.16, 93 slower by more than 3%). The Ryzen 7
7800X3D sweep timed the same move on 5 of those C shapes, 2 rows of 8 lanes
against 8 lanes, at 0.73 to 0.79, and its search found 0.84 on C's 512^3; on
LLVM it timed 0.81 to 0.88 and 0.95. So `Default` takes the two rows on C,
where both machines ran them faster, and not on LLVM, where clang 18 lost on
most shapes. Results keep `Baseline`'s bits: each lane still adds its
products in ascending K.

The 2026-11-22 sweep, clang 21.1.8 with C at `-march=native -fno-unroll-loops`,
timed two rows on C at 0.24 to 0.92 of one row's time where the lanes are
fewer than N (105 shapes, median 0.76, none slower by more than 3%), and at
0.55 to 1.00 where the lanes are all of N (74 shapes, median 0.77, none
slower). LLVM still ran them slower, median 1.25 on the first 105 shapes. The
condition that the lanes be fewer than N, which came from GCC 13.3's spills,
stays for another reason: two rows of whole-row lanes made a two-layer
transformer's training step 1.65 MB of C instead of 1.16 MB and its cache hit
67 ms instead of 51, for no gain in its run time
([benchmark](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-clang-defaults.md#matmul-lanes-and-two-rows)).

The same sweep on an Intel Core i7-12700, which has AVX2's 16 vector
registers and no AVX-512, with clang 18.1.3, timed two rows on C where the
lanes are fewer than N against one matrix's K x N of the right operand:

| K x N | Shapes | Two rows over one row |
|---|---:|---|
| below 16,384 | 53 | 1.44 to 1.90 (median 1.67) |
| 16,384 to 262,143 | 50 | 0.76 to 1.48 (median 1.14); one size runs either way as the batch changes |
| 262,144 (512^3) and 1,048,576 (1024^3) | 2 | 0.73 and 0.64 |

Taking two rows from K x N = 65,536 ran the 105 shapes in 1.04 of the faster
plan's total time, against 1.25 with one row everywhere and 1.10 with two
everywhere. So with 16 vector registers C takes two rows from 65,536 elements
of the right operand per matrix, and above 1,048,576, the largest timed, it
keeps them. With 32 (AVX-512, and every target but x86-64) it takes them at
any size: on the Ryzen two rows made a two-layer transformer's training step
run in 4.27 ms instead of 6.1 on one thread. With these plans, and C tuned
generically without AVX-512, the 256^3 to 1024^3 matmuls,
`relu(x @ w + b)` (512x1024x1024) and that step ran in 0.27 to 0.83 of main's
time on the i7 and 0.16 to 0.83 on the Ryzen, at 1 and 16 threads, against
main's GCC JIT
([benchmark](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-23-two-rows-vs-main.md)).
The plan then depends on the host, its bits do not
([benchmark](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-clang-defaults.md#second-cpu)).

### Batched CPU blocks

A batched or broadcast matmul takes the lanes of its per-matrix K and N by
the same two rules. So attention's `[heads, T, d]` products block like a
`[T, d]` matmul of the same K and N, and a batch of one blocks like the 2D
matmul it contains. Lanes along a row do not lose at short K: on the
attention shapes of K = 16 in the [lanes sweep](#when-a-matmul-takes-lanes),
16 and 32 lanes took 0.73 to 0.86 of the scalar stage's time on LLVM and 0.13
to 0.18 on C.

## Explicit CPU output blocks

`unroll_flat(width)` is the schedule of an output block: `width` neighbors of
a stage's flat output computed side by side on C or LLVM, each in its own
accumulator. It is the single [transformation](#loop-transformations)
`{TransformKind::Unroll, 0, width}`, so any width from 2 to 64 that the output
holds is legal, on a matmul or reduction with a nonempty output and domain,
with or without a fused epilogue or prologue.

The output is `[batch..., M, N]` and each output visits K in the same ascending order as
the scalar schedule. Only independent outputs interleave. Each lane then runs
the stage's scalar epilogue instructions on its own result. This is not a
reassociated dot product. The native compiler may vectorize independent outputs
without changing those recurrences.

A block's outputs are consecutive in the flattened output. Where the width
divides N they are columns of one row. Otherwise a block can span two rows or
two batches: each lane finds its operands' rows, columns and batch matrices
from its own output index, and reads a batch axis of extent 1 at the same
matrix for every index. When the width does not divide the output count, a
last iteration, the tail, computes the outputs left over. The C stage function
runs any `[begin, end)` of those iterations, so a range of any length gives
the same results. Empty outputs and zero K stay `Scalar`, and an output
smaller than the width takes no block. Assembly is unchanged and takes no
transformations.

This complete example requests 8 lanes on a C matmul:

```cpp
#include "intellect.hpp"
#include <iostream>
#include <memory>
#include <utility>
#include <vector>

int main() {
    auto a = std::make_shared<Tensor>(std::vector<int>{4, 8}, std::vector<float>(32, 1.0f));
    auto b = std::make_shared<Tensor>(std::vector<int>{8, 16}, std::vector<float>(128, 2.0f));
    auto generated = generate(matmul(a, b), {Backend::C});
    auto &stage = generated.plan.stages.at(0);
    stage.schedule = unroll_flat(8);
    stage.reason = "explicit 8-output block";
    auto code = generate_c(generated.plan, generated.kernel_name);
    generated.source = std::move(code.source);
    generated.cpu_stages = std::move(code.stages);
    auto kernel = JitKernel::compile(std::move(generated));
    std::cout << kernel.run().front() << '\n'; // 16
}
```

`generate_c` returns the source and its CPU stages, which must replace both
fields. For LLVM, generate with `Backend::LLVM` and assign the source text that
`generate_llvm` returns; LLVM kernels have no CPU stages. The functions are
declared in `render/cstyle.hpp` and `render/llvm.hpp`, also included by
`intellect.hpp`.
The JIT needs clang; source generation alone does not. Set `JitOptions::compiler` for an explicit executable path.

To force another width, pass it to `unroll_flat`; for lanes along rows and
columns at once, use `unroll_axis` once per axis. To force unblocked
execution, leave the `Baseline` plan unchanged, or reset `stage.schedule = {}`
before regenerating the source. Explicit plan choices bypass the automatic
thresholds and still undergo schedule validation.

## Math function measurements

C kernels compute intellect's own `exp`, `log`, `tanh`, `erf`, `sin` and
`cos` ([Math and comparisons](operations.md#math-and-comparisons)) and call
the C library's `powf`; LLVM and CUDA kernels call their target's math
library. Each choice is the faster one for that backend's target on both
CPUs measured: a Ryzen 7 7800X3D (Zen 4) with clang 21.1 and glibc 2.43, and
a Core i7-12700 (Alder Lake, AVX2 without AVX-512) with clang 18.1. One call
per element over 2^20 floats in a `restrict` loop with the JIT's flags,
median of 21 runs, each machine's C library's time over intellect's
(`micro.c`; the `pow` row times SLEEF's `xpowf` ported like the others,
which these numbers kept out of C kernels):

| Function | Ryzen, baseline x86-64 | Ryzen, `-march=native` | i7, baseline x86-64 | i7, `-march=native` |
|---|---:|---:|---:|---:|
| `exp` | 1.56 | 5.58 | 1.52 | 2.53 |
| `log` | 0.95 | 2.85 | 0.76 | 1.46 |
| `tanh` | 0.51 | 1.52 | 1.67 | 3.21 |
| `erf` | 0.42 | 1.36 | 0.84 | 2.18 |
| `sin` | 0.68 | 1.66 | 0.76 | 1.44 |
| `cos` | 0.66 | 1.67 | 0.74 | 1.47 |
| `pow` | 0.31 | 0.99 | 0.37 | 0.68 |

The functions are straight-line arithmetic in double-float precision, tens of
operations per element: in 4 SSE2 lanes with 16 registers they lose to the
C library's scalar code except for `exp` (and `tanh` on the i7, whose C
library's `tanhf` is three times as slow as the Ryzen's), and in 8 AVX2
lanes they win, except `pow`, which ties on the Ryzen and loses on the i7.
C kernels compile with `-march=native`
([floating-point behavior](operations.md#floating-point-behavior)), and LLVM IR
for the baseline target, so C takes intellect's functions but `pow`, and LLVM
keeps the library. GCC vectorizes none of these loops at `-O2`, and they ran
0.07 to 0.44 times as fast as its C library calls (GCC 15.2 on the Ryzen).

Whole C stages, one thread, the branch before them (the C library) against
intellect's functions, microseconds per call, median of 3 rounds of the
median of 15 calls (`stages.cpp`); softmax and log-softmax rows of 1,024
over 256 rows, the activations over 2^18 elements, a transformer of context
64, width 128, 4 heads and 2 layers. None of these stages calls `pow`.

| Stage | Ryzen, C library | Ryzen, intellect | Ryzen speedup | i7, C library | i7, intellect | i7 speedup |
|---|---:|---:|---:|---:|---:|---:|
| `softmax` | 687 | 366 | 1.88 | 1067 | 736 | 1.45 |
| `log_softmax` | 1361 | 859 | 1.58 | 1262 | 1185 | 1.07 |
| `gelu` (`erf`) | 883 | 844 | 1.05 | 2281 | 1284 | 1.78 |
| `gelu_tanh` | 744 | 607 | 1.22 | 2599 | 969 | 2.68 |
| `silu` | 452 | 139 | 3.26 | 516 | 238 | 2.17 |
| transformer forward | 1250 | 1216 | 1.03 | 1764 | 1719 | 1.03 |
| transformer Adam step | 4159 | 4101 | 1.01 | 4892 | 4854 | 1.01 |

`log_softmax` gains only because its sum of `exp` terms
[splits](#cpu-split-sums): kept sequential, the function ran one term at a
time, scalar, at half the C library's speed. A loop the native compiler
cannot vectorize runs intellect's functions scalar, 2.2 (`exp`) to 14 (`sin`)
times slower than the C library: `tanh` of 2^20 terms in a sequential sum
took 24 ms in a C kernel, against 3.4 ms calling `tanhf` in an LLVM kernel
(`split_math.cpp`).

On the RTX 5070 (driver 595), NVRTC with intellect's flags, CUDA's library
ran 32 calls per element 3.1 (`exp`) to 10.8 (`tanh`) times as fast as
intellect's functions, and one call per element of 2^24 at the same speed or
up to 1.6 times as fast (`cuda_math.c`), so CUDA and Nerve keep CUDA's
library. WebGPU keeps its builtins and its own `erf`, `pow` and trigonometry:
WGSL lets a shader compiler fuse a multiply and an add, which the
double-float arithmetic of intellect's functions cannot allow, and the same
GPU ran its own functions faster under CUDA.

A kernel that calls a math function compiles a little longer, since each of
its files carries the functions it calls (`print_math.cpp` prints them).
Median of 3 rounds of `jit_latency.cpp`, a compile miss of layer norm and
log-softmax took 41.7 ms against 37.1, the transformer's forward kernel 156
against 144 ms and its Adam step program 679 against 690 ms; hits stayed
within 0.3 ms. The measurements, programs and the exhaustive accuracy run are
in
[benchmarks/studies/2026-11-22-own-math.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-own-math.md).

## CPU split sums

A sequential sum waits for each addition before starting the next, and the
native compiler may not reorder float additions to use vector registers.
`Default` therefore gives a C or LLVM sum or mean stage of 16 or more
terms over a run of trailing axes, such as a row sum, the
[transformation](#loop-transformations) `{TransformKind::Group, 1, P}`, which
adds the terms into P partial sums and combines them in the fixed order given
under [reductions](operations.md#reductions): 8, and 16 from 128 terms
(`cpu_split_sum_partials` in `recipe.cpp`, measured
[below](#how-many-partials)), and 8 whatever the length when the terms call
`exp`, `log`, `tanh`, `erf`, `pow`, `sin` or `cos`
([measured below](#split-sum-measurements)). The split is part of the stage's scalar lowering, so the
renderers need nothing new, and a split stage still nests its loops and splits
its outputs across [CPU threads](#cpu-threads). Prologues and epilogues fuse as
before.

Automatic selection never splits:

- any sum under `Baseline` or on assembly, which stay sequential, or on CUDA
  and WebGPU, which keep their own reduction schedules;
- min and max, sums of fewer than 32 terms, and empty outputs;
- sums over other axes, such as a column sum or a convolution's sum over its
  channels and kernel taps. Their terms are not neighbors in memory, so the
  column sum ran no faster split, and a split convolution ran 1.5 to 4 times
  slower: once term `r` goes to partial sum `r % 8`, its step no longer folds
  into [loop indices](#cpu-loop-nests). Such sums of a broadcast product take
  [output lanes](#cpu-output-lanes) instead.

Matmuls keep one ascending sum per output. Each output reads its column of B
N floats apart, so splitting K does not let the compiler use vector registers,
while [CPU output blocks](#explicit-cpu-output-blocks) already run independent
outputs side by side.

An explicit plan may group the sum of a C or LLVM stage whose compute is a
nonempty sum or mean of 2 or more terms, with or without a fused prologue or
epilogue: `stage.schedule = group_sum(stage)`, or with another power of two
from 2 to 64 partial sums, `group_sum(stage, 16)`. Validation rejects partial
sums on other backends, on min, max and matmul stages, on empty outputs or
domains, on one term, and together with lanes. The measurements below are of 8 partial
sums; [how many partials](#how-many-partials) compares 4 to 64.

### Split sum measurements

On one performance core of an Intel Core i7-12700, with GCC 13.3 and clang
18.1.3, 8 partial sums ran `sum(x, {1})` of `x` [1024,4096] 5.1 times as fast
as the sequential sum on C and 4.5 times on LLVM, and layer normalization of
[1024,1024] 1.6 and 2.1 times. A column sum of the
same `x` ran in the same time split, because memory, not the chain of
additions, sets its time.

A sum whose terms call `exp`, `tanh`, `erf` or `sin` splits too, into 8
partial sums. C kernels compute those functions inline
([Math and comparisons](operations.md#math-and-comparisons)), so a sequential
sum evaluates them one term at a time and a split sum in vector lanes. On a
Ryzen 7 7800X3D, one thread, clang 21 with the JIT's flags,
`sum(f(x), {1})` of 2^20 terms in rows of 64, 1,024 or 4,096 ran 2.02 to
2.80 times as fast in 8 partial sums as sequentially on C. 16 partials ran
`exp` and `sin` sums up to 13% faster than 8, and `tanh` 9% and `erf` 1.89
times slower: the partial sums and `erf`'s temporaries no longer fit in the
registers. LLVM kernels call the C library, and 8 partials ran their sums at
0.98 to 1.46 times the sequential sum's speed, `tanh` the one below 1, with
16 or 32 within 8% of 8
([benchmarks/studies/2026-11-22-own-math.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-own-math.md)).
Earlier, on an Intel Core i7-12700 with GCC 13.3 and clang 18, such sums
stayed sequential: split, a sum of `exp` library calls ran 19% slower on C
and 3% on LLVM.

A hand-written row sum in the generated C's style, compiled with the JIT's
flags, set the threshold of 32 terms: 8 partial sums ran a row of 24 terms
faster than a sequential sum with both compilers, and a row of 16 as fast
with GCC and 12% slower with clang.

### How many partials

The sweep of PR #185 timed row sums of 32 to 4,096 terms, at 2^18 and 2^22 elements, in
4 to 64 partial sums on the same i7-12700, one thread pinned to a
performance core, GCC 13.3 for C and clang 18.1.3 for LLVM, three passes,
the median of each case's three. Each grouped variant repeated its own bits
and stayed within `2 n u sum|x|` of the sequential sum. Against 8 partials,
the rule above was never more than 1% slower on any of the 23 cases per
backend, with a geometric mean of 0.925 of 8's time on C and 0.942 on LLVM.
From 1,024 terms 32 partials took 0.75 to 0.97 of 8's time on C and 0.85 to
0.96 on LLVM; at 128 to 512 terms 16 took 0.83 to 1.01 and 0.87 to 0.95.
Below 128 terms GCC ran 16 or more partials slower, up to 2.97 times 8's
time at 32 terms, so 8 stays there although LLVM ran 43,690 rows of 96
terms in 0.77 of the time with 16. The [schedule search](#measured-selections) found the same
direction on a Ryzen 7 7800X3D, 32 partials at 0.57 of 8 on C and 16 at 0.80
on LLVM for 4,096 rows of 1,024 terms; no sweep there covers the other row
lengths. The program, the passes and the scoring are in
[benchmarks/studies/2026-11-14-cpu-split-sums.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-14-cpu-split-sums.md).

With clang as the only JIT compiler and C compiled with `-march=native
-fno-unroll-loops`, the rule changed on 2026-11-22. On a Ryzen 7 7800X3D, one
thread, clang 21.1.8, 27 row lengths of 16 to 4,096 terms per backend, three
passes: C sums of 16 and 24 terms took 2.0 to 2.7 times as long sequentially
as in 8 partials, and from 1,024 terms 16 partials took 0.77 to 0.83 of 8's
time against 0.92 to 0.99 for 32, on both backends. Of the rules scored,
8 partials from 16 terms and 16 from 128 left the fewest cases more than 3%
slower than the best partial count (5 on C, 4 on LLVM), at 0.84 of the former
rule's time on C and 0.94 on LLVM (geometric means). Its worst case against
the former rule is LLVM's 16-term sum, 2% slower, which had run within 2% of 8
partials sequentially
([benchmark](https://github.com/KrispWaffle/intellect/tree/bench-archive-2026-11/benchmarks/2026-11-22-clang-defaults/split-sums)).

### The vectorizer and the partial sums

A split sum's partial sums are scalars in the generated C, and clang's SLP
vectorizer packs them into vector registers. Where it starts decides how wide.
With its horizontal reductions on, it started at the pairwise additions that
combine the partial sums after the loop, paired the last two, and followed
them back into the loop: the whole loop ran two floats wide, 16 partial sums
in eight registers. The JIT therefore compiles C with
`-mllvm -slp-vectorize-hor=false`, and the vectorizer starts at the partial
sums and takes all of them in one register, 8 in a `ymm` and 16 in a `zmm`.
Each lane still adds the terms it added before, so the bits are the same.

A term that decodes a narrow code must stay free of branches for this:
`intellect_e4m3`'s `if` for subnormals, inlined once per partial sum, cut the
loop body into blocks the vectorizer does not cross, and it picks with a
select now.

On a Ryzen 7 7800X3D, one thread, clang 21.1.8, three passes of the sweep
above before and after, row sums took 0.69 to 0.88 of their time in 8 partial
sums (16 to 96 terms) and 0.57 to 0.78 in 16 (128 to 4,096 terms). LLVM IR
kernels, which keep the baseline ISA and take no such flag, took 0.98 to 1.03
of theirs. On 16 threads SmolLM2-360M's decode went from 52.0 and 51.0 to 54.5
tokens per second in both runs, and an 8192-term row sum, which runs at memory
speed, did not change. One generated NVFP4 kernel, e2m1 codes times e4m3
scales times `x` over `[8, 2304, 2304]` on one core, took 51.6 ms before,
30.5 ms with the select alone, 51.3 ms with the flag alone and 6.8 ms with
both. With every partial sum in one register, 32 partial sums became the
fastest count from 64 terms on this CPU, where 16 were; the rule above is
unchanged until the i7-12700, which has no 512-bit registers, is swept again
([benchmark](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-25-split-sum-width.md)).

C that `intellect emit` or `intellect export` writes gets these registers only
from a compiler given the same flag; clang without it, and GCC, compile the
same results more slowly.

## CPU output lanes

A sum of products often has a factor that is the same for every output along
one axis. A convolution's window of the input is the same for every output
channel, and in `sum(a * b, {2})` of `[B,M,K,1]` and `[B,1,K,N]`, `a` is the
same for every column. `Default` gives such a C or LLVM sum or mean
an [`Unroll`](#loop-transformations) along one output axis: one step loop
computes 8 neighboring outputs, or lanes, along that axis where 8 divides it,
and else 4. Each lane keeps its own accumulator, starts from
+0 and adds its terms in the scalar order, so its bits equal `Baseline`'s. The
native compiler evaluates the part of the operand the lanes share once and
keeps their accumulators in vector registers. Where the lanes span the whole
axis, GCC 13 and 14 do that only with their loop vectorizer off, which
generated C arranges, as [When a matmul takes lanes](#when-a-matmul-takes-lanes)
describes.

A stage takes lanes when it is a sum or mean of 4 or more terms over axes other
than the trailing ones, with a nonempty output. Its candidates are the output
axes that 8 or 4 divides along which part of its operand, down to the
materialized values, is broadcast. Constants count for nothing, except a
stored broadcast constant, such as a program's result or a matmul's operand,
which later stages read from memory like any other stored value. Lanes along a
candidate share that part, and evaluate the rest of the operand, the lane
part, once per lane. A fused `pad` in the lane part rules the candidate out,
because each lane then tests its own coordinates and loads conditionally; a
pad the sum reads more than once per element is
[stored first](#reduction-prologues) and is no longer fused. The stage takes
the innermost candidate whose lane part calls no math function, such as
`exp` or `tanh`, else the innermost candidate: each costs tens of operations
per lane. The innermost axis reads
neighbors in memory. So `nn::conv2d`, the window sum
`sum(window(x) * w, {C, kH, kW})` of its stored padded input, takes lanes along
the innermost of its output columns, rows and channels that 8 or 4 divides:
lanes along columns or rows share each weight, and lanes along channels share
the window.

On the machine [below](#output-lane-measurements), with `x` `[4,128,256,1]`
and `y` `[4,1,256,128]`, every candidate's lane part in
`sum(exp(x) * exp(y), {2})` calls `exp`, and lanes along its columns ran 1.9
times as fast as one sum with LLVM and 7% to 10% faster with C. In
`sum(x * exp(y), {2})`, lanes along rows, whose lane part is plain, ran 4.9
times as fast as lanes along columns with LLVM and within 4% of them with C.
Both renderers repeat the shared part for every lane and leave merging the
copies to the native compiler, which then merged LLVM's `exp` intrinsics but
not C's calls of the C library's `expf`: the C kernel of the first sum called
`expf` 16 times per 8 lanes, and its LLVM kernel 9 times. Those were plans that
evaluated each `exp` in the sum, before C and LLVM kernels computed intellect's
own math functions, which the native compiler merges like any arithmetic. A plan now stores both, since the sum reads each more than once per
element ([stored and recomputed values](#stored-and-recomputed-values)), and
its lane parts call no math function.

With C, 8 lanes along the columns of a padded window sum with 6 output
channels, `x` `[8,32,32,32]` or `[1,64,56,56]`, ran 1.1 to 1.6 times slower
than none. LLVM ran them 1.6 to 1.7 times as fast as none, and 4 lanes ran as
fast as none or up to 2.9 times as fast on both, which the rule does not model.

Sums over trailing axes take [split sums](#cpu-split-sums) or stay
sequential: lanes along the rows of `sum(x * v, {1})`, `x` `[65536,16]`, ran
6% to 19% slower than one sum. `Baseline` and assembly never take lanes, and
CUDA and WebGPU take output blocks of their own
([CUDA](#cuda-output-blocks), [WebGPU](webgpu.md#output-blocks)).
Nor do min and max, sums with no broadcast part, and axes that neither 4
nor 8 divides. Lanes along an axis that shares nothing, such as the batch of
`sum(a * b, {2})` of `[8,64,64,1]` and `[8,1,64,64]`, ran 1.4 to 1.7 times
slower than one sum. Sums of fewer than 4 terms keep one sum: on one thread,
a sum over 1 to 3 input channels whose terms each add a 3x3 window's
products, of `x` `[1,C,32,32]` and `w` `[16,C,3,3]`, ran up to 1.1 times slower
in lanes with C and 1.2 to 1.3 times slower with LLVM. Over 4 channels it
takes lanes, which ran as fast as one sum with C and 1.17 times slower with
LLVM, and over 6 they ran 2.8 to 2.9 times as fast.

The rule does not model how often each lane re-reads its inputs: on one
thread, lanes along the columns of the 1x1 convolution `sum(x * w, {2})` of
`[8,1,64,32,32]` and `[1,64,64,1,1]`, which it takes, ran 8.7 ms with C and 8.8
to 10.7 ms with LLVM, against 7.4 and 7.7 ms along output channels, though with
16 threads and C they ran 0.65 ms against 0.87. A permuted view can make a plain
lane part read strided memory, which the rule does not see either.

A laned stage runs `numel / W` iterations, where `W` is its lane count, and
one more when it has a [tail](#loop-transformations). With
`S` the product of the output dims after the lane axis, iteration `p` writes lane
`l` at `(p / S) * S * W + l * S + p % S`. Its loop nest runs `p` as two loop
variables, below and above `S`, so every position is a sum of loop indices,
and the kernel verifier requires exactly these `W` stores. The C stage
function's `[begin, end)`, `CpuStage::iterations` and the
[CPU threads](#cpu-threads) count iterations.

An explicit plan may unroll lanes on a C or LLVM stage whose compute is a
nonempty sum, mean, min, max or matmul, with or without a fused prologue or
epilogue: `stage.schedule = unroll_axis(stage, axis, lanes)`. Any count of 2
or more that divides the axis is legal, along one axis or several, up to 64
lanes a stage. Min and max seed each lane with its first term, as the scalar
schedule does. `Default` picks only 4 or 8 lanes along one axis of a sum or
mean, and gives a matmul an [output block](#cpu-matmul-selection), whose lanes
run along the flat output. Validation rejects lanes on assembly and on stages
without a matmul or reduction.

### Output lane measurements

On a Ryzen 7 7800X3D with clang 23.1.4 and the library's 16 threads, output
lanes ran these sums faster than one sum per output with C: a window sum of
a stored padded input, `x` [8,32,34,34] or [1,64,58,58] by `w` 3x3, 3.7 and
4.7 times; `sum(a * b, {2})` of [8,64,64,1] by [8,1,64,64] and of
[4,128,256,1] by [4,1,256,128], 3.0 and 5.7 times; and `sum(x * v, {0})` of
`x` [1024,4096] and `v` [1024,1], 8.5 times. On one thread they ran 2.7 to
9.7 times as fast with C and 2.5 to 9.2 times with LLVM, whose kernels always
run on the calling thread.

A lane reads its own factor at an index plus a constant. C renders that load
as `buf[(long long)x + c]`, so clang folds the constant into the address and
never forms an out-of-range pointer; LLVM IR indexes in 64 bits. With an
`int` add, the laned window sums of `x` [8,32,32,32] took 1.7 to 2.2 times as
long. Sums over a stored padded input gain more than a window sum over a pad
read in place: their lanes read neighboring positions with vector loads and
multiply them by one broadcast weight, where a window sum's lanes along
channels read their weights `C * kH * kW` floats apart and gather them.

## CPU loop nests

A stage loops over its flat output index, and a reduction loops over its step.
Reading through a `permute`, `reshape`, `slice`, `pad` or broadcast needs
coordinates, each a division and remainder of those indices. A division folds
where ranges allow: the parts of an index that are multiples of the divisor
make the quotient, and when the rest stays below the divisor, it is the
remainder, with no division at run time. A window built from `reshape`,
`expand` and `slice`, as in tinygrad's `_pool`, reads element
`kw * (W + 1) + ow` of `k + 1` copies of a padded row `W` long. Its column is
`kw + ow`, because `kw + ow < W`.

On the CPU (C, LLVM and assembly), a scalar stage runs one loop for each
stride its index math still divides the flat index or a sum's step by, so
every such coordinate is a loop index and every read a sum of loop indices.
Axes the stage only reads together stay one loop: a contiguous elementwise
stage keeps one, a `[B,S,N]` stage reading an `[N]` bias runs `[B*S][N]`, and
splitting heads, `[B,S,H*D]` to `[B,H,S,D]`, runs one loop per axis. A
`permute` undone by a later one cancels, so the round trip reads the flat
index. A convolution that sums such a window in place runs a loop for each
output coordinate and one each for the channel, kernel row and kernel column.
Where a `reshape` cuts a coordinate at a size that does not divide it, as
reshaping a `[4,6]` transpose to `[6,4]` cuts the 6 at 4, that coordinate
still divides.
A min or max starts from its first element and runs its other steps as one
loop from 1, so any coordinate of its step still divides. A stage in
[output lanes](#cpu-output-lanes) or an output block loops over its
iterations as two loop variables, the part outside the lane axis and the part
inside it, so every lane's position is a sum of loop indices. CUDA maps the
flat loop to threads and runs each reduction's step as one loop, so
coordinates of the step still divide there. WebGPU nests its loops as the CPU
backends do: an invocation runs one iteration of the stage's nest, with its
loop indices the digits of the invocation's index.

The stage's C function still runs any `[begin, end)` of its iterations: each
loop runs only the blocks of its parent's block that meet the range. Index math
is integer only, so results keep their bits.

## CPU scatters

In every mode, an unfused, nonempty `scatter` or `scatter_add` stage on C,
LLVM or assembly, including the table gradient of `gather`, gets the
`CpuScatter` schedule (`cpu_scatter`). The scalar form computes each table
element on its own and compares every id with that element's row, so an
embedding gradient with V rows of width D and N ids costs V * D * N steps.
`CpuScatter` iterates over the table's slices along the axes before the
scatter axis, so an axis-0 scatter has one slice and one iteration. Each
iteration copies its slice of the table, then visits the id positions in
ascending order. Each position checks its id as `gather` does, then rewrites
every element of the named row with `element + value` (or `value` for
`scatter`). An id that names no row writes row 0's own bits back. Every
element therefore starts from the table's bits and gets the same updates in
the same order as in the scalar form, so the results match bit for bit, NaN
payloads and `-0` included. The work is V * D + N * D.

On an Intel Core i7-12700 with GCC 13.3 for C and clang 18.1 for LLVM, the
gradient of `sum(gather(table, ids) * scale)` for an `[8000, 64]` table and
1024 ids went from 224 ms to 0.088 ms on C and from 248 ms to 0.064 ms on
LLVM, on one thread. A loop that zeroes the table and adds each row takes 0.050
ms. With 20 threads the scalar C form took 23.8 ms. Other shapes and the
method are in
[`benchmarks/studies/2026-11-10-embedding-backward.md`](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-10-embedding-backward.md).

An iteration reads and rewrites only its own slice of the stage's output. The
IR verifier checks this. The loop that copies the slice writes elements
o * A + k * B of iteration o, for k below the slice's size, and must cover the
output once: a slice has B = 1, and a [CUDA walk](#cuda-walks)'s column of
rows has A = 1. An access after that loop must be o * A plus a multiple of B
no larger than the last k times B, and the stage may have no Local loops, so
one thread copies and rewrites each iteration's elements. The C runtime can
therefore split iterations across [threads](#cpu-threads). An axis-0 scatter still runs on one thread, because
it has one slice. A scatter of a few rows into a large table copies the table
on one thread, where the scalar form split its work across threads, unless
the table is a resident state, whose scatter runs [in place](#in-place-scatters). CUDA
runs a [CUDA scatter](#cuda-scatters) instead. WebGPU keeps the scalar form,
one thread per table element. Both reject `CpuScatter`. Forcing `Scalar` on a
C, LLVM or assembly plan gives the per-element form back.

## CUDA scatters

`CudaScatter` (`cuda_scatter`) is rendered from the stage plan, like a row
group, and its linearized stage stays the scalar per-element program.

**Layout.** A table row is an index of the axes up to and including the
scatter axis; its width is the product of the axes after it. Each row splits
into chunks of at most 512 columns, as evenly as 32 lanes allow. A row of 64
takes one warp holding 2 columns a lane, and a row of 768 takes two warps
holding 12. One warp runs each chunk, eight warps to a 256-thread block.

**Each warp:**
1. Lane `l` loads the chunk's columns `l`, `l + 32`, ... from the table into
   registers, so neighboring lanes read and write neighboring addresses.
2. The warp takes the ids 32 at a time. Each lane compares one id with the
   row, as the scalar form does, and `__ballot_sync` gathers the matches.
3. It applies the matching positions in ascending order. Each lane updates
   its own columns with `__fadd_rn(element, value)` (or `value` for
   `scatter`).
4. It stores the chunk.

Each element therefore gets the scalar form's updates in its order, and the
results match it, and the CPU scatters, bit for bit. A position that names
another row never changed the element anyway.

**Cost.** For V rows of width D, N ids and C chunks a row, the warps make
V * C * N / 32 compare steps and read and write V * D + N * D elements. The
scalar form made V * D * N compares, one thread per element.

**Selection rule.** In every mode, an unfused, nonempty CUDA `scatter` or
`scatter_add` stage, including the table gradient of `gather`, that the
[walk](#cuda-walks) does not take, takes `CudaScatter` when its rows are at
least 8 wide, or 2 to 7 wide with width x ids of at least 256. Other scatters keep the scalar stage, with the reason
`scalar scatter: rows below the CUDA scatter threshold`. On a row of one
element, a warp compares as many ids as the per-element threads, and its copy
is less coalesced.

**Checks.** The runtime's launch check counts the warps from the plan, so a
CUDA scatter launch needs its plan. CPU backends and WebGPU reject
`CudaScatter`; WebGPU keeps the scalar form. An explicit plan may force
`CudaScatter` on any scatter.

**Why the renderer writes it.** The IR has no instruction for the warp vote
of step 2, and none for a branch on a value. A kernel without the vote does
not keep up. On an RTX 5070, the fastest kernel that IR instructions can
describe took more than twice the ballot kernel's time on 9 of the 29
measured shapes that the selection rule picks. A `[256, 4096]` table with
1024 ids took 9.7 us with the vote and 117 us as the
[CPU scatter](#cpu-scatters)'s walk, with one thread for each 64 rows of a
column. With a conditional region added, the worst shape still took 8.3 times
the ballot kernel's time. A vote instruction would serve this one stage, so the kernel
stays in the renderer, and the IR verifier checks the scalar program, not the
kernel that runs. The candidate kernels and every row are in
[`benchmarks/studies/2026-11-16-cuda-scatter-ir.md`](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-16-cuda-scatter-ir.md).
On tall tables of narrow rows the CPU scatter's walk does beat the vote, and
those take the [CUDA walk](#cuda-walks).

**Measurements.** On an RTX 3060 Ti (CUDA 12.9):

- **Embedding gradients.** For `sum(gather(table, ids) * scale)` with a
  `[50257, 768]` table and 1024 ids, GPU time went from 118.3 ms to 0.419 ms;
  with `[8000, 64]` and 1024 ids, from 1.057 ms to 0.030 ms. Both include the
  product's own launch.
- **Single id.** With one id, the 50257-row scatter stage takes 0.36 ms,
  about the time the per-element form takes to write the table.
- **Sweep.** Over 2^20-element tables with widths 1 to 262144 and 16 to 1024
  heavily repeated ids, every selected shape ran in 0.77x the scalar stage's
  time or less. The shapes left scalar would have run up to 5.6x slower.
  Four rows of 262144, with every id naming row 0, take 2.56 ms with 1024 ids,
  against 10.1 ms for the scalar stage.

The method and every row are in
[`benchmarks/studies/2026-11-10-embedding-backward.md`](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-10-embedding-backward.md).

## CUDA walks

`CudaWalk` (`cuda_walk`) is the [CPU scatter](#cpu-scatters)'s walk over id
positions on CUDA, emitted from its linearized stage like any scalar stage. It
sees the table as S slices of R rows of D elements: R along the scatter axis,
S the product of the axes before it, D of the axes after it. The ballot kernel
spends a warp on each row of each slice and compares every id there, so a
table of many narrow rows costs it S * R * N / 32 compare steps for N ids,
with most of each warp's lanes idle. The scalar stage compares every id at
every element.

**Layout.** The stage's one loop runs G * D threads, G the largest divisor of
R that keeps them at most 4,096. Thread q takes column q % D of the R / G rows
r, r + G, r + 2G, ..., with r = q / D, in every slice, so its elements are
q + k * G * D and neighboring threads touch neighboring addresses.

**Each thread:**
1. Copies its elements from the table.
2. Visits the id positions in ascending order. Each position takes the row
   that an id in range truncates to, as `gather` does, and picks row k of
   the thread: that row when it is one of the thread's, else the thread's
   first row. In each slice it rewrites that row's element with
   `element + value` (or `value` for `scatter`) when the id names the row
   exactly, and writes its own bits back otherwise.

Each element therefore gets the scalar form's updates in its order, and the
results match it, the ballot kernel and the CPU scatters bit for bit. A thread
pays for every id position whatever its rows, so the walk wins only where a
table has enough rows to cost the other two more.

**Checks.** The IR verifier proves that each thread reads and rewrites only
the elements it copied, with the [CPU scatter's rule](#cpu-scatters): a
thread's column has A = 1 and B = G * D, slices included, since a slice is
R / G multiples of B. The runtime's launch check counts the threads from the
plan. CPU backends and WebGPU reject `CudaWalk`.

**Selection rule.** In every mode, an unfused, nonempty CUDA `scatter` or
`scatter_add` takes `CudaWalk`, with the reason `CUDA walk by id position`,
when all of these hold:

- its table has one slice (every axis before the scatter axis has size 1), or
  2 to 128;
- its rows are a width the sweep timed, and its id count lies within the
  timed ones: for one slice, widths 1 to 8, 12 and 16 and 4 to 4,096 ids; for
  more slices, widths 1, 2, 4, 8 and 16 and 16 to 1,024 ids;
- it has at least the rows the table below gives for its width and id count.
  An id count between two timed ones takes the larger of their two entries;
- at most 2^23 elements;
- at least 1,733 threads, so a row count with no divisor near 4,096 / D stays
  on the other kernels.

| Slices | Width | Rows at each timed id count |
|---|---|---|
| 1 | | ids 4, 8, 16, 64, 256, 1,024, 2,048, 4,096 |
| 1 | 1 | -, 524288, 262144, 128256, 128256, 128256, 128256, 128256 |
| 1 | 2 | -, 262144, 262144, 50257, 128256, 128256, 128256, 128256 |
| 1 | 3 | -, 1048576, 65536, 65536, 128256, 128256, 128256, 128256 |
| 1 | 4 | -, 128256, 65536, 65536, 128256, 128256, 128256, 128256 |
| 1 | 5 | -, -, 65536, 128256, 128256, 128256, 128256, 128256 |
| 1 | 6 | -, 524288, 32000, 128256, 131072, 128256, 128256, 128256 |
| 1 | 7 | -, 131072, 32000, 128256, 131072, 128256, 128256, 128256 |
| 1 | 8 | 8192, 16384, 32000, 128256, 131072, 128256, 128256, 128256 |
| 1 | 12 | 32000, 65536, 128256, 262144, 262144, 128256, 128256, 128256 |
| 1 | 16 | 262144, 262144, 262144, 524288, 262144, 128256, 128256, 128256 |
| 2 to 128 | | ids 16, 256, 1,024 |
| 2 to 128 | 1 | 262144, 32000, 32000 |
| 2 to 128 | 2 | 65536, 65536, 65536 |
| 2 to 128 | 4 | 65536, 262144, 65536 |
| 2 to 128 | 8 | 16384, 262144, 65536 |
| 2 to 128 | 16 | 65536, 262144, 65536 |

A dash is no row count. Each entry is the fewest timed rows from which the
walk ran under 0.9 of today's kernel on every timed table of that width and
id count with at least 1,733 threads, in each of two passes on an RTX 3060 Ti
(CUDA 12.9, driver 575) and on an RTX 5070 (driver 595). The sweep timed 1,270
shapes: tables of 8,192 rows up to 2^23 elements along the first axis, and of
2 to 128 slices of 1,024 rows and up along the second, plus vocabulary-sized
row counts. The walk won on 534 of them on both GPUs; the rule takes 490 and
no shape that did not win. On those it took 0.01 to 0.87 of today's kernel's
time on the RTX 3060 Ti (median 0.34) and 0.01 to 0.90 on the RTX 5070
(median 0.48). `[8388608, 1]` with 64 ids took 0.09 and 0.10 of the scalar
stage's time, and `[8, 50257]` along its second axis with 256 ids 0.40 and
0.69. 184 shapes won on the RTX 3060 Ti alone and none on the RTX 5070 alone;
they keep today's kernel. Between timed row counts, id counts and slice
counts, and above a width's largest timed row count up to 2^23 elements, the
rule assumes the walk keeps winning; the sweep timed only the shapes in its
list. The method, every row and the script that derives the
table are in
[`benchmarks/studies/2026-11-19-cuda-walk-rule.md`](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-19-cuda-walk-rule.md).
The walk loses on short tables, where its threads
each visit every id position for little work: 5.6 and 4.6 times the scalar
stage on `[8192, 1]` with 4,096 ids on the RTX 3060 Ti and RTX 5070, and up to
18 and 106 times today's kernel on 128 slices of 1,024 rows. A prime row count leaves one thread per column, as on
`[131071, 1]`.

**Selects.** In a loop of a stage's body, the C and CUDA renderers write an
ADD, SUB, MUL or DIV that only the next instruction reads, as an arm of a
`WHERE` whose other arm is one of its operands, inside that arm:
`match ? __fadd_rn(element, value) : element`. `nvcc` then loads the walk's
value only where the id names the thread's row. Every other value is its own
statement. On `[524288, 8]` with 1,024 ids the walk took 0.55 of its time with
the sum as a statement on an RTX 3060 Ti and 0.68 on an RTX 5070. A select
outside the loops of a stage's body stays as it was: written for every such select,
the rewrite made relu's gradient 1.34 times slower on the RTX 5070, where
`nvcc` loaded the gradient only after the input had arrived and been
compared, two dependent memory round trips instead of one, in a kernel whose
working set sat in L2. Over 16 kernels with selects, chosen before timing, on
C, LLVM and CUDA, on both GPUs (GCC 13.3 and 15.2), every kernel has main's
text or text that moved no further than the timing's noise bound, except that
walk, which got faster, and every output kept its bits. The change
rewrites 27 of the 1,865 graphs of the shared numeric, schedule and PyTorch
cases, forward and gradients; each still gives main's bits on C, CUDA and
Nerve. LLVM's text does not change: its `select` takes values, not
expressions. The kernels and every row are in
[`benchmarks/studies/2026-11-19-where-select.md`](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-19-where-select.md).

The method and every row are in
[`benchmarks/studies/2026-11-18-cuda-scatter-narrow.md`](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-18-cuda-scatter-narrow.md).

## In-place scatters

`ScatterInPlace` (`scatter_in_place`) is the schedule of a scatter whose
destination already holds its table. No rule of `Default` or `Baseline` picks
it. A resident `jit()` function gives it to the stage that scatters into a
tensor it [updates in place](api.md#states-updated-in-place), with the reason
`in-place scatter of a resident state`, after planning and after the
[compile search](#searching-every-compile). The stage's plan binds its ids,
its values and its destination, and no table. It is emitted from its
linearized stage on C, CUDA and WebGPU, and Nerve runs the CUDA stage.

**Each iteration** visits the id positions in ascending order. Each position
takes the row that an id in range truncates to, as `gather` does, and
rewrites that row's elements with `element + value` (or `value` for
`scatter`) when the id names the row exactly, and with their own bits
otherwise, so an id that names no row rewrites row 0's bits. It copies
nothing. Every element gets the scalar form's updates in its order, starting
from the bits the tensor held, so the results match the copying scatters bit
for bit.

**Layout.** The stage sees the table as S slices of R rows of D elements, as
the [walk](#cuda-walks) does.

- On C an iteration owns one slice, as a [CPU scatter](#cpu-scatters)'s does,
  and an inner loop rewrites a named row's D elements. Slices may run on
  different [threads](#cpu-threads).
- On CUDA and WebGPU a thread owns one column of one slice's rows: S * D
  threads, each of which visits every id position once. No two threads share
  an element, so repeated ids keep their order without a conflict. The ballot
  kernel holds a row's chunk in registers, which is the copy this stage
  avoids, and a walk thread's rows in every slice would make it visit each
  position S times.

For N ids the stage updates N * S * D elements. The copying scatters also
write the table's S * R * D.

**Selection rule.** A C or WebGPU program, and a CUDA or Nerve program whose
function sets `in_place_states`, makes a scatter in place when the scatter is the
new value of a float32 state tensor it owns, nothing that runs after the
stage reads the old value, neither value is a result, the scatter's values
and ids are not the tensor itself, and N is 1 to R. With more id positions
than rows an iteration would take more steps than the copy moves elements in
its column, so those scatters keep the copy
([the rule in the API's terms](api.md#states-updated-in-place)).

**Checks.** The IR verifier proves that an iteration reads and rewrites only
its own elements. The stage's descriptor gives a stride for each of its loops
and the stride between one iteration's elements; together they must cover the
destination once, and every load and store of the destination must be the
iteration's first element plus a multiple of that last stride, within its
count. The stage may store nothing else and takes no Local loops, and on
WebGPU no workgroup tile, which would hold what a buffer held when the
workgroup began. `validate_plan` accepts the schedule only on C, CUDA and
WGSL, as its plan's one stage, for an unfused scatter of at least one id into
a float32 ARRAY that the plan binds no buffer for. `validate_program`
requires the stage to name the external value it updates, no later stage to
read that value, and neither it nor the stage's output to be a result. Each
executor requires the two to be a state swap and gives them one buffer.

**Measurements.** On a Ryzen 7 7800X3D and an RTX 5070 (clang 21.1.8 as the
JIT compiler), a resident step writes one row into each of 16 caches of
`[8, 4096, 128]`, 16.8 MB each. Without the attention its output only reads
the written rows back; with it each pair of caches is a layer's keys and
values, which an attention of one query row reads whole. Medians of 50 calls
after 5 warm-ups, with the copy and in place:

| Device | Scatters only | With the attention | Memory held |
|---|---|---|---|
| CPU | 12.42 to 0.013 ms | 21.5 to 9.6 ms | 807 to 551 MB of host memory at its peak |
| CUDA | 0.926 to 0.077 ms | 2.09 to 2.29 ms | 676 to 420 MiB of GPU memory |
| Nerve | 0.903 to 0.049 ms | 2.06 to 2.26 ms | 677 to 421 MiB |
| WebGPU | 1.856 to 0.162 ms | 3.29 to 2.57 ms | 530 to 274 MiB |

In place, each device holds 256 MiB less, the 16 second buffers. The step
with the attention got slower on CUDA and Nerve: its 16 scatters went from
0.605 to 0.061 ms, and the 8 matmuls of the attention's weights with the
value cache from 0.827 to 1.567 ms. Each of that matmul's threads adds 4,096
terms in order, one load after the other, and the copy had left the cache in
the GPU's own cache just before. A decode of SmolLM2-360M's shape at context
512, whose 64 caches hold 0.66 MB each, shows the same on a whole model:

| Device | Tokens per second with the copy | In place |
|---|---|---|
| CPU | 52.5 | 59.9 |
| CUDA | 347 | 312 |
| Nerve | 342 | 307 |
| WebGPU | 200 | 193 |

On CUDA its 64 scatters take 0.277 ms a token either way, about a launch
each, and its value matmuls go from 0.400 to 0.795 ms. So CUDA and Nerve keep
the copy unless `in_place_states` asks, and C and WebGPU update in place:
WebGPU's copy is two copies, one in the stage and one after the run, and its
decode stayed within the noise of its runs, whose workload without state
moved from 129 to 120 tokens per second. The decode rows are one pass: the
machine was busy during the second. The method and every row are in
[`benchmarks/studies/2026-11-25-inplace-state-scatter.md`](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-25-inplace-state-scatter.md).

## CPU threads

A C kernel runs its stages in order, and a stage with enough work splits its
iterations across threads ([API](api.md#cpu-threads)). An iteration writes one
output, one per lane of a stage in [output lanes](#cpu-output-lanes), the
outputs a tail leaves over, or one slice of a [CPU scatter](#cpu-scatters). Each range calls the
stage's generated function with its own `begin` and `end`. Plans, schedules
and each output's arithmetic do not change, so every schedule keeps its bits.
LLVM and assembly kernels run whole on the calling thread.

`CpuStage::work` estimates a stage's scalar instructions. It counts each
instruction of one iteration once per trip of its inner loops and multiplies by
`CpuStage::iterations`. With `T = cpu_threads()`, `src/runtime/cpu_pool.cpp`
computes, rounding down,

```text
ranges  = min(iterations, 8 * T, work / 20000)
threads = min(T, ranges)
```

and cuts the stage into that many equal contiguous ranges. With fewer than two
threads the stage runs whole on the caller. The caller and the woken workers claim ranges in
order from a shared counter, so a thread on a slower core claims fewer of
them. A woken worker joins the stage only while it is open. The caller closes
it once every range is claimed, then waits only for workers that joined, so a
worker that wakes late, from a deep idle state or behind another process,
delays nothing. One stage at a time uses the workers. A stage that finds them
busy runs whole on its own thread.

### Measurements

These ran on 2026-11-07 on an Intel Core i7-12700 (8 performance cores with
two threads each, 4 efficiency cores) under Linux 6.8 with the `powersave`
governor, GCC 13.3 and a Release build. A sampler of `/proc/stat` recorded
under 0.3 CPUs of other load during each run unless noted.

One stage of one output per thread, forced to split, measures what a split
costs. Medians of 7 x 20000 back-to-back runs, and of 400 runs that each
followed 2 ms of idle:

| Threads | Back to back (us) | After 2 ms idle (us) |
|---:|---:|---:|
| 1 | 0.11 | 1.8 |
| 2 | 0.32 | 3.5 |
| 4 | 0.70 | 6.8 |
| 8 | 2.57 | 15.5 |
| 12 | 5.02 | 24.7 |
| 16 | 7.05 | 30.9 |
| 20 | 10.19 | 44.7 |

The idle cores reach C6, whose exit latency this machine reports as 220 us.
Before the caller stopped waiting for workers that had not joined, a split
after idle cost 117 to 176 us at any thread count.

One unit of `work` took 0.03 ns (a blocked matmul) to 0.3 ns (`expf`) on one
thread, about 0.1 ns typically, so a 20000-unit range is a few microseconds.
The threshold comes from timing real stages at 20 threads against one, back to
back (median of 200 runs) and after 2 ms of idle (median of 40):

| Stage | Work | 1 thread (us) | 20 threads (us) | After idle, 1 / 20 threads (us) |
|---|---:|---:|---:|---:|
| exp, 16384 outputs | 8.2e4 | 24.1 | 23.7 | 85.3 / 139.6 |
| exp, 65536 outputs | 3.3e5 | 98.7 | 30.1 | 516.5 / 231.0 |
| exp, 262144 outputs | 1.3e6 | 387.2 | 61.0 | 1245.6 / 366.9 |
| 32x32 matmul | 3.7e5 | 33.8 | 9.9 | 77.5 / 82.5 |
| 64x64 matmul | 2.9e6 | 116.5 | 19.5 | 562.9 / 181.1 |

With a threshold of 100000, large stages split less, and the 262144-element
exp took 87.7 us instead of 61.0. With 5000, the smallest stages split too. A
24x24 matmul then took 23.2 us on 20 threads against 10.5 on one, and a 16x16
matmul after idle took 27.2 us against 14.0. Small stages are noisy on this processor. The
same unsplit 4096-element exp measured 6.2 us in one run and 19.6 in another,
so differences under 2x at that size are noise. One thread after idle is also
slower, probably because the `powersave` governor starts the core at a low
clock; the clock was not sampled in that run.

With clang compiling C at `-march=native`, the cut was timed again on
2026-11-22 on a Ryzen 7 7800X3D at 16 threads, against 5,000 to 100,000
units. A unit now costs 0.34 ns in `exp` and 0.003 to 0.009 ns in a matmul,
which vectorizes 16 lanes per instruction, so 20,000 splits the 32^3 to 64^3
matmuls, which then lose about 10 us each, while a higher cut leaves
mid-sized `exp` stages whole, which lose more. Summed over the stages, each
stage's time above its best cut was 52.9 us back to back and 65.4 us after
idle at 20,000, the least or within 0.5 us of the least of the six cuts, so the
cut stays
([benchmark](https://github.com/KrispWaffle/intellect/tree/bench-archive-2026-11/benchmarks/2026-11-22-clang-defaults/threads-cut)).

Eight ranges per thread let threads on fast cores claim more. In two
interleaved rounds, while another process held one logical processor, one
range per thread gave a 256 Baseline matmul 12.2 GFLOP/s on 12 threads, and
eight ranges gave 19.2 and 19.3. At 20 threads, eight ranges also beat one:
20.4 to 20.5 against 15.8 to 16.2 GFLOP/s for 256 Baseline, 33.5 to 33.8
against 28.6 for 256 Default, and 16.4 to 16.6 against 14.1 to 14.2 for 512
Baseline. Two and four ranges per thread fell in between.

A rule that woke one thread per 160000 units of work, with eight ranges each,
was slower on the transformer below. It took 8.88 ms per large training step
instead of 7.66, and 0.712 ms per default-size step instead of 0.667.

`cpu_threads()` defaults to the CPUs the process may run on, all 20 here.
One thread per physical core, 12 here, was not faster. With 6 s of idle before
each run and the order rotated over three rounds, the medians were, in GFLOP/s:

| Matmul | 8 threads | 12 | 16 | 20 |
|---|---:|---:|---:|---:|
| 256 Baseline | 27.35 | 28.24 | 28.20 | 28.78 |
| 256 Default | 41.02 | 48.48 | 50.10 | 48.84 |
| 512 Baseline | 19.03 | 20.01 | 21.56 | 22.57 |

Run back to back without the idle gaps, the same counts made 16 and 20 threads
look up to 28% slower than 12 for 256 Default, because they ran last.

Split across 20 threads, the 256 Baseline matmul runs 7.2 times as fast as on
one, not 12 or 20 times. Pinning the threads with `taskset` shows why, in
GFLOP/s:

| Threads pinned to | 256 Baseline | 256 Default |
|---|---:|---:|
| One performance core | 3.89 | 5.60 |
| Both threads of one performance core | 3.60 | 5.77 |
| One efficiency core | 1.97 | 3.39 |
| Four efficiency cores | 3.43 | 11.28 |
| Eight performance cores, one thread each | 28.48 | 41.08 |
| Eight performance cores, both threads each | 27.28 | 40.91 |
| One thread per physical core | 27.76 | 49.14 |
| Every logical processor | 28.82 | 48.93 |

A second thread on a performance core adds nothing to either loop, and the
efficiency cores add nothing to Baseline. All four together are slower than
one performance core. The clocks in `scaling_cur_freq` put one busy performance
core at 4.7 to 4.85 GHz and every performance core at 4.35 to 4.5 GHz with all
20 threads busy, and the efficiency cores at 3.4 GHz. So the split Baseline
matmul runs about as fast as eight performance cores at the lower all-core
clock, and 8 x 0.92 x 3.89 = 28.6 GFLOP/s. Default's blocked loop gains about 8
GFLOP/s from the efficiency cores. Hardware counters are not readable on this
machine (`perf_event_paranoid` is 4), so which core resource two threads
share was not measured.

`examples/training/transformer.cpp` on the CPU, timed in the example's own progress output
over 400 training steps, so compilation is excluded. Each entry is the median
of three runs, alternating with the binary built before CPU threads:

| Model | Training step before (ms) | After (ms) |
|---|---:|---:|
| Default (context 16, width 32, 2 heads) | 0.806 (0.799-0.808) | 0.667 (0.662-0.692) |
| Context 64, width 128, 4 heads | 43.52 (43.51-43.54) | 7.66 (7.64-7.69) |

`--inspect` times ten `Kernel::run` calls after one warm-up. For the larger
model, medians of five runs fell from 15.47 to 3.62 ms for the loss and from
15.42 to 6.90 ms for the prediction, whose runs ranged from 3.58 to 8.49 ms.
At the default size those ten calls take about 0.3 ms, and the same binary's
median moved by 2x between sessions, so they show no measurable difference.

## JIT loading

On Linux x86-64 the CPU JIT compiles each source to an object and loads the
objects in memory ([loading modules](api.md#loading-modules)), so a miss runs
no linker and a JitKernel's entry compiles at the same time as its kernel.
Measured on 2026-11-19 on a Ryzen 7 7800X3D with GCC 15.2 and clang 21.1.8,
Release builds, medians of 20 samples
([benchmark](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-19-jit-in-memory.md)):

| Miss | GCC before | GCC after | clang before | clang after |
|---|---:|---:|---:|---:|
| first `jit()` call, layer norm then log-softmax | 66.7 ms | 58.0 ms | 131.7 ms | 109.4 ms |
| `JitKernel::compile` of a transformer's logits | 710 ms | 645 ms | 852 ms | 786 ms |
| `Adam::compile` of its training step | 2285 ms | 2282 ms | 3532 ms | 3506 ms |

The link costs 17 to 28 ms, and a JitKernel's entry, one function per stage,
59 ms more for the transformer with GCC. A large program saves only the link,
which is within the run-to-run variation of a 2 s GCC compile. Hits take the
same time as before, within 0.25 ms: 0.6 to 0.9 ms for the first call and
about 45 ms for the training step, most of it outside the module. Loading the
training step's 470 KB object in memory takes 0.45 ms.

Since then clang is the only JIT compiler, and the JIT compiles a large C
kernel or program as several files at once
([loading modules](api.md#loading-modules)). Measured on 2026-11-22 on the same
machine, main with GCC 15.2 and clang 21.1.8 against the change, which also
compiles C with `-march=native -fno-unroll-loops`; medians of 20 samples
([benchmark](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-clang-compile-time.md)):

| Miss | GCC, one file | clang, one file | clang, split |
|---|---:|---:|---:|
| first `jit()` call, layer norm then log-softmax | 53.6 ms | 77.6 ms | 43.0 ms |
| `JitKernel::compile` of a transformer's logits | 648 ms | 821 ms | 140 ms |
| `Adam::compile` of its training step | 2315 ms | 3532 ms | 683 ms |

Hits take what they took before, within 0.4 ms.

## CUDA reduction launch selection

Under `Default`, the CUDA reduction rules of
[the default recipe](#the-default-recipe) give each reduction one of four
launches. `Baseline` keeps one thread per output
in 256-thread blocks.

| Reduction | Launch |
|---|---|
| Over trailing axes, unfused, 32 to 256 terms that 32 divides or a sum or mean of 16 terms over 8,192 or more outputs, an output count that 64 divides and at least 128 outputs per term | the [reduction tile](#explicit-cuda-reduction-schedules), `CUDA reduction tile`: 64 outputs to a block, chunks of 32 terms, or one chunk of 16, each output added in the scalar order |
| Any other reduction with a nonempty output and 32 or more terms, over trailing axes or with at most 1,024 outputs, except a sum or mean over other axes of fewer than 128 terms that the next row takes | a [tree](#cuda-tree-reductions): `reassociated tree sum` for a sum or mean, `exact tree min/max` for a min or max |
| Any other sum or mean with a nonempty output and domain, at most 4,096 outputs, and an output count that 32 divides | the scalar path in 32-thread blocks, `local(0,32)`; over other than trailing axes this takes sums of fewer than 128 terms from the tree, unless they evaluate a fused producer |
| Everything else | the scalar path in 256-thread blocks |

"Over trailing axes" means adjacent reduction axes followed only by
dimensions of 1. Empty outputs emit no launch, and empty domains keep the
scalar constant lowering.

A tree starts with 32 lanes per output. The lanes double while
`outputs * lanes * 2 <= cap` and `lanes * 16 <= terms`, up to 1024; at 1024
lanes, the blocks double up to 32 under the same two limits with
`lanes * blocks` in place of `lanes`. The cap is 65,536, and 32,768 for a sum
or mean of a stored input, no fused producer, over 64 or fewer outputs. A tree over other than trailing axes
with 256 or more outputs keeps 32 lanes. The sizes aim for about 64K threads
in flight, 32K for a sum over few outputs, with at least 8 terms per lane.

The 32-thread blocks are the [transformation](#loop-transformations)
`{Local, 0, 32}` on the stage's nest: the same scalar code, accumulation order
and mean division as the scalar path, fused epilogue included, with 32
neighboring outputs to a block. They keep `Baseline`'s bits. `Local` needs
whole blocks, hence the output count that 32 divides. A sum or mean that
evaluates a [fused producer](#reduction-prologues) keeps 256-thread blocks,
and so do min and max on the scalar path.

A sum of a product that stays on the scalar path over other than trailing
axes may take an [output block](#cuda-output-blocks) instead.

### Measurements behind the selection

The constants come from sums and maxima timed on an RTX 5070 (CUDA 12.8), two
passes, with every strict layout checked bit for bit and every tree within
`2 n u sum|x|` of the strict sum
([benchmarks/studies/2026-11-12-cuda-strict-sums.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-12-cuda-strict-sums.md),
whose programs compile only at `d0403cb`), and from the sweep of PR #185 on an
RTX 3060 Ti
([benchmarks/studies/2026-11-14-cuda-reductions.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-14-cuda-reductions.md)):

- `cuda_tree_min_terms`, 32. From 64 terms a tree over trailing axes took
  0.02 to 0.74 of the time of the layout `Default` had before, and at 32 and
  63 terms it ran within 3% of 32-thread blocks. A one-output sum of
  1,048,575 terms took 3.15 us as a tree.
- `cuda_sum_block_output_limit`, 4,096. From 1,024 to 4,096 outputs,
  32-thread blocks took 0.71 to 0.98 of 256-thread blocks' time; at 65,536
  outputs they lost on sums of 4 terms.
- `cuda_strided_narrow_tree_outputs`, 256. Over other than trailing axes, a
  32-lane tree, whose block of 256 threads holds 8 outputs so that its warps
  read neighboring addresses, took 0.45 to 0.65 of the wider tree's time from
  256 outputs.
- `cuda_strided_tree_output_limit`, 1,024. Past 1,024 outputs over other than
  trailing axes, the scalar path beat every tree.
- `cuda_strided_tree_min_terms`, 128. On the RTX 3060 Ti, 32-thread blocks
  took 0.60 to 1.00 of the 32-lane tree's time on sums over axis 0 of fewer
  than 128 terms. From 128 terms the two GPUs disagree, so those sums keep
  the tree. The [shape map](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-24-recipe-shape-map.md)
  timed it again, from 128 terms at 256 to 1,024 outputs: 16- or 32-thread
  blocks won most of those sums at 512 and 1,024 outputs on the RTX 3060 Ti,
  by up to 3.92, and lost all 27 on an RTX 5070, the faster of the two
  block sizes taking 1.08 to 7.2 times the tree's time.
- `cuda_few_output_tree_threads`, 32,768, for sums and means of a stored
  input over at most `cuda_tree_few_outputs`, 64, outputs. In the shape map the half cap ran
  all 20 such sums it changes faster on both GPUs, in 0.66 to 0.99 of the
  time on the RTX 3060 Ti and 0.56 to 0.99 on the RTX 5070. Above 64 outputs
  it ran an RTX 5070 sum up to 1.09 times slower, and min, max and sums of
  a fused producer were not timed.

The largest difference between a tree and the strict sum was 0.205 of the
bound `2 n u sum|x|`, and the 1,048,575-term sum differed by 1,423 ulps of
its result. Min and max were not measured in 32-thread blocks, nor were sums
that evaluate a fused producer, so those keep 256-thread blocks.

## Explicit CUDA reduction schedules

`reduction_tile(stage, outputs = 64, steps = 32)` writes a reduction's tile
as [transformations](#blocks-and-shared-tiles). `{Local, 0, outputs}` makes
`outputs` neighboring outputs the threads of a block, and `Share` runs the
terms in chunks of `steps`. Before a chunk the block's threads copy its tile,
`outputs` rows of `steps` terms of the operand, into shared memory, each
element once and a warp loading neighbors. After a barrier each thread adds
its own output's terms from the tile, and a second barrier ends the chunk.
Where `outputs` does not divide the output count, `{Pad, 0, outputs}` comes
first: the threads past the last output copy and add as the others, from the
operand's first row, and store nothing. `Default` selects the tile for the
long runs of short reductions that [launch selection](#cuda-reduction-launch-selection)
names; elsewhere it is an explicit choice and a
[seed of the schedule search](#moves).

```cpp
#include "intellect.hpp"
#include "backends/cuda/render.hpp"
#include <iostream>
#include <memory>
#include <utility>
#include <vector>

int main() {
    auto x = std::make_shared<Tensor>(std::vector<int>{65, 40}, std::vector<float>(65 * 40, 1.0f));
    auto generated = generate(sum(x, std::vector<int>{1}), {Backend::CUDA});
    auto &stage = generated.plan.stages.at(0);
    stage.schedule = reduction_tile(stage); // pad(0,64)+local(0,64)+share(2,32)
    stage.reason = "explicit reduction tile";
    auto code = generate_cuda(generated.plan, generated.kernel_name);
    generated.source = std::move(code.source);
    generated.launches = std::move(code.launches);
    std::cout << generated.source;
}
```

The stage launches `ceil(output count / outputs)` blocks of `outputs`
threads, each with `outputs * steps` floats of dynamic shared memory: 2
blocks of 64 threads and 8,192 bytes above. `generate_cuda` rejects a tile
past 48 KiB.

The tile takes an unfused REDUCE stage of any of the four kinds with a
nonempty output and domain, whose operand is stored and holds each output's
terms side by side: adjacent reduction axes followed only by dimensions of 1.
`reduction_tile` throws for any other stage, and `validate_plan` rejects a
shared chunk on a reduction over leading or middle axes, with a fused
epilogue or with a fused producer, as well as a reduction tile with two
padded axes. Its lanes may lie along or outside its padded axis, and as on a
[matmul tile](#blocks-and-shared-tiles) the renderer rejects lanes that step
both. For the scalar path in
32-thread blocks, set the stage's `transforms` to
`{{TransformKind::Local, 0, 32}}` instead, on any reduction whose output
count 32 divides.

Each output keeps one accumulator and adds its terms in ascending order,
chunk after chunk: no tree, shuffle or accumulation across threads. A sum
starts from +0 and a mean divides as the scalar stage does. A min or max
starts from its first term, read from the operand, as the scalar stage does;
the first chunk folds that term once more, which changes neither a NaN nor a
tie. So the tile keeps `Baseline`'s bits for all four kinds, a NaN's payload
and sign included.

Do not edit `launches` by hand. To execute, pass the regenerated
`GeneratedKernel` to `CudaJitKernel::compile`; the runtime requires the plan
of a stage with `Local` axes and checks the launch against its nest.
Empty-domain sums and means keep their scalar constant lowering. An empty
min/max reduction domain remains an error.

### The tile against a handwritten kernel

The tile of transformations replaced a handwritten kernel of a 32x32 tile,
which the CUDA renderer wrote as text. On an RTX 5070, over 119 reductions,
it took a median 0.92 of that kernel's time. Of blocks of 32 to 256 outputs
and chunks of 16 to 64 terms, 64 outputs by 32 terms had the fewest
reductions more than 3% slower than the kernel, 18, which set
`reduction_tile_outputs` and `reduction_tile_steps`. The programs, both
passes and their analysis are in
[benchmarks/studies/2026-11-13-cuda-reduction-tile.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-13-cuda-reduction-tile.md).

### The tile against the tree

The sweep of PR #185 timed the tile against the tree `Default` plans again on an RTX 3060
Ti (CUDA 12.9), with the same 119 reductions and checks, two passes that
agree within 15%. On the 85 reductions where `Default` planned a tree and the
tile applies, a rule's pick was more than 3% slower than the other on:

| Rule | RTX 3060 Ti: reductions, largest loss | RTX 5070: reductions, largest loss |
|---|---|---|
| always the tree | 28, 1.61 | 47, 3.58 |
| the tile for min and max only | 14, 1.50 | 35, 3.20 |
| the tile from 4,096 outputs that 64 divides | 14, 1.48 | 21, 3.01 |
| the tile where 64 divides the outputs, 32 divides the terms, the terms are at most 256 and the outputs at least 128 per term (`Default`, which now also tiles sums of 16 terms) | 8, 1.24 | 15, 3.01 |

The last rule moves 33 reductions to the tile, which runs them in 0.62 to
1.03 of the tree's time on the RTX 3060 Ti (median 0.86) and 0.28 to 1.00 on
the RTX 5070 (median 0.49). Its losses in the table are reductions it leaves
on the tree, where the GPUs disagree: on the RTX 3060 Ti the tile ran 1.16 to
1.30 times the tree's time on 65,536 sums of 63, 65 and 100 terms, whose last
chunk is short, and 1.14 on 65,537 sums of 64 terms, whose block is padded;
the RTX 5070 ran the same at 0.48 to 0.74. At 65,536 sums of 64 terms the
two tie on the RTX 3060 Ti, each reading the operand at about 390 GB/s of the
card's 448, and the tile gains on minima and maxima (0.62 to 0.97) and on
sums of 32 terms (0.67 to 0.91). The tile keeps `Baseline`'s bits, so a sum
it takes no longer reassociates. Times, both passes and the analysis are in
[benchmarks/studies/2026-11-14-cuda-reductions.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-14-cuda-reductions.md).

A sum or mean of 16 terms takes the tile as one chunk from 8,192 outputs.
Timed in one window beside the scalar path `Default` planned before, it ran
the six shapes from 8,192 to 262,144 outputs in 0.57 to 0.97 of that time on
an RTX 3060 Ti, 3.88 against 6.75 us at 32,768, and in 0.43 to 0.83 on an
RTX 5070. At 2,048 and 4,096 outputs it gained 8 and 13% on the RTX 3060 Ti
and tied on the RTX 5070, so those keep 32-thread blocks
([the shape map's recipe change](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-24-recipe-shape-map.md)).
Only sums were timed at that length.

## CUDA tree reductions

A CUDA reduction whose nest has [`Group` axes](#groups) is a tree: it spreads
each output's terms over 32 to 1024 lanes, folds them with warp shuffles, and
can split a wide output across up to 32 blocks. The
[CUDA guide](cuda.md#tree-reductions) has the groups, launch geometry and
numerics, and [launch selection](#cuda-reduction-launch-selection) the
automatic policy and its measurements. `Default` selects it for sums, means,
minima and maxima: a min or max keeps `Baseline`'s bits, and a sum or mean
reassociates. Request it
explicitly with `tree_reduction_schedule(threads, blocks)` from `compiler/schedule.hpp`:

```cpp
auto generated = generate(sum(x), {Backend::CUDA});
auto &stage = generated.plan.stages.at(0);
stage.schedule = tree_reduction_schedule(1024, 8); // group(1,32)+group(1,32)+group(1,8)
stage.reason = "explicit split tree sum";
auto code = generate_cuda(generated.plan, generated.kernel_name);
generated.source = std::move(code.source);
generated.launches = std::move(code.launches);
```

## Schedule search

`search_schedule` measures a kernel's plan against other schedules for its
stages and returns the fastest one it found. It searches
[loop transformations](#loop-transformations): a move gives one stage one
more transformation, and the search goes on from the fastest plans it has
measured, so it reaches plans several transformations deep that no list
names. It runs on the CPU (C and LLVM) and on CUDA, goes on while it gains,
takes an optional time budget, and stores what it selects on disk. What a selected plan may compute follows the
mode the kernel was planned under, which `GeneratedKernel::schedule` records:
a `Baseline` kernel keeps every bit, and a `Default` kernel may come back
with its sums and means added in another order, within the
[bound below](#search-checks-and-timing). `generate` sets the field; a
`GeneratedKernel` built by hand has `Baseline` there until it is set.

```cpp
GenerateOptions options{Backend::C};
options.schedule = ScheduleMode::Baseline;
GeneratedKernel requested = generate(matmul(a, b) + bias, options);

ScheduleSearchOptions search;
search.budget = std::chrono::seconds(20);
ScheduleSearch found = search_schedule(requested, Device::cpu(), search);

std::cout << pretty_print_plan(found.kernel.plan);
Kernel kernel = Kernel::compile(found.kernel);
```

The second argument is a `CompileOptions`: its device, native compiler and
CUDA context are the ones the trials use, so pass what the final
`Kernel::compile` gets. `options.graph` is
rejected. [examples/basics/schedule_search.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/basics/schedule_search.cpp)
runs a search on the CPU and needs no GPU:

```sh
intellect examples/basics/schedule_search.cpp
```

Add `--viz`, and the viewer lists every plan the search measured, batch by
batch, in the kernel's [schedule search](viz.md#schedule-search) step.

The search starts from the plan it is given. It keeps that plan's stages, the
fusion among them and the buffers, and changes only each stage's
`StageSchedule`. To search from fused stages and let sums and means reorder,
generate with `ScheduleMode::Default`; to keep every bit, generate with
`ScheduleMode::Baseline`, where every stage starts scalar.

### Moves

`schedule_moves(plan, stage, backend, sums)`, in
[compiler/moves.hpp](https://github.com/KrispWaffle/intellect/blob/main/src/compiler/moves.hpp),
lists the schedules one move away from a stage's own while the other stages
keep theirs. It needs no compiler or device. `sums` is a `SumOrder`, `Strict`
when omitted; the search passes `sum_order` of the requested kernel's mode and
backend. The stage's own schedule is not in the list, and no move repeats.

A matmul or a reduction with a nonempty output and domain moves through
transformations, on C, LLVM and CUDA. A **step** adds one to the stage's
schedule, whatever that schedule is:

| Step | Takes | Amounts, in the order tried | Backends |
|---|---|---|---|
| `Share` | the `Reduce` axis of a nest with `Local` axes and no chunks yet | chunks of 16, 32, 64 steps | CUDA: a matmul, or an unfused reduction over trailing axes |
| `Group` | the `Reduce` axis of a reduction of 2 or more steps | 8, 4, 16, 2, 32 partials | C and LLVM: one group, of a sum or mean. CUDA: 32, then a block's warps, then blocks ([groups](#groups)) |
| `Unroll` | positions of a `Loop` axis | 8, 4, 16, 2, 32 lanes, to 64 lanes a stage | C, LLVM, CUDA |
| `Local` | positions of a `Loop` axis | 32, 64, 16 threads, to 1024 a block | CUDA |

An `Unroll` or a `Local` takes positions of a `Loop` axis in one of two
places. The first is from where an output dimension starts in the axis, after
a `Split` there if that is inside it: `split(0,64)+unroll(0,4)` is 4 lanes
along the first axis of an `[M, 64]` output, each a row below the last. A nest with a [padded axis](#padded-axes)
has no such places, since its index is no longer the output's. The second is
the axis's own inner positions, as in lanes a block apart above a tile's
`Local` axis, unless the axis below already holds lanes (for a `Local`,
threads): 4 lanes above 8 lanes are 32 lanes, which is another amount of the
same step. `Split` and `Pad` change nothing a stage computes faster, so they
are no steps of their own: a `Split` comes with the `Unroll` or `Local` it
makes room for, and a `Local` of the whole untransformed output pads it first
where its amount does not divide, as in `pad(0,32)+local(0,32)` for 100
outputs.

A **seed** is a whole recipe, and a move only from the schedule without
transformations. A tile is several transformations that are slow or illegal
one at a time (a `Share` needs its `Local` axes, and a block without chunks
gains little), so a search that could only add one step would not get through
them:

| Stage | Seeds, in the order tried |
|---|---|
| Any | the schedule [the default recipe](#the-default-recipe) gives the stage |
| C or LLVM matmul | `unroll_flat` of 32, 16, 8 and 4 lanes |
| CUDA matmul | [`shared_tile`](#blocks-and-shared-tiles) of 4, 1, 2, 8, 3, 6, 5 and 7 lanes, where the output has at least 2 rows and 2 columns |
| CUDA reduction | [`reduction_tile`](#explicit-cuda-reduction-schedules) of 64x32, 64x64, 128x32 and 32x32 outputs by steps, on an unfused reduction over trailing axes; then `tree_reduction_schedule` of 32, 256 and 1024 threads, the last also over 8 and 32 blocks |

From a schedule with transformations two moves lead **back**: the schedule
without its last transformation, and without the `Split`s and `Pad`s then
left at its end; and the schedule without any.

The kinds that are [no transformation](#loop-transformations) keep simple
moves: a CUDA row group moves to its other thread counts (32, 64, 128, 256),
and an unfused scatter among the scalar stage and its lowerings: the
[CPU scatter](#cpu-scatters) off CUDA; on CUDA the
[ballot kernel](#cuda-scatters) and the [walk](#cuda-walks). An
elementwise stage, a gather, an [in-place scatter](#in-place-scatters) and a
stage with an empty output or domain have no move. The search times each
stage as a kernel with an output of its own, so a function searches a
scatter into a state as the copying scatter and makes it in place afterwards. Assembly lowers no transformation, so its stages have only the
scatter's move, and WGSL stages have none: a WGSL kernel comes back
unchanged.

Every move is a plan `validate_plan` accepts and the backend lowers.
`validate_plan` cannot tell whether a block has operand tiles to copy for a
shared chunk, nor whether they fit a block's 48 KiB of shared memory: the
stage's index arithmetic decides that when it is lowered. So a move with a
`Share` is lowered before it is listed: `pad(0,32)+local(0,32)+share(2,16)`
on a 15x15 matmul, whose blocks of the flat output have no tiles, is no move.

Under `SumOrder::Strict`, which a `Baseline` kernel gets, no move
reassociates: a `Group` of a sum or mean and the trees among the seeds are
left out, and a stage whose own schedule reassociates has no move, since any
other schedule would change its bits; `reassociates(stage)` tells which those
are. On CUDA a `Group` stays a move of a min or max, whose result it keeps. Under
`SumOrder::Reordered`, which a `Default` kernel gets on C, LLVM and CUDA, a
sum may be grouped, a tree may take another group, a row group another thread
count, and a stage whose schedule reassociates may go back to the scalar
order.

A budget can end a search before every move was tried, as it does for
kernels of many stages, so the list is in the order to try them. Seeds come first, because they are the recipes
with measurements behind them: the stage's own recipe, then each builder from
the arguments `Default` uses. Steps follow: `Share`, which completes a tile;
`Group`; `Unroll`, innermost dimension first; and `Local`, which without a
`Share` only reshapes blocks. Each step's amounts start with the ones the
recipe's rules pick. The two moves back come last; they pay off only when the
schedule they leave was a mistake.

### Search, checks and timing

The search is a beam search in rounds. A round visits the stages in order of
decreasing work (outputs times matmul K or reduction terms). For each stage
it moves every plan it has kept one move there, and measures the plans that
are new, four to a batch, together with the requested plan and the kept
ones. After each batch it keeps the `beam` fastest plans (2 by default), so
the next stage, and the next round, go on from them. A plan that was
measured and dropped lost to the plans kept then, and is not measured again.

The first round also starts each stage from the schedule without
transformations, where the seeds are. A `Default` kernel's recipe is one of
those seeds or near one, and the scalar stage between two recipes is rarely
fast enough to stay in the beam until the next round; so the 64x64 tile is
compared with the other tiles in round one, not by way of a scalar matmul.

A beam of 1 follows only the fastest plan. A wider beam also follows plans
that were slower so far, at the cost of more trials: with the default of 2,
a first step that is not the fastest can still lead to the plan that is.

The search has no limit on its rounds. It ends when:

- a round left the fastest plan less than 2% further ahead of the requested
  one than the round before, or had no new plan. So the search goes on only
  while each round gains, and a kernel that has a plan many steps away gets
  there a step a round. The rule is relative, like the selection's own 2%,
  so it means the same for a kernel of microseconds and one of seconds;
- a `budget`, when one is set, is spent. A search has none by default. A
  budget bounds the time spent compiling and measuring and is checked before
  each batch, each set of plans compiled at once (below) and each timing
  round, so a search overruns it by at most one of those: with the default
  compile jobs, one batch's compiles and their checks. The unfinished batch is dropped, the
  selection so far stands, and `complete` is false. A budget of 0 returns the
  requested kernel without compiling anything.

`ScheduleSearch::rounds` counts the rounds that measured a plan.

A trial's native compile (C and LLVM) may take `compile_timeout`, 10 s by
default, or the `options.native.compile_timeout` the search was given if that
is shorter, and each of its two compilers holds at most a quarter of the
`options.native.compile_memory_limit` the search was given, so a batch's four
plans compiled at once hold together what one kernel's compile may. The check
of a kernel of several stages with its stages' selections compiles alone and
holds the whole limit. A compile that runs longer or holds more is stopped and
its plan is rejected like one that fails to compile, and the search goes on
with the next plan. A compiler that catches SIGABRT, as GCC does, gets up to a
second more to report where it was.
With NVRTC 12.8 or later, a CUDA trial's NVRTC compile gets the same
`compile_timeout`, or the `options.cuda.compile_timeout` the search was given
if that is shorter, and its plan is rejected when NVRTC stops it. NVRTC checks
the time at points through its compile, so it stops up to seconds late, and a
compile that ends past the time before its next check stands. An older NVRTC
cannot stop a compile, and its trials have no compile timeout ([compile timeout](cuda.md#compile-once-run-repeatedly)).
Two bounds stay absent on CUDA. The driver compiles a trial's PTX to the GPU's
code when the search loads the module into its own context, which it must do to
time the plan, and that load cannot be stopped. And NVRTC and the driver run
inside the process, where no memory limit can stop them without stopping the
process. Neither came near the native bounds in a search of the MNIST step on
an RTX 5070: of 314 trials, NVRTC took at most 225 ms (median 20 ms) and the
driver's load at most 117 ms (median 8 ms) with its cache empty
([benchmarks/studies/2026-11-26-search-worth-it.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-26-search-worth-it.md)).

A batch's new native plans (C, LLVM and assembly) compile at once,
`compile_jobs` of them at a time (`ScheduleSearchOptions::compile_jobs`). Each
plan runs two compilers, its kernel's and its entry's. The default is a
quarter of the machine's hardware threads, from 1 to 4, so the compilers take
at most half the threads, and a machine of 16 or more compiles a whole batch
at once. Set it lower on a machine that builds or tests at the same time; for
the compile search, pass it to `set_compile_search`. The plans are then
checked and timed one at a time, as before. A plan's compile limits do not
depend on the job count, so the job count changes no plan's compile outcome,
and for the same timings the same plans are measured and selected and the same
record is stored, unless a `budget` ends the search. Only `compile_timeout`,
which counts wall time, can reject a plan sooner on a loaded machine, as it
already could. CUDA plans compile one at a time: `CudaJitKernel::compile`
holds its context's lock from NVRTC to the module load, and every plan of a
search shares one context. On an Intel Core i7-12700 (20 threads, so four
jobs), compiles took 75 to 81% of a first C search of the transformer
example's kernels and Adam step, with GCC 13.3 and with clang 18, and four
jobs cut that search from 78 s to 48 to 50 s. Its LLVM step, whose kernels
share most stages so that the JIT cache answers most trials within the run,
gained 1.5%
([benchmarks/studies/2026-11-22-search-compile-share.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-search-compile-share.md)).

Each new plan is rendered and compiled like any other kernel, then run twice
on the values the kernel's input tensors hold, into an output filled with a
different value each time. What it must compute depends on whether it adds a
sum in another order than the requested plan:

- A plan that keeps every sum's order is rejected when any output element
  differs from the requested kernel's in any bit (two NaNs compare equal).
  Every move of a `Baseline` kernel gives such a plan.
- A plan with a stage that adds a sum in another order than the requested
  one (other `Group` amounts, or a row group of other threads) is accepted
  when every element is within
  `2 n u` of the requested kernel's, relative to the larger of that element's
  magnitude and the largest finite magnitude in the requested output. n is the
  most terms such a stage adds (`reordered_terms`: a reduction's count, or a
  row group's columns) and u is 2^-24. That is the rounding bound of two
  orders of a sum of terms of one sign. A plan whose sums cancel can round
  further apart and is then rejected, which keeps the requested schedule.

Either way the two runs must give the same bits, which catches an element the
plan did not write: it holds another fill value in the second run. A plan that
fails to render, compile or launch is rejected too. A CUDA plan can fail to
launch although its block keeps to 1024 threads: how many threads a block of
the compiled function may have depends on its registers, which are known
only after compilation and module loading. So a block of 1024 threads with 64 lanes each, which a search five
rounds deep reaches on a 1024x1024 sum of products, is rejected and the search
goes on. Rejected plans are counted in
`ScheduleSearch::rejected` and never selected or moved on from. The requested
kernel must pass the same two runs, or the search throws.

A batch is timed in three rounds, each visiting the plans in rotated order. A
sample repeats a plan's run until it lasts about 2 ms, so a plan far slower
than the others runs once a sample, and a plan's time is the median of its
three samples. CPU plans are timed by the
clock around `Kernel::run_into`, on the current
[CPU thread count](#cpu-threads); CUDA plans by the GPU time of their launches
on device buffers (`CudaTimings::execution_ms`), without transfers. Device
buffers hold float32, so a CUDA kernel with an
[narrow input](operations.md#narrow-inputs) runs its plans on its
host inputs, as `run_into` does: each plan uploads them once, and each of its
two checked runs first fills the device output with that run's fill value.
Times are
compared only within a batch, which is why the requested and the kept plans
are timed again with each one. The fastest plan of the last measured batch is
then timed once more, in a batch of its own with the requested plan and seven
samples each, since it won among several noisy times. It is selected if it
took at most 98% of the requested plan's time there and each of its samples
was shorter than each of the requested plan's, and the requested kernel is
kept otherwise. Two plans of one speed give seven samples each that are all
shorter than all of the other's once in 3,432 batches; three samples would
give that once in 20.
`requested_ms` and `selected_ms` report those two times. A search that the
budget ends keeps its selection so far without that batch.

The second batch is what keeps noise out of the cache. Timed the same way,
seven copies of one compiled kernel on 16 threads gave the requested copy's
three samples a spread of up to 7.4%, and the fastest other copy came out 2%
faster in up to 41% of 100 batches, on a 13 us matmul. A second batch of the
two kept up to 6% of those, and adding the condition on every sample of three
kept none of the 600. Searched twice, the 104 stages of the transformer
example's two kernels still differed in one stage selected by noise (1.007
of the requested time over 20 batches) with three samples, which seven
samples make 170 times less likely
([aa_timing.cpp](https://github.com/KrispWaffle/intellect/blob/bench-archive-2026-11/benchmarks/2026-11-15-schedule-search-limits/aa_timing.cpp)).

Trials are hidden from `intellect inspect`, `profile` and `bench`; the kernel
compiled from the selection is captured as usual.

### Cached selections

A complete search stores its selection in `cache_directory`, by default
`schedules` beside the [JIT module cache](api.md#module-cache). The next
search for the same workload on the same device applies the record without
compiling or running anything and reports `cache_hit`. The key covers:

- the requested kernel's source, which holds every shape, constant, stage and
  requested schedule, its backend, and the sum order of its mode
- the search's `beam` and `compile_timeout`
- on the CPU, the processor's model (its brand string on x86; elsewhere only
  the architecture), the thread count, the compile memory limit, the native
  `compile_timeout` and the JIT compiler's path, size and modification time
- on CUDA, the device's name and `options.cuda.compile_timeout`
- the intellect version, and the search's own, raised when its moves or what
  its trials may hold change

Input values are not part of the key. A record is text: the line
`intellect-schedule-moves-2`, then one line per stage with the schedules the
search took that stage through, separated by ` > `. Each is written as the
schedule's kind, its row group threads and its transformations. The first is
the stage's requested schedule or the one without transformations, and each
after it is one move from the one before.

```text
intellect-schedule-moves-2
scalar 0 > scalar 0 unroll(0,32) > scalar 0 unroll(0,32)+split(0,16)+unroll(0,2)
scalar 0
```

A record is applied only if the search could have measured its plan: each
line must start at the stage's requested schedule, or at the schedule without
transformations where the search may restart it, and each schedule after that
must be one of `schedule_moves` of the one before, under the kernel's sum
order. So a record never selects a schedule `validate_plan` rejects, one with
a transformation or an amount no move makes, or a reordered sum for a
`Baseline` kernel, and it accepts a selection however many rounds the search
took. A record without the first line, one of the format before, a damaged
one and one that fails this check are searched again and replaced.
An unfinished search stores nothing. An empty `cache_directory` disables the
cache, and cache errors never fail a search.

The compile search also stores the outcome of checking a kernel of several
stages with its stages' selections (see
[searching every compile](#searching-every-compile)): the line
`intellect-schedule-check-1`, then `accepted` or `rejected`, keyed by the
kernel's key and the schedules of its stages. `rejected` means the kernel
compiled and its output was not accepted. A check whose kernel did not
compile, such as one that ran past `compile_timeout` on a busy machine,
stores nothing, so the next compile checks it again.

### Measured selections

On a Ryzen 7 7800X3D and an RTX 5070, 57 of 66 searches selected a plan one
or more moves from the requested one
([benchmarks/studies/2026-11-13-schedule-search-moves.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-13-schedule-search-moves.md),
whose `analysis-cpu.txt` and `analysis-cuda.txt` list every search). Some
selections are plans no builder writes: lanes along a matmul's rows and
columns at once, a convolution's lanes along two of its output axes, and a
tree of 64 threads. Found against the recipe of then, and timed again in
PR #185, they gave `Default` its two rows of lanes on C, 16 and 32 partial
sums on long rows, the reduction tile on long runs of short rows, and the
32x32 matmul tile.

Every search of a kernel of one or two stages ended on its own, in 0.07 to
6.8 s. A search's time grows with its kernel's stages, since each round
visits every stage and each trial compiles and times the whole kernel: the
transformer example's two single kernels on the CPU, of 49 and 55 stages,
took 209 to 368 s. Give such a search a `budget`. Under today's limits no
search took more than three rounds, and the 2% rule ended every one but a
perceptron loss's, which the budget stopped
([benchmarks/studies/2026-11-15-schedule-search-limits.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-15-schedule-search-limits.md)).

### Searching every compile

One switch makes every compile search its kernels, as tinygrad's `BEAM=N`
does. Set the environment variable `BEAM` to a beam width before the program
starts, or call `set_compile_search` with the options to search with:

```sh
BEAM=2 intellect examples/training/transformer.cpp
```

```cpp
ScheduleSearchOptions search;   // beam 2, no budget, the default cache
set_compile_search(search);     // std::nullopt switches it off again
```

`BEAM` gives a search with that beam and the other defaults; `BEAM=0`, an
empty value or none leaves the switch off, and any other value makes each
compile throw `std::invalid_argument`. A call to `set_compile_search` takes precedence over
`BEAM`, and `compile_search()` returns the setting in force. While it is on:

- `Kernel::compile` of an expression searches the kernel `generate` gives it
  and compiles the selection. A kernel of several stages is searched a stage
  at a time, as a program is (below), and the kernel with the stages'
  selections must then pass the same two poisoned runs against the requested
  kernel, or the requested kernel is compiled. The [cache](#cached-selections)
  keeps the outcome of that check, so a later compile runs neither kernel. The
  budget bounds the check too: a budget that ends it compiles the requested
  kernel.
- A `jit()` function searches when it traces for a call, with the placeholders
  of the trace holding that call's inputs, so the search checks and times its
  plans on real values, and `fn` sees those values instead of zeros. A
  function that runs as a program (C, LLVM, CUDA) searches each stage of the
  program; one that compiles a kernel per output (assembly) searches
  each kernel. `compile(shapes)` of a function that takes inputs does nothing
  while the switch is on, since there is no call to take values from; the
  first call traces and searches. A WebGPU function traces and compiles as it
  does with the switch off.
- `Optimizer::compile` and `nn::compile_resident` take no inputs, so they
  search when they compile, on the parameters, data and optimizer state they
  read then. They search programs on C, LLVM and CUDA.
- WebGPU kernels and programs are not searched: WGSL stages have no moves.
- Nerve kernels are not searched: trials are measured through the CUDA driver
  library. See [Nerve](nerve.md#limits).

A program's stage, or a stage of a kernel of several, is searched as a kernel
of its own, with the
[checks](#search-checks-and-timing) of any other kernel, on the values its
inputs hold: the program's inputs, and the results of the stages before it.
Those results are computed by running the earlier stages as kernels of their
own, and only when a plan of the stage is compiled; a stage whose selection is
in the [cache](#cached-selections), that has no moves, or whose budget is 0,
needs no values. So a
program compiled a second time on the same device searches nothing and runs
nothing to find its schedules. Partition and fusion are the program's.

#### Is it worth turning on?

Rarely. On C it makes a training step 2.5 to 15% faster on a Ryzen 7 7800X3D,
for a first compile of 3 to 28 s instead of under 1 s, and decoding no faster.
On an RTX 5070 it gains 0.3 to 2.2%, for a first compile of 19 s to 5 minutes
instead of 0.4 to 9 s. A later run on the same machine takes every selection from the
cache and adds 1 ms to 0.6 s to the compile on C (below). So turn it on for a
CPU training program whose steps, over all its runs on one machine with the same
shapes, save more than the first search costs and every later run's lookup
adds: the C transformer step below saves about 0.06 ms a step, so it pays back
its 26 s search after about half a million steps, and each later run's 42 to
50 ms after about 750 more. The CUDA transformer step saves about 0.004 ms a
step, so its 137 to 150 s search pays back after about 35 to 38 million steps,
before any later run's lookup. Leave it off when the steps' savings will not
cover the first search and the later runs' lookups, as for anything that runs
few steps.

Measured on the four models of [the benchmark suite](benchmarks.md#benchmark-suite)
at its shapes, beam 2, on a Ryzen 7 7800X3D (16 threads, clang 21) and an RTX
5070, Release builds, two passes
([benchmarks/studies/2026-11-26-search-worth-it.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-26-search-worth-it.md)).
The first three ran at main `e4c7480a`; their CUDA programs' `Default` stage
schedules are the same in a build of `51b1d5af`, this change's stack on main
`3d6d8fa0` (`cuda-plans.txt` in the benchmark). SmolLM2 ran at `51b1d5af`, this change's
stack on `3d6d8fa0`. A first compile starts from empty caches, the CUDA
driver's included; "step" is the median of 15 samples, and each pass times two
with the switch off and two on, alternated in one exclusive hold. The gain is
between the medians of the four samples off and the four on:

| Program, backend | Off: first compile | On: first compile | Off: step | On: step | Gain |
|---|---:|---:|---:|---:|---:|
| transformer training step, C | 0.68 to 0.72 s | 26 to 28 s | 0.373 to 0.415 ms | 0.318 to 0.360 ms | 15% |
| the same, LLVM | 0.32 s | 14.9 s | 0.164 to 0.165 ms | 0.148 to 0.160 ms | 6% |
| the same, CUDA | 2.0 s | 139 to 152 s | 0.962 to 0.982 ms | 0.957 to 0.971 ms | 0.4% |
| MNIST training step, C | 0.12 to 0.13 s | 2.8 s | 0.331 to 0.355 ms | 0.326 to 0.348 ms | 2.5% |
| the same, LLVM | 0.08 s | 2.9 s | 1.76 to 1.93 ms | 1.71 to 1.72 ms | 7% |
| the same, CUDA | 0.37 to 0.46 s | 19.3 to 19.4 s | 0.356 to 0.362 ms | 0.354 to 0.357 ms | 0.3% |
| GPT-2 124M decode at context 64, C | 1.4 s | 80 to 81 s | 57.6 to 60.1 ms | 57.4 to 58.0 ms | 0.7%, within the spread: 58.0 ms off and cold |
| the same, LLVM | 3.7 s | 246 s | 643 to 646 ms | 553 to 554 ms | 14% |
| the same, CUDA | 8.1 to 8.2 s | 217 to 230 s | 5.62 to 5.64 ms | 5.60 to 5.61 ms | 0.5% |
| SmolLM2-360M decode at context 512, C | 1.1 to 1.2 s | 79 to 89 s | 15.75 to 15.81 ms | 15.82 to 16.18 ms | -0.5% |
| the same, LLVM | 0.72 s | 33 s | 52.8 to 53.0 ms | 53.0 ms | -0.2% |
| the same, CUDA | 9.4 s | 313 s | 2.904 to 2.906 ms | 2.840 to 2.846 ms | 2.2% |

At `e4c7480a`, before LLVM ran a training step as one program, it ran a kernel
per output: there the search made the transformer step 6% faster, the MNIST
step 4% and GPT-2's decode 14%, for first compiles of 91 to 93 s, 6 s and 242
to 246 s, and SmolLM2's resident decode did not run on LLVM. The README has
those rows.

The LLVM rows were measured once, at `8e9f5b01`, with LLVM running these as programs. An LLVM
kernel runs on one thread, so the two decodes take 11 and 3.4 times as long
there as on C, and the 14% the search finds for GPT-2 on LLVM leaves it ten
times slower than C without a search.

`BEAM=2 intellect examples/training/transformer.cpp`, the documented command,
takes 44.5 to 45 s instead of 2.0 s on the CPU and 215 to 218 s instead of 5.5
to 5.7 s on CUDA, and later runs come close but were slower with the switch on
in every pair: 1.08 to 1.15 s against 1.03 to 1.09 s, 48 to 59 ms more, and
4.10 to 4.20 s against 4.05 to 4.18 s, 24 to 51 ms more. Its steps are too few
to win back any of that.

A first search on CUDA also waits for the driver, which compiles a trial's PTX
to the GPU's code when the trial's module loads and its cache
(`CUDA_CACHE_PATH`, `~/.nv/ComputeCache` by default) holds no compiled code for
that PTX. In
a first search of the MNIST step, 314 module loads took 3.7 s with that cache
empty, and NVRTC 9.3 s, of a 19 s search; a second search, with the cache filled
by the first, made 297 loads, which took 0.3 s. The two searches need not load
the same set of trials. Run again with the driver's cache already
holding a first search's trials, a first search took 7 to 24% less time on the
RTX 5070: 118 s instead of 139 to 152 s for the transformer step, 175 to 177 s
instead of 217 to 230 s for GPT-2, 267 s instead of 313 s for SmolLM2. On the
RTX 3060 Ti it took 45 to 53% less: 84 s instead of 152 s for the transformer
step, 137 s instead of 267 s for the example.

On an Intel Core i7-12700 (20 threads, AVX2, clang 18) and an RTX 3060 Ti the
pattern is the same: the transformer step on C took 0.269 to 0.274 ms searched
against 0.302 to 0.329 ms, up to 18% less, for a 29.6 s first compile, and on
CUDA 1.135 to 1.138 ms against 1.152 to 1.161 ms, for 152 s. The MNIST step on
C took 0.332 to 0.346 ms against 0.387 to 0.394 ms in one run and spread too
far to tell in another, and on CUDA 1% less. The example's first run took 54 s
on C and 267 s on CUDA.

The gain pays for the first compile only after many steps: the C transformer
step saves about 0.06 ms a step, so its 26 s search pays back after about
half a million steps, and the CUDA step's 0.004 ms after tens of millions.

A later run still does part of the search's work: each stage is rendered as a
kernel of its own for its record's key, each record is read and checked against
the moves, and the kernel is rendered again with the selections. On C that
added 42 to 50 ms to the transformer step's compile, 41 to 67 ms to SmolLM2's
and 0.56 to 0.58 s to GPT-2's 402 stages. For GPT-2, rendering the stages as
kernels of their own takes about 120 ms and rendering the whole kernel about
110 ms, timed apart (`later_run.cpp`).

A searched program can end a training run at another loss. The selections can
add sums in another order, as `Default` and `Baseline` do, and two searches can
select differently among plans that each beat the requested one.
The documented example ends at a mean loss of 0.443 with the search off on the
CPU, and at 0.445 and 0.411 in two searched passes; on CUDA 0.421 off, and
0.432 and 0.448 searched. Trained the same way, the first step's loss matched a
double-precision reference to a relative error of 5e-8 on the CPU and 1.3e-7 on CUDA under
`Default`, under `Baseline` and searched. After it, the searched parameters
differed from `Default`'s by at most 4.43e-5 of the largest parameter on the
CPU and 4.16e-5 on CUDA, less than `Default`'s and `Baseline`'s differ from each
other (6.76e-5 and 7.50e-5). The losses at step 500 are within 0.11% of each
other, and the runs then drift apart, consistent with rounding carried through
training: the mean loss ends at 0.443 under `Default`, 0.412 under `Baseline`
and 0.395 searched on the CPU, and 0.421, 0.424 and 0.374 on CUDA (`drift.cpp`
in the benchmark).

`compile_search_tally()` counts what the switch has done in the process:
kernels with moves that it searched, how many of those the cache answered,
and how many plans the searches measured.

### Limits

- Programs are searched a stage at a time. The search does not change how a
  program is partitioned into stages, and does not time the program as a
  whole.
- Partition and fusion are fixed by the requested plan; the search does not
  compare `Baseline` stages with `Default` stages. They are not search
  choices because no other partition kept a gain when timed again, on CUDA
  and on C compiled by clang with `-march=native`.
  [benchmarks/studies/2026-11-22-partition-headroom.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-partition-headroom.md)
  forced 34 to 127 other partitions of each program of
  [the compile search transformer](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-15-compile-search.md):
  other thresholds of the [store rule](#stored-and-recomputed-values), each
  kind of fusion off, and each stored value recomputed or fusion split alone.
  Those that beat `Default` in two passes were timed again, alternating with
  `Default`. On CUDA none then gained more than 0.1%. The training step's
  301 kernels run back to back, and 1.28 of its 1.74 ms is spent outside the
  executor, in transfers and host work. With clang and `-march=native`, the
  one variant that passed that test, at +2.0%, failed both repeats. With
  clang's base instruction set, a store threshold of 64 kept 0.8 to 3.4% on
  inference and lost on the training step. Under GCC 15.2, splitting matmul
  epilogues made inference up to 15% faster, because GCC does not vectorize
  a CPU matmul output block that also evaluates an epilogue. Clang
  vectorizes it, and there the fused stage is the faster one.
- A `Baseline` kernel's search never tries a move that reassociates, so it
  does not choose between a strict and a split or tree sum. Generate with
  `Default` for that.
- The tolerance of a reordering plan assumes sums that do not cancel. A
  kernel whose sums cancel on the search's input values keeps its requested
  schedules for those stages.
- The search is greedy within its beam. A plan behind two steps that each
  lose to the kept plans is not found, and a round that gains under 2% ends
  the search even if a later one would gain more.
- A step pads only the whole untransformed output. Tiles padded along one
  dimension are reached as seeds, with the amounts the builders take.
- Times come from the input values present at the search. A kernel whose cost
  depends on its values, such as a scatter, may be measured on unrepresentative
  ones.

[Documentation home](index.md)
