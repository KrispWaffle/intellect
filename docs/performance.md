# Performance schedules and benchmarks

This guide covers stage plans, matmul and reduction epilogue fusion, strict
16x16x16 and register-blocked 64x64x16 CUDA matmul tiles, the
[loop transformations](#loop-transformations) behind the CPU schedules, and the explicit CUDA reduction
schedules added in roadmap step 5, device residency and verified scratch
sharing from step 6, bounded opt-in tuning from step 7, and CUDA tree
reductions. Everything except CUDA tree sum/mean and
[CPU split sums](#cpu-split-sums) keeps the strict float32 contract described
in [CUDA execution](cuda.md#stages-and-numerical-behavior).
`Default` gives C and LLVM matmuls [output blocks](#cpu-matmul-selection) of
4 to 32 lanes, by shape rules calibrated on one machine, splits C and LLVM sums of 32 or more terms over
trailing axes, and computes neighboring outputs of other C and LLVM sums of a
broadcast product in [output lanes](#cpu-output-lanes). Every schedule splits
large C stages across [CPU threads](#cpu-threads). The lanes of a CPU block run
fused matmul epilogues. The 32x32 tiled CUDA reduction remains explicit only.
On CUDA, `Default` also selects exact min/max tree reductions, a staging block
for strict sum/mean with one output and small scalar blocks for other strict
sum/mean; only the opt-in `Fast` mode selects reassociated tree sums.

Tuning stays disabled by default and is separate from source generation and
schedule policy. Host CUDA calls upload the inputs whose bytes changed and
download their output on every run. The explicit synchronous resident API does
not change that host behavior.

FMA, Tensor Cores and matmul tile sizes other than 16x16x16 and 64x64x16 are
outside this work. Reassociated reductions exist only as CUDA tree sum/mean stages, the sums
of `Fast` row groups and CPU split sums.

## Graph optimization versus schedules

`GenerateOptions` has two independent settings:

- `optimize` (default `true`) rewrites the graph before planning, for example
  constant folding. It changes which operations exist.
- `schedule` (default `ScheduleMode::Default`) decides how the remaining
  stages execute. It never changes graph semantics.

All four combinations are valid. The CUDA runtime's `reuse_device_buffers`
setting is a third, separate axis: it changes allocation retention, and with it
whether host calls [skip unchanged inputs](cuda.md#unchanged-inputs), never the
plan. `reuse_scratch` separately permits verified lifetime sharing. The schedule
modes are:

- `Baseline`: one stage per matmul, axis reduction and the output, every stage
  scalar except [CPU](#cpu-scatters) and most [CUDA](#cuda-scatters) scatters,
  whose results match the scalar form bit for bit. Its only fusion is the
  [reduction prologue](#reduction-prologues): a
  reduction evaluates its single-consumer elementwise input in its own loop.
  It is the reference the other modes are compared with.
- `Default`, the default: fuses [matmul epilogues](#matmul-epilogues) such as
  `relu(matmul + bias)`, single-consumer elementwise reduction inputs, and
  same-shape reduction epilogues. On C and LLVM, an eligible matmul output
  block runs the epilogue in each lane. On CUDA, it runs
  [row groups](#cuda-row-groups) such as layer normalization and softmax in one
  launch each, selects the strict tile for large
  ordinary 2D and batched matmuls and for 2D matmuls of at least 32 output rows
  and columns that read a transposed operand, gives large sums of products
  over other axes than the trailing ones, such as convolutions,
  [output blocks](#cuda-output-blocks), and selects exact
  tree reductions for min/max. A nonempty strict sum or mean with one output,
  such as a loss, uses one 256-thread block whose other threads stage the terms
  in shared memory while thread 0 adds them in order. Those with few outputs use
  32-thread blocks on any reduction axis. On C and LLVM it
  [splits sums and means](#cpu-split-sums) of 32 or more terms over trailing
  axes, which round
  differently from `Baseline`, and computes other sums and means with a part
  of their operand broadcast along an output axis in
  [output lanes](#cpu-output-lanes), which keep `Baseline`'s order. Assembly
  stays scalar. Other results match `Baseline` bit for bit.
- `Fast`: `Default` plus CUDA tree sum/mean reductions, which also sum inside
  [row groups](#cuda-row-groups). These reassociate
  additions, so sums round differently from `Baseline`; the fold order is fixed,
  so repeated calls agree bit for bit. Below 32 reduction terms, Fast keeps the
  256-thread scalar path, including a `[64,16]` axis-1 sum and a one-output sum;
  it does not inherit Default's scalar32 or staged launch for those shapes. On C,
  LLVM and assembly it equals `Default`.

`sum_order(mode, backend)` states the one difference in results: whether the
mode may combine a sum's terms in another order than the scalar loop on that
backend. It is `SumOrder::Strict` under `Baseline` everywhere, under `Default`
on CUDA, and always on assembly, and `SumOrder::Reordered` otherwise. A plan
from `plan_stages` reorders a sum only where it is `Reordered`; see
[loop transformations](#loop-transformations).

```cpp
GenerateOptions options{genType::CUDA};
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
runs each schedule, and verifies every output against `2*n + 10`.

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
downloads, and comparing the inputs with their last upload; the inputs do not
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
why a stage is scalar:

| Reason | Meaning |
|---|---|
| `baseline scalar schedule` | `Baseline` mode |
| `scalar elementwise or reduction stage` | not a matmul stage |
| `scalar gather or scatter stage` | a gather, or a WebGPU scatter or gather's table gradient |
| `CPU scatter by id position` | a C, LLVM or assembly [scatter](#cpu-scatters) or gather's table gradient, in every mode |
| `CUDA scatter by table row` | a CUDA [scatter](#cuda-scatters) or gather's table gradient whose rows pass the threshold, in every mode |
| `scalar scatter: rows below the CUDA scatter threshold` | a CUDA scatter with rows of 1, or of 2 to 7 with width x ids below 256 |
| `scalar backend` | assembly |
| `vector matmul uses scalar promotion` | a rank-1 operand |
| `empty output or zero K` | nothing to tile |
| `batched matmul below measured tile threshold` | rank > 2 operands, too small or with fewer than 16 output rows or columns |
| `matmul below measured conservative tile threshold` | ordinary 2D, too small |
| `strict 16x16x16 matmul` | tiled automatically: [`shared_tile(stage, 1)`](#blocks-and-shared-tiles) where 16 divides M and N, else `cuda_matmul` with `tile=16x16x16` |
| `strict 64x64x16 register-tiled matmul` | tiled automatically, with at least 32 tiles of 64x64 outputs across all batches: `shared_tile(stage, 4)` where 64 divides M and N, else `cuda_matmul` with `tile=64x64x16` |
| `strict 16x16x16 matmul reads a transposed operand in place` | ordinary 2D with M, N >= 32, tiled below the size threshold to read a transpose in place |
| `strict 64x64x16 register-tiled matmul reads a transposed operand in place` | the same, with at least 32 tiles of 64x64 outputs |
| `matmul below CPU block thresholds` | CPU shape misses both entries for its backend |
| `CPU matmul block threshold` | a C or LLVM [output block](#cpu-matmul-selection) of 4 to 32 lanes, selected automatically: `unroll(0,N)` |
| `split CPU sum` | a C or LLVM [split sum](#cpu-split-sums): `group(1,8)` |
| `CPU output lanes` | a C or LLVM sum in [output lanes](#cpu-output-lanes): an `unroll` |
| `WGSL output block` | a WebGPU matmul or sum of a product in [output blocks](webgpu.md#output-blocks): one or two `unroll`s |
| `CUDA output block` | a CUDA sum of a product in an [output block](#cuda-output-blocks): one or two `unroll`s |
| `sequential sum of math library calls` | a C or LLVM sum of 32 or more terms over trailing axes that call `exp`, `log` or another math function |
| `strict row group` | a `Default` [CUDA row group](#cuda-row-groups) |
| `row group with tree sums` | a `Fast` CUDA row group |

A `; fused matmul epilogue`, `; fused reduction epilogue`, or `; fused reduction prologue`
suffix marks a fused stage.

Empty stages stay in the plan but emit no code or launch. CUDA launches match
the nonempty stages one to one, in order. Scalar launches have zero tile
fields, `lhs_buffer`, `rhs_buffer` and `shared_bytes`. Tiled launches cover a
T x T output tile, T = 16 or 64, with a physical block of `(256,1,1)` threads,
`shared_bytes = 128 * T` and a grid of `batches * ceil(M/T) * ceil(N/T)` blocks,
and name their operand buffers.

## Loop transformations

A stage runs a nest of loops: over the positions of its output and, inside
them, over the steps of its matmul (K) or reduction (the reduced elements in
row-major order), when it has one. `loop_nest(stage)` returns that nest as a
list of axes, outermost first. An axis runs one digit of the stage's flat
output index or of its step, the values `(index / stride) % extent`, and has a
kind:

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
| `{TransformKind::Group, axis, n}` | Deals the steps of the `Reduce` axis across `n` partials, a power of two from 2 to 1024. Applied again, it deals those groups in turn, up to three times; each [backend](#groups) takes its own sizes. |
| `{TransformKind::Local, axis, n}` | Turns the inner `n` positions of a `Loop` axis into a `Local` axis. `n` divides the axis; a nest's `Local` axes multiply to at most 1024 threads. |
| `{TransformKind::Share, axis, n}` | Cuts the `Reduce` axis into chunks of `n` steps, 2 to 1024, the last of them short when `n` does not divide the steps, and a `Shared` axis. |

The linearizer lowers lanes, splits and a CPU's groups from the nest, so the
renderers need nothing new for them: a GPU renderer only maps the nest's loops
to the digits of its thread or invocation index, and deals a grouped
reduction's steps among the threads of a block. One schedule can hold several:
`{Split, 0, 64}, {Unroll, 0, 8}, {Unroll, 2, 4}` on a `[N, 8, 64]` output is 8
lanes along its second axis by 4 along its third. Three helpers write the
common cases:

- `unroll_flat(lanes)` returns `{Unroll, 0, lanes}` alone: an
  [output block](#explicit-cpu-output-blocks) of neighbors of the flat output.
- `unroll_axis(stage, axis, lanes)` returns the stage's schedule plus the
  transformations for `lanes` neighbors along output axis `axis`.
- `group_sum(stage, partials = 8)` returns it plus one `Group` of its
  reduction, and `tree_reduction_schedule(threads, blocks)` the groups of a
  [CUDA tree](#cuda-tree-reductions).
- `shared_tile(stage, lanes, steps = 16)` returns a CUDA matmul's
  [tile](#blocks-and-shared-tiles).

```cpp
auto generated = generate(sum(x * w, {2}), {genType::C}); // [8, 64, 64] outputs
auto &stage = generated.plan.stages.at(0);
stage.schedule = {};
stage.schedule = unroll_axis(stage, 2, 8); // 8 lanes along the columns
auto code = generate_c(generated.plan, generated.kernel_name);
```

`validate_plan` rejects a transformation its nest does not allow, and:

- any transformation on assembly, or on a stage whose schedule is one
  of the handwritten kinds (the CUDA kinds and `CpuScatter`); C, LLVM, CUDA
  and WebGPU lower them on `Scalar` stages;
- lanes or partials on a stage without a matmul or reduction, or with an
  empty output or domain;
- partials on a matmul or together with lanes, and groups of other sizes than
  the [backend takes](#groups);
- `Local` axes or a shared chunk off CUDA, and a shared chunk on anything but
  a matmul stage with `Local` axes;
- a tail on CUDA or WebGPU, where every thread or invocation runs the same
  iteration.

Lanes never change a result: each output still adds its own terms in the scalar
order. A `Group` adds a sum's or mean's terms in another order, as `Fast` row
groups do, and `reassociates(stage)` is true for exactly these schedules; a
grouped min or max keeps the scalar result. That is the one rule on sum order:
`validate_plan(plan, backend, SumOrder::Strict)` rejects a plan with such a
stage, and `plan_stages` validates its plan under `sum_order(mode, backend)`.
The default, `SumOrder::Reordered`, lets an explicit plan reorder any sum.

`ScheduleKind` names the kernels that are still written by hand, in a renderer
or the linearizer: the CUDA tiles, reduction layouts, row groups and scatters,
and CPU scatters. A stage of one of those kinds takes no transformations.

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

`shared_tile(stage, lanes, steps)` writes the tiles the handwritten kernels
implement: `Local` digits of 16 rows and 16 columns, `lanes` lanes 16 apart
above each, and chunks of `steps`. With 1 lane it is the
[16x16x16 tile](#strict-tiled-matmul), with 4 the 64x64 register tile:

```cpp
auto generated = generate(matmul(a, b), {genType::CUDA}); // [1024, 1024] outputs
auto &stage = generated.plan.stages.at(0);
stage.schedule = shared_tile(stage, 4);
// split(0,1024)+local(0,16)+unroll(0,4)+local(3,16)+unroll(3,4)+share(6,16)
auto code = generate_cuda(generated.plan, generated.kernel_name);
```

M and N must be multiples of 16 times the lanes, and each block's tiles must
fit 48 KiB of shared memory. A block need not be a tile: any run of the output
that its operands' axes divide will do, such as two whole rows. `Default` and
`Fast` write a matmul's tile this way where the tile divides M and N, and keep
the [handwritten tile](#strict-tiled-matmul) elsewhere.

Where a thread's share of a tile is a whole number of elements, the copy is
that thread's own few instructions; otherwise the block's threads deal the
elements in a loop. The renderer unrolls that loop and a chunk's steps. Both
choices are measured on the 64x64 register tile of a 1024x1024x1024 matmul,
where the handwritten tile takes 0.273 ms (`ablation.sh` in the directory
below; ms):

| Copies | Steps as a loop | Steps unrolled |
|---|---:|---:|
| dealt in a plain loop | 0.313 | |
| dealt in an unrolled loop | 0.288 | 0.252 |
| the thread's own instructions | 0.267 | 0.228 |

#### Shared tiles against the handwritten tiles

Measured on an RTX 5070 (CUDA 12.8), GPU events, medians of 7 samples with the
variant order rotating, the output of every call compared bit for bit with the
scalar stage's. Two passes over 291 shapes agree within 2.4%. A recipe is
legal where 16 times its lanes divides M and N. Ratios are the recipe's time
over the handwritten tile's:

| Recipe against tile | Shapes | Median | Range | More than 2% slower |
|---|---:|---:|---|---:|
| `shared_tile(stage, 1)` against 16x16x16 | 231 | 1.00 | 0.86 to 1.03 | 3 |
| the same, where `Default` picks that tile | 4 | 0.98 | 0.97 to 0.99 | 0 |
| `shared_tile(stage, 4)` against 64x64x16 | 163 | 0.83 | 0.76 to 0.97 | 0 |
| the same, where `Default` picks that tile | 113 | 0.84 | 0.77 to 0.96 | 0 |

The three slower shapes are batches of 4 64x64x64 matmuls, at 0.0019 ms, each
3% slower. Times in ms, the means of the two passes:

| Matmul | Scalar | 16x16 tile | 64x64 tile | Recipe, 1 lane | Recipe, 4 lanes |
|---|---:|---:|---:|---:|---:|
| 512x512x512 | 0.1493 | 0.1021 | 0.0506 | 0.1019 | 0.0420 |
| 1024x1024x1024 | 1.195 | 0.7730 | 0.2751 | 0.7727 | 0.2294 |
| 2048x2048x2048 | 9.561 | 6.115 | 1.954 | 6.109 | 1.638 |
| 4096x64x4096 | 1.120 | 0.7752 | 0.2456 | 0.7768 | 0.2121 |
| attention, 12x512x64x512 | 0.1912 | 0.1466 | 0.0474 | 0.1470 | 0.0412 |
| attention, 12x512x512x64 | 0.1886 | 0.1473 | 0.0506 | 0.1471 | 0.0441 |

So the 4-lane recipe beats the register tile on every shape it covers, and
the 1-lane recipe runs within 3% of the 16x16 tile, faster on some shapes and
slower on others.

The same sweep with one operand read in place through a transposed view
(`--view right` or `left`; a batch through `permute`), over the 146 shapes
whose view `Default` reads in place, two passes within 0.8%:

| Transposed operand | Recipe against tile | Shapes | Median | Range | More than 2% slower |
|---|---|---:|---:|---|---:|
| right, as in attention's `QK^T` | 1 lane against 16x16x16 | 134 | 1.00 | 0.97 to 1.02 | 2 |
| right | 4 lanes against 64x64x16 | 119 | 0.84 | 0.66 to 0.92 | 0 |
| left | 1 lane against 16x16x16 | 134 | 1.00 | 0.95 to 1.03 | 1 |
| left | 4 lanes against 64x64x16 | 119 | 0.97 | 0.75 to 0.99 | 0 |

A transposed right operand is where the tile's storage order matters. Its
columns lie K floats apart, and stored in the operand's order the threads of
a warp, which differ in their column, would share banks of shared memory
and conflict (16 columns on two banks): at 1024x1024x1024 the 4-lane recipe then took 0.358 ms, against
0.279 ms for the handwritten tile (`ablation-transposed.csv`). So the shared
array keeps that coordinate innermost instead, and turns it by the step,
which puts the copies, neighbors along the step, on different banks too:
0.235 ms. The handwritten tile also keeps the column innermost and mixes the
step into it, by exclusive or; the lowering takes its order from where the
coordinates lie in the operand.

`Default` therefore writes a tile as transformations wherever the recipe
covers it. Before and after that change, on the same machine and method
(`default_tiles.cpp`; ms, the means of two passes that agree within 0.4%):

| `Default` plan | Handwritten tile | Tile of transformations | Ratio |
|---|---:|---:|---:|
| `matmul` 512x512x512 | 0.0506 | 0.0419 | 0.83 |
| `matmul` 1024x1024x1024 | 0.2743 | 0.2288 | 0.83 |
| `matmul` 2048x2048x2048 | 1.9402 | 1.6311 | 0.84 |
| `matmul` 1024x128x1024 | 0.0358 | 0.0311 | 0.87 |
| `relu(x @ w + b)` 512x1024x1024 | 0.1457 | 0.1195 | 0.82 |
| `relu(x @ w + b)` 4096x256x256 | 0.0703 | 0.0587 | 0.83 |
| batched `matmul` 12x512x64x512 | 0.0474 | 0.0411 | 0.87 |
| batched `matmul` 12x512x512x64 | 0.0504 | 0.0440 | 0.87 |
| batched `matmul` 2x64x784x256, a 16x16 tile | 0.0260 | 0.0255 | 0.98 |
| `matmul(a, transpose(b))` 512x512x512 | 0.0503 | 0.0428 | 0.85 |
| `matmul(a, transpose(b))` 1024x1024x1024 | 0.2793 | 0.2358 | 0.84 |
| attention `QK^T`, 12x512x64x512 | 0.0490 | 0.0421 | 0.86 |

A 520x500x517 matmul keeps the handwritten tile and its time, 0.0524 ms. The
template stays for that one case the recipes do not cover: M or N that 16
times the lanes does not divide, where the template masks the rows and
columns past the edge. The programs and all passes are in
[benchmarks/2026-11-12-cuda-shared-tiles](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-12-cuda-shared-tiles).

## Matmul epilogues

`Default` and `Fast` evaluate the elementwise operations after a matmul in the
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

Fusing replaced, on C and LLVM, a measured policy that left an eligible block's
bias add in a separate stage. Against the build before this change, with the
builds alternated five times and every output compared bit for bit with
`Baseline`, medians on a Ryzen 7 7800X3D (clang 23, whole `run_into` calls) and
an RTX 5070 (GPU events):

| Backend | M x K x N | Epilogue | Before (ms) | Fused (ms) | Speedup |
|---|---|---|---:|---:|---:|
| C, block4 | 32x128x64 | `relu(m + b)` | 0.0297 | 0.0204 | 1.46x |
| C, block4 | 256x256x256 | `relu(m + b)` | 0.759 | 0.663 | 1.15x |
| C, block8 | 64x256x512 | `gelu(m + b)` | 0.437 | 0.409 | 1.07x |
| LLVM, block8 | 32x128x64 | `relu(m + b)` | 0.0363 | 0.0304 | 1.19x |
| LLVM, block8 | 256x256x256 | `relu(m + b)` | 2.35 | 1.90 | 1.24x |
| LLVM, block8 | 64x256x512 | `gelu(m + b)` | 1.69 | 1.67 | 1.01x |
| CUDA, scalar | 256x256x256 | `relu(m + b)` | 0.0270 | 0.0247 | 1.09x |
| CUDA, 64x64 tile | 1024x1024x4096 | `relu(m + b)` | 1.163 | 1.107 | 1.05x |
| CUDA, 64x64 tile | 1024x1024x1024 | `m + b`, unchanged plan | 0.308 | 0.312 | 0.99x |

The C and LLVM rows measured the handwritten block4 and block8 kernels, which
[unrolled lanes](#cpu-matmul-selection) have since replaced; a lane runs its
epilogue the same way.
The program and each run's results are in
[benchmarks/2026-11-09-matmul-epilogues](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-09-matmul-epilogues).

## Reduction prologues

Every schedule can evaluate a single-consumer elementwise reduction input
inside the reduction loop, using the input's shape and ordinary broadcast
indexing. For example, eligible `mean(centered * centered, {-1}, true)` and
`sum(exp(shifted), {-1}, true)` no longer materialize the multiply or exponential.
Each removes one launch and one full-size scratch buffer. Shared producers and
returned program outputs stay materialized.

On CUDA, `Default` keeps strict sum/mean producers materialized when the reduction
is a contiguous suffix with at least 256 terms and at most 4,096 outputs.
Eligible producers fuse above 4,096 outputs, for shorter reductions and for
strided reductions. The named constants `cuda_scalar_prologue_min_terms` and
`cuda_scalar_prologue_output_cutoff` keep this decision separate from launch
selection. The rule adopts the sweep's broad regions; tiny-output fusion wins
and the unmeasured lengths between sampled shapes do not establish exact
crossovers for arbitrary producer expressions.

Materialized strict reductions can use scalar32. Fused strict prologues use the
measured scalar256 path because scalar32 and the 32x32 tile require a
materialized input. Raising scalar32's output limit therefore does not prevent
profitable fusion. A reduction with one output uses staged4096 either way: its
loader threads evaluate a fused producer per term. Exact min/max retains its previous tree and scalar fusion
policy, including the separate 1,024-output scalar cutoff.
CPU backends fuse without a cost guard, and `Fast` skips it except for the
permute rule below.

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

WebGPU plans also store the first elementwise value or permute that a
reduction reads more than once per element, as a convolution without padding
reads its input; see [output blocks](webgpu.md#output-blocks). C and CUDA plans
keep the rules above, and an explicit plan on any backend may store such a
value.

Every CUDA mode keeps a producer that draws random numbers, such as
`stateless_uniform` or `nn::dropout`, materialized: NVRTC 13.3 for compute_100
and compute_120 compiles a scalar loop over such a draw, at trip counts such as
23, 39 and 41, into an infinite loop.

`Baseline` gives every CUDA reduction one thread per output, fused or not, so
fusion moves the producer's work from a parallel stage into those threads'
loops. Like `Default`'s sums, it keeps a producer of 256 or more terms per
output materialized when the reduction is a contiguous suffix with at most
4,096 outputs; a sum over other axes fuses at any output count, so no schedule
stores a convolution's products. Each sample below compares the Baseline plan with and without the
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
reduction's input directly. For example, `Baseline` and `Default` copy the
transpose in `sum(transpose(d * d), {0})` with `d` of shape `[256,16384]`. If
the input is a reduction epilogue, only its elementwise suffix moves into the
consuming loop; the earlier reduction stays materialized. A matmul epilogue that
ends at the reduction's input keeps priority over the prologue. Prologues
compose with reduction epilogues, CPU output lanes and CUDA tree/split
schedules; CUDA reduction-block schedules require materialized inputs.
Every schedule preserves the rounded operations, and min/max retain their NaN
and tie selection. `Baseline` and `Default` also keep the strict sum order,
apart from [CPU split sums](#cpu-split-sums). Arithmetic NaNs follow the
existing [floating-point contract](operations.md#floating-point-behavior), which
does not specify their payload bits.

## Reduction epilogues

`Default` and `Fast` fuse a single-consumer chain of elementwise operations
above a reduction while each operation retains the reduction's exact shape.
Unary math and binary arithmetic/comparisons are supported; a binary side
input must be a leaf or an existing materialized boundary. Fusion stops before
broadcast expansion, another reduction/movement, or a shared intermediate.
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
Scalar reductions, including the CUDA scalar32 and staged4096 layouts, and CUDA
tree reductions support these epilogues. In a tree, only the final result lane
evaluates the epilogue after all partials are combined; in staged4096, thread 0
evaluates it after the last chunk. CPU output lanes evaluate it for each lane.
The 32x32 tiled CUDA reduction remains unfused.

Training can opt into these schedules through `CompileOptions::graph->schedule`
for both `Optimizer::compile()` and `nn::compile_resident()`. Both default to
`Default`; Fast explicitly permits reassociated CUDA sums/means in the loss,
gradients and updates. See [resident training](resident-training.md) for an example.

## CUDA row groups

On CUDA, `Default` and `Fast` run a row computation such as layer
normalization, softmax, log-softmax, `logsumexp` or the row part of a
cross-entropy loss in one launch. A row group is a stage that evaluates its
per-row reductions itself instead of reading them from buffers:
`ScheduleKind::CudaRow` under `Default`, and `ScheduleKind::CudaTreeRow`, which
reassociates its sums, under `Fast`. `row_group` in `compiler/schedule.hpp` decides
legality for selection, validation and rendering alike:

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

A row stage launches one block per row with `reduction_chunk` threads, the next
power of two at or above C from 32 to 256, and no dynamic shared memory. For
each reduction in dependency order, all threads write its operand row to a
static shared buffer. In a `CudaRow` stage, thread 0 then sums the row in index
order with the scalar schedule's operations: sums and means start at +0 and add
with `__fadd_rn`, and means divide by the count as a constant division. In a
`CudaTreeRow` stage, each thread sums its strided columns from +0 and the block
adds the partials in the [tree reduction](cuda.md#tree-reductions)'s fixed
order, so sums and means round differently from `Baseline` and repeat bit for
bit. In both kinds, min/max fold across the block as a tree reduction does:
every thread seeds with the first term, folds its strided columns while
tracking the column of its selection, and the block combines the partials with
the tree's exact rule, so the first NaN and the later of tied terms, signed
zeros included, win as in the sequential fold. Per-row values are
computed once per pass, before the column loop; each pass evaluates its
operand again from the stage's inputs rather than keeping it in shared memory.
`Default` results match `Baseline` bit for bit.

`kernel_analysis --cuda --size 256` reports these launch counts:

| Case | Baseline | Default | Fast |
|---|---:|---:|---:|
| norm | 5 | 1 | 1 |
| attention | 8 | 3 | 3 |
| attention_exp_log_softmax | 9 | 3 | 3 |
| loss | 10 | 3 | 3 |

The cross-entropy loss sums each row's selected log-probability first, so its
row group writes `[N,1]` and the batch sum that follows adds N terms, not N x C.
Float32 holds every integer up to 2^24, so up to 2^24 + 1 classes the class IDs
are distinct, each row holds at most one nonzero term, and the result is
bit-identical to one sum over every term. Past that, IDs repeat and one label
can select several terms in a row, so the loss keeps the single sum. Measured
on an RTX 3060 Ti (CUDA 12.9, GCC Release) with
`kernel_analysis --cuda --case loss --size 512`, three alternating runs of 100
samples, device-resident GPU medians in ms:

| Loss, N=512 | Baseline | Default | Fast |
|---|---:|---:|---:|
| one sum over N x C terms | 2.024 | 1.903 | 0.017 |
| row sums, then N terms | 0.266 | 0.028 | 0.020 |

Fast is 0.003 ms slower because its row stage now evaluates three reductions
per row instead of two.

Each row also adds a check that is +0, or NaN when its label names no class.
A gather of a zero table computes it in one more launch. A per-row count of
matching classes took no launch but a second pass over the N x C terms in the
row group, and cost more. Same setup, three alternating runs against the loss
without a check:

| Loss, N=512 | Baseline | Default | Fast |
|---|---:|---:|---:|
| no label check | 0.266 | 0.0266 | 0.0197 |
| gather label check | 0.269 | 0.0290 | 0.0224 |
| per-row match count (two runs) | 0.355 | 0.0317 | 0.0234 |

An explicit plan may give a legal row group either row kind and set its
`reduction_chunk` to any power of two from 32 to 256; its `compute` stays empty
and other fields stay zero.
`validate_plan` rejects a row schedule on any other backend, on a stage that is
not a legal group or holds no unstored reduction, and the reverse: an unstored
reduction inside a stage without a row schedule.

## CUDA output blocks

A CUDA stage normally gives each output a thread, which loads both factors of
every product itself. For a convolution, a sum of products over input channels
and kernel taps, that is most of its time. `Default` and `Fast` therefore give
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
where it would otherwise keep one thread per output: contiguous sums keep
their [reduction layouts](#cuda-reduction-launch-selection) and trees, and
min and max stay scalar. A fused `pad` in the lanes rules a block out, as on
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
[benchmarks/2026-11-12-cuda-lanes](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-12-cuda-lanes).

An explicit plan may unroll lanes on any CUDA stage whose compute is a
nonempty matmul, sum, mean, min or max, with `unroll_axis` as on
[the CPU](#cpu-output-lanes); the lanes must divide their axes, since a CUDA
thread runs no tail.

### Register blocks against the matmul tiles

The same sweep directory holds the measurement that keeps the handwritten
[matmul tiles](#strict-tiled-matmul). A recipe that unrolls rows by columns
gives each thread a block of matmul outputs in registers, as the 64x64 tile's
threads have, but loads its operands from global memory where the tile stages
them in shared memory. Over 291 shapes, 283 of rank 3 and 8 of rank 2, two
passes, with 8x2, 16x2, 4x4, 8x4 and 16x4 blocks, as the ratio of the best
block's time to the time of what `Default` picks:

| `Default` picks | Shapes with a legal block | Median | Range | Best block more than 5% faster |
|---|---:|---:|---|---:|
| 64x64x16 register tile | 132 | 1.37 | 0.94 to 3.94 | 1 |
| 16x16x16 tile | 4 | 2.35 | 2.14 to 3.83 | 0 |
| scalar | 105 | 3.18 | 0.24 to 6.02 | 7 |

At 1024x1024x1024 the tile takes 0.276 ms and the best block, 8x4, 0.323; at
2048x2048x2048 1.960 against 2.205; for attention's 12x512x64x512 0.0475
against 0.0551, and for its 12x512x512x64 0.0507 against 0.0784. Blocks are
closest where N is large and K small, and lose most where K is long and N
short. Below the tile thresholds a block mostly leaves the GPU fewer threads
than it can run. On the 7 shapes where a block beat the scalar stage `Default`
picks by more than 5%, the 64x64 tile was faster than the block: a 2D
4096x64x4096 matmul took 1.123 ms scalar, 0.272 with 16x4 blocks and 0.247
tiled, and the other six, batches of 128x32x128, 128x64x128, 256x32x256 and
300x17x300, take 0.0030 to 0.0062 ms tiled. Those are tile thresholds to move,
not cases for a block. So no mode gives a matmul a register block without
shared memory. [Shared tiles](#blocks-and-shared-tiles) add the transformation
that stages operands there, and with it the recipes match the tiles.

## Strict tiled matmul

`Default` tiles a CUDA matmul stage automatically in three cases:

- Both operands are ordinary 2D matrices, M >= 16, N >= 16, K >= 128 and
  M*N*K >= 2^27.
- Both operands are 2D, M >= 32, N >= 32, and the matmul can read a transposed
  operand in place.
- Either operand has rank > 2, M >= 16, N >= 16, and batches*M*N*K >= 2^24,
  where batches is the number of M x N matrices in the broadcast output. See
  [batched matmuls](#batched-matmuls).

Other matmuls stay scalar with a reason. Only
the tile reads a transposed operand in place, such as `k` in
`matmul(q, transpose(k))`; scalar matmuls and CPU output blocks copy it first
([shape operations](operations.md#shape-operations)). Taking the tile below
the size threshold saves that copy's launch, for example before attention's
`QK^T`. It was measured only for square attention at N = 32 to 256 with K = N,
on an RTX 5070, where the tile ran no slower than the copy and a scalar
`QK^T`; the named constant `cuda_transposed_tile_min_extent` keeps smaller
outputs, which are unmeasured, on the copy. K beyond N is also unmeasured. A
transpose that is copied anyway, such as one with two consumers, leaves its
matmul under the size threshold. A batched matmul, such as attention's
per-head `QK^T`, reads a transposed or permuted view in place only above its
size threshold.

Where the tile divides M and N, the tile is
[written as transformations](#blocks-and-shared-tiles), which run it in a
median 0.83 of the handwritten 64x64 tile's time, 0.84 with a transposed
right operand; elsewhere it is the handwritten kernel (`cuda_matmul`). The measurements in the rest of this
section were taken on the handwritten kernels.

A tiled matmul uses the 64x64x16 register tile when its output covers at least
32 tiles of 64x64 (`cuda_register_tile_min_blocks`), counting every batch,
and the 16x16x16 tile otherwise. Each of the 64x64 tile's 256 threads keeps a 4x4 block of outputs in
registers, so one shared-memory read feeds four products. On an RTX 5070
(48 SMs, NVRTC 13.3) it measured, against the 16x16 tile in GPU-event medians:

| Shape (M x K x N) | 64x64 tiles | 16x16 tile | 64x64 tile | Speedup |
|---|---:|---:|---:|---:|
| 127x65x129 | 6 | 0.0071 ms | 0.0086 ms | 0.82x |
| 256x256x256 | 16 | 0.0188 ms | 0.0211 ms | 0.89x |
| 384x768x256 | 24 | 0.0632 ms | 0.0508 ms | 1.24x |
| 256x256x512 | 32 | 0.0295 ms | 0.0211 ms | 1.40x |
| 448x448x448 | 49 | 0.0740 ms | 0.0468 ms | 1.58x |
| 512x512x512 | 64 | 0.1078 ms | 0.0531 ms | 2.03x |
| 1024x1024x1024 | 256 | 0.8044 ms | 0.2856 ms | 2.82x |
| 2048x2048x2048 | 1024 | 6.3842 ms | 2.0260 ms | 3.15x |

Fewer blocks than SMs leave the GPU partly idle, which the larger tile cannot
repay.

You can request the tile explicitly on any matmul stage with rank >= 2
operands, K > 0 and a nonempty output, including batched and broadcast inputs
below the threshold. Edit the plan, then regenerate the source and launches
together with `generate_cuda` (declared in `backends/cuda/render.hpp`):

```cpp
#include "intellect.hpp"
#include "backends/cuda/render.hpp" // not included by intellect.hpp
#include <utility>

GeneratedKernel k = generate(output, options);
for (auto &stage : k.plan.stages)
  if (stage.compute && stage.compute->op == Op::MATMUL)
    stage.schedule = {ScheduleKind::CudaMatmul, 16, 16, 16};
CudaCode code = generate_cuda(k.plan, k.kernel_name);
k.source = std::move(code.source);
k.launches = std::move(code.launches);
auto kernel = CudaJitKernel::compile(std::move(k));
```

Never compute launches yourself. `generate_cuda` validates the plan and throws
for illegal tiles: rank-1 operands, K = 0, empty outputs and any tile other
than 16x16x16 and 64x64x16. `CudaJitKernel::compile` checks that plan, launches and
bindings agree and that the shared memory fits the device. The edited
`reason` is not updated for you; the benchmark rewrites it when it forces a
tile.

Each thread accumulates its outputs, one in the 16x16 tile and 16 in the
64x64 tile, from +0 in ascending K with separate `__fmul_rn` and `__fadd_rn`. Zero-padded tile elements are loaded but never
added. The arithmetic order is the scalar schedule's, so results match it
bit for bit. The CUDA hardware tests compare forced-tile and fused plans
bitwise against the same host references as the scalar schedule.

### Batched matmuls

A batched matmul, such as the `[heads, T, d]` products in
`nn::MultiheadAttention`, tiles from batches*M*N*K >= 2^24
(`cuda_batched_tile_min_products`) with at least 16 output rows and columns.
There is no minimum K: attention's `QK^T` has K equal to the head width. The
64x64 tile's block count includes the batches, so 2x64x784x256, with 8 blocks,
takes the 16x16 tile. A sweep of 283 batched shapes on an RTX 5070, run twice,
set the rule. Each sample alternates two input sets and compares every tiled
output bit for bit with the scalar result for its set. The shapes below are
batches x M x K x N, with GPU-event times in ms, the mean of the two runs'
medians. The sweep program, its data and `analyze.py`, which counts for a
candidate rule the tiled shapes slower than scalar in any run and in every run,
are in
[benchmarks/2026-11-09-batched-tiles](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-09-batched-tiles).

| Shape | Products / 2^24 | Default | Scalar | 16x16 tile | 64x64 tile |
|---|---:|---|---:|---:|---:|
| 12x512x64x512 (`QK^T`) | 12 | 64x64 tile | 0.2239 | 0.1748 | 0.0555 |
| 12x512x512x64 (PV) | 12 | 64x64 tile | 0.2172 | 0.1667 | 0.0561 |
| 2x64x784x256 | 1.53 | 16x16 tile | 0.0381 | 0.0307 | 0.0583 |
| 8x127x127x127 | 0.98 | scalar | 0.0223 | 0.0186 | 0.0129 |
| 16x64x128x64 | 0.5 | scalar | 0.0138 | 0.0132 | 0.0125 |
| 4x127x129x65 | 0.25 | scalar | 0.0165 | 0.0131 | 0.0146 |
| 8x1x512x512 | 0.125 | scalar | 0.0138 | 0.0359 | 0.0409 |

From 2^24 up, every shape the rule tiles ran at least 5% faster than scalar
in both runs, except 12x128x128x128 in the second run, where scalar and both
tiles all ran 2.5-7x slower than in the first, a sign of other work on the
GPU. Attention shapes from T = 512 gained 1.7-5x. Below 2^24, a tile could win
in one run and lose in the next: 4x64x64x64 on the 16x16 tile ran at 0.73x
scalar's speed in one run and 1.25x in the other. The threshold is conservative:
8x127x127x127, just under it, gains 1.7x on the 64x64 tile.
Outputs of one row ran about 3x slower on either tile, hence the 16-row and
16-column floor.

In `kernel_analysis --cuda --case attention --size 1024 --heads 16`, Default's
GPU time fell from 2.69 ms to 0.93 ms, medians of five runs per build
alternated with the build before this threshold. `QK^T` went from 1.04 ms to
0.28 ms and PV from 1.20 ms to 0.30 ms, and the three copies of the head views
were no longer launched. The unchanged softmax row group took 0.33 ms in both
builds and is now the slowest stage.

## CPU matmul selection

`Default` and `Fast` give a C or LLVM matmul an output block: the
[transformation](#loop-transformations) `{Unroll, 0, lanes}`, which
`unroll_flat(lanes)` builds. It computes `lanes` neighbors of the flat output
side by side, each in its own accumulator, adding its products in ascending K
as the scalar schedule does, so results match `Baseline` bit for bit. The
native compiler keeps the accumulators in vector registers.

A `[M,K] * [K,N]` matmul takes a block when it meets every condition of a row
of its backend's table in [src/compiler/schedule.cpp](../src/compiler/schedule.cpp).
A batched or broadcast matmul, such as attention's `[heads, T, d]` products,
selects by the M, K and N of one of its matrices; see
[batched CPU blocks](#batched-cpu-blocks).

The C table is `c_matmul_block_thresholds`:

| Minimum M | Minimum K | Minimum N | N alignment |
|---:|---:|---:|---|
| 8 | 64 | 8 | Any |

The LLVM table is `llvm_matmul_block_thresholds`:

| Minimum M | Minimum K | Minimum N | N alignment |
|---:|---:|---:|---|
| 8 | 64 | 8 | `N % 8 == 0` |
| 8 | 8 | 16 | Any |

The block has the widest of 32, 16 and 8 lanes that divides N. Its lanes then
lie along one output row, share that row's element of the left operand and
read neighboring elements of the right one. Where none of them divides N, it
has 4 lanes: a group of 4 may cross into the next row, where each lane reads
its own operands, and a [tail](#loop-transformations) computes the outputs
left over. The `9x21x13` matmul stays scalar on both backends.

Only nonempty matmuls with positive K whose operands both have rank 2 or more
qualify. A qualifying matmul
with a [matmul epilogue](#matmul-epilogues) stays blocked, and each lane
evaluates the epilogue after its sum. Vector matmuls
retain their automatic scalar schedules, and CPU sums and means use
[split sums](#cpu-split-sums) or [output lanes](#cpu-output-lanes). `Baseline`
stays scalar. CUDA selection is unchanged.

The tables say when a block pays. They come from the October 29 and 30, 2026
lyrica sweep, which calibrated them for the handwritten block4 and block8
kernels (`ScheduleKind::CpuOutputBlock`) that lanes have since replaced; that
sweep covered one Windows Ryzen 7 7800X3D host with clang 23.1.4 for both
generated backends and did not establish exact crossover boundaries on other
machines. See the [CPU calibration evidence](benchmarks.md#cpu-matmul-calibration-on-lyrica)
for its scope, bias comparisons, and noise limits. The tables still block
some LLVM matmuls of K below 32 that run faster scalar, such as 300x17x300.

### Lanes against the block kernels

The lane counts come from a sweep that timed the two handwritten kernels
against recipes of transformations before the kernels were deleted. It ran on
2026-11-12 on a Ryzen 7 7800X3D under Linux, with GCC 15.2.0 compiling the
generated C and clang 21.1.8 the LLVM IR, a Release build and one thread. For
each of 220 shapes on each backend it forced scalar, block4, block8 and each
recipe on the same `Default` plan and timed whole `run_into` calls, medians of
7 samples with the variant order rotating. Each sample alternates two input
sets into a NaN-poisoned output and compares every output bit for bit with the
scalar result for its set. A row counts where other processes kept at most
half a CPU busy while it was timed; each shape has at least two such rows in
four passes, and its time is their median. The program, `analyze.py` and the
data are in
[benchmarks/2026-11-12-cpu-matmul-lanes](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-12-cpu-matmul-lanes).

Over the shapes the tables select, 110 on C and 143 on LLVM, as the ratio of
the recipe's time to the time of the kernel the tables selected:

| Recipe | C: median, range | LLVM: median, range |
|---|---|---|
| The kernel's own width, as lanes | 0.58, 0.36 to 1.19 | 1.00, 0.91 to 1.07 |
| Widest of 32, 16 and 8 dividing N, else 4 (selected) | 0.22, 0.16 to 0.99 | 0.63, 0.23 to 1.06 |
| Widest of 32, 16 and 8 dividing N, else 8 | 0.22, 0.16 to 1.01 | 0.63, 0.23 to 2.44 |

On LLVM, lanes of the kernel's width compile to the kernel's inner loop. On C
they are faster where GCC vectorizes them, which the kernel's `int` indices
prevented, but the kernel won where the right operand's columns lie a 2 or 4
KiB stride apart and every load misses: 512-column attention by up to 1.19 and
1024x1024x1024 by 1.11. Wider lanes make fewer of those misses. Lanes that
cross rows lost at 8 or more: by 1.07 to 1.18 on LLVM's odd N, and by 2.44 at
300x17x300. The selected rule is more than 5% slower than the kernel in the
medians on two LLVM shapes, 127x129x65 alone and in a batch of 16, both at
1.06: the batch is slower in all four passes, by 1% to 7%, and the single
matrix in three. Its 4 lanes compile to the same inner loop as block4, so
this is not a difference in the schedule.

Before and after for some of those shapes, in ms. Each `Default` time is the
block kernel the tables selected, then the lanes that replace it:

| M x K x N | Backend | Scalar | Block kernel | Lanes | Lanes / kernel |
|---|---|---:|---:|---:|---:|
| 1024x1024x1024 | C | 4087 | 335.1 (block8) | 89.2 (32) | 0.27 |
| 1024x1024x1024 | C, 16 threads | 233.6 | 42.9 (block8) | 11.5 (32) | 0.27 |
| 512x512x512 | C | 209.1 | 38.6 (block8) | 9.66 (32) | 0.25 |
| 512x512x512 | C, 16 threads | 12.25 | 5.06 (block8) | 1.21 (32) | 0.24 |
| 64x256x512 | C | 13.05 | 2.37 (block8) | 0.542 (32) | 0.23 |
| 32x128x64 | C | 0.1147 | 0.0586 (block4) | 0.0111 (32) | 0.19 |
| 12x512x64x512 (`QK^T`) | C | 311.2 | 60.9 (block4) | 11.2 (32) | 0.18 |
| 12x512x512x64 (PV) | C | 114.2 | 47.1 (block4) | 10.3 (32) | 0.22 |
| 127x129x65 | C | 0.501 | 0.248 (block4) | 0.246 (4) | 0.99 |
| 127x129x65 | C, 16 threads | 0.0556 | 0.0472 (block4) | 0.0472 (4) | 1.00 |
| 1024x1024x1024 | LLVM | 4083 | 390.6 (block8) | 89.1 (32) | 0.23 |
| 512x512x512 | LLVM | 220.1 | 17.2 (block8) | 9.76 (32) | 0.57 |
| 64x256x512 | LLVM | 13.59 | 0.949 (block8) | 0.544 (32) | 0.57 |
| 32x128x64 | LLVM | 0.1156 | 0.0194 (block8) | 0.0121 (32) | 0.62 |
| 12x512x64x512 (`QK^T`) | LLVM | 316.1 | 25.1 (block8) | 12.8 (32) | 0.51 |
| 12x512x512x64 (PV) | LLVM | 112.6 | 17.2 (block8) | 10.7 (32) | 0.62 |
| 127x129x65 | LLVM | 0.435 | 0.230 (block4) | 0.240 (4) | 1.04 |
| 300x17x300 | LLVM | 0.0840 | 0.1307 (block4) | 0.1188 (4) | 0.91 |

The 16-thread rows are medians of two passes over 24 shapes; over the 15 of
them the C table selects, the selected rule took 0.22 to 1.00 times the
kernel's time, median 0.28. LLVM kernels run on the calling thread.

The sweep also timed lanes along rows and columns together, on the shapes
where 4 divides M and 8 divides N. A block of 4 rows by 8 columns took 0.65 to
1.13 times the selected lanes' time on LLVM, median 0.90, and 2.0 to 5.6 times
on C, where GCC does not vectorize it. No mode selects one.

### Batched CPU blocks

A batched or broadcast matmul blocks when its K is at least 32
(`cpu_batched_block_min_k`) and one of its matrices meets the backend's table,
with the lanes that matrix would take. So attention's `[heads, T, d]` products block like a `[T, d]`
matmul of the same M, K and N, and a batch of one blocks like the 2D matmul
it contains, from K = 32.

A sweep of 196 batched shapes on lyrica (Ryzen 7 7800X3D, clang 23.1.4 for
generated C and LLVM, Release, one thread), run twice, set the rule. It
measured the handwritten block4 and block8 kernels that lanes have since
replaced ([lanes against the block kernels](#lanes-against-the-block-kernels)
has their times on the same shapes). It
forced scalar, block4 and block8 on each shape's `Default` plan and timed
whole `run_into` calls, medians of 7 samples with the variant order rotating.
Each sample alternates two input sets into a NaN-poisoned output and compares
every blocked output bit for bit with the scalar result for its set. The
shapes below are batches x M x K x N, in ms, the mean of the two runs'
medians. The sweep program, its data and `analyze.py`, which counts for a
candidate rule the blocked shapes slower than scalar in any run and in every
run, are in
[benchmarks/2026-11-10-cpu-batched-blocks](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-10-cpu-batched-blocks).
The first run's `default_plan` column comes from a build without the K floor.

| Shape | Backend | Default | Scalar | block4 | block8 |
|---|---|---|---:|---:|---:|
| 12x512x64x512 (`QK^T`) | C | block4 | 326.9 | 58.39 | 58.32 |
| 12x512x64x512 (`QK^T`) | LLVM | block8 | 333.7 | 68.83 | 22.44 |
| 12x512x512x64 (PV) | C | block4 | 115.4 | 56.84 | 57.14 |
| 12x512x512x64 (PV) | LLVM | block8 | 115.2 | 30.35 | 16.50 |
| 12x512x32x512 | LLVM | block4 | 95.33 | 23.81 | 11.53 |
| 12x512x16x512 | LLVM | scalar | 3.077 | 4.510 | 3.726 |
| 16x300x17x300 | LLVM | scalar | 1.229 | 2.261 | 7.131 |
| 4x127x129x65 | C | block4 | 2.131 | 1.712 | 1.844 |
| 16x1x512x512 | C | scalar | 6.850 | 1.528 | 1.734 |

With the 2D tables alone, every C shape they block ran at least 5% faster than
scalar in both runs, but on LLVM all 38 shapes they block with K of 8 to 24,
batches of one among them, ran 0.54-0.95x scalar's speed in both: at such K
the scalar loop is already fast, 6x faster than C's at 12x512x16x512. From
K = 32, every LLVM shape they block ran 1.09-16x faster. With the K floor, all
217 blocked shapes ran at least 5% faster than scalar in both runs, and none
slower. The tables stay conservative: 50 shapes they keep scalar run 1.2-14x
faster blocked in both runs, such as outputs of one or two rows or columns
over a long K, attention at K = 32 on C, and LLVM batches of 4x4 to 12x12
matrices.

On a 2D-equivalent `[1, 1024, 1024]` by `[1, 1024, 1024]`, C `Default` went
from 2388-2751 ms to 312-317 ms on one thread, the time of the 2D matmul, and
from 256-268 ms to 39.3-39.4 ms on 16. Attention's 12x512x64x512 `QK^T` went
from 327-329 ms to 51.6-52.5 ms on one thread and from 20.6-20.8 ms to 6.7-7.1 ms
on 16. These are the medians of 7 timed calls in two processes per build, the
builds alternated, each call compared bit for bit with `Baseline`;
`headline_bench.cpp` and its output are in the same directory.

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
    auto generated = generate(matmul(a, b), {genType::C});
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
fields. For LLVM, generate with `genType::LLVM` and assign the source text that
`generate_llvm` returns; LLVM kernels have no CPU stages. The functions are
declared in `render/cstyle.hpp` and `render/llvm.hpp`, also included by
`intellect.hpp`.
The JIT needs GCC-compatible C compilation or Clang for LLVM; source generation
alone does not. Set `JitOptions::compiler` for an explicit executable path.

To force another width, pass it to `unroll_flat`; for lanes along rows and
columns at once, use `unroll_axis` once per axis. To force unblocked
execution, leave the `Baseline` plan unchanged, or reset `stage.schedule = {}`
before regenerating the source. Explicit plan choices bypass the automatic
thresholds and still undergo schedule validation.

## CPU split sums

A sequential sum waits for each addition before starting the next, and the
native compiler may not reorder float additions to use vector registers.
`Default` and `Fast` therefore give a C or LLVM sum or mean stage of 32 or more
terms over a run of trailing axes, such as a row sum, the
[transformation](#loop-transformations) `{TransformKind::Group, 1, 8}`, which
adds the terms into 8 partial sums and combines them in the fixed order given
under [reductions](operations.md#reductions). On x86-64, GCC keeps the partial sums in
two SSE registers of four floats, and clang in four of two. The split is part of the stage's scalar lowering, so the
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
  [output lanes](#cpu-output-lanes) instead;
- sums whose terms call `exp`, `log`, `tanh`, `erf`, `pow`, `sin` or `cos`,
  with the reason `sequential sum of math library calls`. Each call clobbers
  every vector register, so the partial sums would be spilled around it.

Matmuls keep one ascending sum per output. Each output reads its column of B
N floats apart, so splitting K does not let the compiler use vector registers,
while [CPU output blocks](#explicit-cpu-output-blocks) already run independent
outputs side by side.

An explicit plan may group the sum of a C or LLVM stage whose compute is a
nonempty sum or mean, of any length and with or without a fused prologue or
epilogue: `stage.schedule = group_sum(stage)`, or with another power of two
from 2 to 64 partial sums, `group_sum(stage, 16)`. Validation rejects partial
sums on other backends, on min, max and matmul stages, on empty outputs or
domains, and together with lanes. Only 8 partial sums are measured below.

### Split sum measurements

These measured #91, which split every sum of 32 or more terms, so the column
sum below was split; it now stays sequential. They ran on 2026-11-09 on the
Intel Core i7-12700 described under
[CPU threads](#measurements), pinned to one performance core with `taskset -c 2`
so that `cpu_threads()` is 1, under Linux 6.8 with the `powersave` governor,
GCC 13.3 for C, clang 18.1.3 for LLVM, and a Release build. A small program
timed `Kernel::run_into` with inputs drawn by `nn::uniform(-0.5, 0.5)`, 15
samples of at least 50 ms each. Each entry is the median of three runs,
alternating with the binary built before this change. Errors are the largest
absolute difference from a float64 reference.

| Workload | Backend | `Default` before (ms) | After (ms) | Speedup | Max error before / after |
|---|---|---:|---:|---:|---|
| `sum(x, {1})`, `x` [1024,4096] | C | 1.736 | 0.342 | 5.1x | 1.2e-4 / 2.9e-5 |
| | LLVM | 1.735 | 0.382 | 4.5x | 1.2e-4 / 2.9e-5 |
| Layer norm of [1024,1024] | C | 1.788 | 1.108 | 1.6x | 7.5e-7 / 2.0e-7 |
| | LLVM | 1.203 | 0.560 | 2.1x | 7.5e-7 / 2.0e-7 |
| `sum(x, {0})`, `x` [1024,4096] | C | 8.470 | 8.459 | 1.0x | 2.6e-5 / 8.6e-6 |
| | LLVM | 8.486 | 8.467 | 1.0x | 2.6e-5 / 8.6e-6 |
| `sum(exp(x), {1})`, `x` [512,512] | C | 0.439 | 0.439 | 1.0x | unchanged |
| | LLVM | 0.523 | 0.524 | 1.0x | unchanged |

`Baseline` times did not change. The column sum's terms lie 16 KiB apart, so
memory, not the chain of additions, sets its time. Split, the sum of `exp`
terms measured 0.524 ms in C and 0.538 ms in LLVM, 19% and 3% slower, which is
why such sums stay sequential.

A convolution's sum over its channels, or over channels and kernel taps, ran
slower split. On a Ryzen 7 7800X3D under Windows 11, with clang 23 compiling C
and all 16 threads, three alternating runs at `x` [8,32,32,32], `w`
[64,32,3,3] and padding 1 gave 11.4 to 13.8 ms split against 7.4 to 8.8 ms
sequential for the form `nn::conv2d` had then, which summed 32 channels of
window taps, and 40 to 53 ms against 10.6 to 12.7 ms for one sum over a
window view of the input. Split, that window sum divided its step by 3 and 9
for every term.

`kernel_analysis --size 512` on the CPU, pinned the same way, with 300 samples,
gave these `Default` times in ms, fastest sample / median, each the median of
three alternating runs. `Baseline` did not change.

| Case | Before | After |
|---|---:|---:|
| `norm` | 0.418 / 0.478 | 0.270 / 0.293 |
| `loss` | 0.867 / 0.975 | 0.845 / 0.925 |

The `loss` row sums still add `exp` terms sequentially; its label sum and
batch sum split.

A hand-written row sum in the generated C's style, compiled with the JIT's
flags, set the threshold and lane count. Eight lanes ran a row of 24 terms
faster than a sequential sum with both compilers. At 16 terms they ran as fast
with GCC and 12% slower with clang. At 1024 terms they ran 4.8 times as fast
with GCC and 4.0 times with clang. 16 or 32 lanes gained at most another 14%
there, but with GCC ran rows of 64 terms 14% and 53% slower than 8 lanes.
Adding the partial sums in neighbouring pairs, `(s0 + s1) + (s2 + s3)`, slowed
clang's 1024-term rows from 0.40 to 0.54 ms per 4M terms.

Matmul times did not change: `Default` generates the same source as before.
A 1024x1024x1024 matmul takes 402 ms in C and 282 ms in LLVM on one core
(5.3 and 7.6 GFLOP/s). A hand-written matmul with K split into 2, 4 or 8 lanes
ran at 1.0 GFLOP/s, as fast as the `Baseline` loop and 5 times slower than
block8. PyTorch was not installed on this machine, so there is no comparison
with it here.

## CPU output lanes

A sum of products often has a factor that is the same for every output along
one axis. A convolution's window of the input is the same for every output
channel, and in `sum(a * b, {2})` of `[B,M,K,1]` and `[B,1,K,N]`, `a` is the
same for every column. `Default` and `Fast` give such a C or LLVM sum or mean
an [`Unroll`](#loop-transformations) along one output axis: one step loop
computes 8 neighboring outputs, or lanes, along that axis where 8 divides it,
and else 4. Each lane keeps its own accumulator, starts from
+0 and adds its terms in the scalar order, so its bits equal `Baseline`'s. The
native compiler evaluates the part of the operand the lanes share once and
keeps their accumulators in vector registers.

A stage takes lanes when it is a sum or mean of 4 or more terms over axes other
than the trailing ones, with a nonempty output. Its candidates are the output
axes that 8 or 4 divides along which part of its operand, down to the
materialized values, is broadcast; constants count for nothing. Lanes along a
candidate share that part, and evaluate the rest of the operand, the lane
part, once per lane. A fused `pad` in the lane part rules the candidate out,
because each lane then tests its own coordinates and loads conditionally; a
pad the sum reads more than once per element is
[stored first](#reduction-prologues) and is no longer fused. The stage takes
the innermost candidate whose lane part calls no math library function, such
as `exp` or `tanh`, else the innermost candidate. The innermost axis reads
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
copies to the native compiler, which merges LLVM's `exp` intrinsics but not C
math library calls. So with C a math library call in the shared part still runs
once per lane: the C kernel of the first sum calls `expf` 16 times per 8 lanes,
and its LLVM kernel 9 times.

With C, 8 lanes along the columns of a padded window sum with 6 output
channels, `x` `[8,32,32,32]` or `[1,64,56,56]`, ran 1.1 to 1.6 times slower
than none. LLVM ran them 1.6 to 1.7 times as fast as none, and 4 lanes ran as
fast as none or up to 2.9 times as fast on both, which the rule does not model.

Sums over trailing axes take [split sums](#cpu-split-sums) or stay
sequential: lanes along the rows of `sum(x * v, {1})`, `x` `[65536,16]`, ran
6% to 19% slower than one sum. `Baseline`, assembly and CUDA never take
lanes, and WebGPU takes [output blocks](webgpu.md#output-blocks) of its own.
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
run along the flat output. Validation rejects lanes on assembly and CUDA and
on stages without a matmul or reduction.

### Output lane measurements

These ran on 2026-11-09 on an AMD Ryzen 7 7800X3D (8 cores, 16 logical
processors) under Windows 11, with clang 23.1.4 compiling the generated C and
LLVM IR and the library built in Release with MSVC 19.44. Each run was its own
process: it compiled the kernel with `Default`, ran it 3 times, timed 15
samples of `Kernel::run_into`, each of enough calls to last about 20 ms, and
took the median sample. A round ran every workload once with the build before
this change and once with the build after it, in a shuffled order. Each row is
the median of 5 rounds, or of 15 where rounds disagreed by more than 10%. Every
output matched a float64 reference within a relative error of 1e-4, and both
builds wrote the same bits. Other processes kept a median of 0.7 and at most 6
logical processors busy. Every workload but the last three adds a bias. The
`nn::conv2d` rows here and below measured its form at the time, a sum over
input channels whose terms each added one channel's 3x3 window products. It
has since become the window sum of a stored padded input.

Against that taps form, `nn::conv2d` with a bias runs 1.06 to 1.67 times
slower on the CPU at the three shapes below, under `Default` and `Baseline`,
and 1.2 to 7 times as fast as the conv2d of #65, before index folding,
prologue fusion and lanes (median of 7 interleaved rounds, C on 16 threads).
Each output is now one chain of `C * kH * kW` dependent additions, where the
taps form chained only its `C` channel totals and added each channel's 9
products in a chain of their own, which is the likely cost (inferred, not
profiled); the one sum is the order
[convolution](operations.md#convolution-and-pooling) documents. On the RTX
5070 it runs within 4% of the taps form and 1.2 to 2.2 times as fast as #65's.
The ResNet layer, `x` [64,512,28,28] by `w` [512,512,3,3], whose products the
taps form could not hold, runs on CUDA in 253 ms with 210 MiB of scratch;
#65's conv2d ran it as one matmul per kernel tap in 137 ms with 2.2 GiB.

C, with the library's default 16 threads:

| Workload | Before (ms) | After (ms) | Speedup | Lanes |
|---|---:|---:|---:|---|
| `nn::conv2d`, `x` [8,32,32,32], `w` [64,32,3,3], padding 1 | 7.39 | 1.87 | 4.0x | 8 along positions |
| `nn::conv2d`, `x` [1,64,56,56], `w` [64,64,3,3], padding 1 | 6.26 | 1.38 | 4.5x | 8 along positions |
| `nn::conv2d`, `x` [1,3,32,32], `w` [16,3,3,3], padding 1 | 0.058 | 0.044 | 1.3x | none, 3 terms |
| Window sum, `x` [8,32,32,32], `w` [64,32,3,3] | 8.21 | 3.85 | 2.1x | 8 along channels |
| Window sum, `x` [1,64,56,56], `w` [64,64,3,3] | 6.28 | 2.84 | 2.2x | 8 along channels |
| Window sum, `x` [1,3,32,32], `w` [16,3,3,3] | 0.057 | 0.040 | 1.4x | 8 along channels |
| Window sum of a stored padded `x` [8,32,34,34], `w` [64,32,3,3] | 7.05 | 1.93 | 3.7x | 8 along columns |
| Window sum of a stored padded `x` [1,64,58,58], `w` [64,64,3,3] | 6.25 | 1.33 | 4.7x | 8 along columns |
| Window sum of a stored padded `x` [1,3,34,34], `w` [16,3,3,3] | 0.050 | 0.044 | 1.1x | 8 along columns |
| `sum(a * b, {2})`, [8,64,64,1] by [8,1,64,64] | 0.104 | 0.035 | 3.0x | 8 along columns |
| `sum(a * b, {2})`, [4,128,256,1] by [4,1,256,128] | 1.03 | 0.181 | 5.7x | 8 along columns |
| `sum(x * v, {0})`, `x` [1024,4096], `v` [1024,1] | 1.08 | 0.128 | 8.5x | 8 along columns |

After the change, each process ran the second batched sum in about 0.18 or
0.22 ms, at any load. On one thread, the laned sums ran 2.7 to 9.7 times as
fast with C and 2.5 to 9.2 times as fast with LLVM, whose kernels always run on
the calling thread, except the 3-channel window sum of a stored input, which
LLVM ran as fast within noise. The 3-channel `nn::conv2d` stayed scalar. LLVM
ran it in the same time before and after, and C 4.7 times as fast on one
thread, from the load change below.

Before this change, a C load of an index plus a constant, which is how a lane
reads its own factor, added the constant to an `int` and sign-extended the
sum, so clang could not fold the constant into the address. C now renders such
a load as `buf[(long long)x + c]`, which never forms an out-of-range pointer;
LLVM IR already indexed in 64 bits. With the `int` add, the laned
`nn::conv2d` and window-sum kernels of `x` [8,32,32,32] took 1.7 to 2.2 times
as long, and the laned batched and column sums as long. Stages without lanes
ran as fast or faster, with the same bits. The scalar 3-channel `nn::conv2d`
gained most, because clang vectorizes its stage only with the 64-bit add: its
compiled kernel has 34 packed multiplies against 2. Each ratio below is the
median of 15 rounds, each of which timed both renderings of one `Default` plan
back to back in one process:

| Workload, C | New / old, 16 threads | New / old, 1 thread |
|---|---:|---:|
| `relu(x * y + z) * 0.5 - y`, `x` and `y` [1024,4096], `z` [4096] | 1.00 | 1.00 |
| `matmul` of [256,48] and [48,256], scalar | 1.00 | 0.98 |
| `sum(x, {1})`, `x` [1024,4096], split | 1.00 | 1.00 |
| `nn::avg_pool2d`, `x` [8,32,32,32], 3x3, stride 1, padding 1 | 0.96 | 0.88 |
| Gradient of `sum(y * y)` for that average pool | 0.97 | 0.95 |
| `nn::max_pool2d`, the same | 0.97 | 0.98 |
| Gradient of `sum(y * y)` for that max pool | 0.99 | 0.98 |
| Gradient of `sum(y * y)` for a slice `y` of `x` [8,32,34,34] | 1.00 | 1.00 |
| `nn::conv2d`, `x` [1,3,32,32], `w` [16,3,3,3], scalar | 0.84 | 0.21 |

Sums over a stored padded input gain more than the window sum over a pad read
in place, because their lanes read neighboring positions of the padded input
with vector loads and multiply them by one broadcast weight, so each step is
vector loads, multiplies and adds. The window sum's lanes along channels share
the window but read their weights `C * kH * kW` floats apart, 288 for `x`
[8,32,32,32], so each tap gathers eight scalar loads into two vectors with
shuffles before multiplying them by the broadcast window value.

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
[`benchmarks/2026-11-10-embedding-backward`](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-10-embedding-backward).

An iteration reads and rewrites only its own slice of the stage's output. The
IR verifier checks this: such an access must follow the loop that copied the
slice, and its index must be the slice's start plus an offset that stays
inside the slice. The C runtime can therefore split iterations across
[threads](#cpu-threads). An axis-0 scatter still runs on one thread, because
it has one slice. A scatter of a few rows into a large table copies the table
on one thread, where the scalar form split its work across threads. CUDA
runs a [CUDA scatter](#cuda-scatters) instead. WebGPU keeps the scalar form,
one thread per table element. Both reject `CpuScatter`. Forcing `Scalar` on a
C, LLVM or assembly plan gives the per-element form back.

## CUDA scatters

`CudaScatter` (`cuda_scatter`) is rendered from the stage plan, like a tiled
matmul, and its linearized stage stays the scalar per-element program.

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
`scatter_add` stage, including the table gradient of `gather`, takes
`CudaScatter` when its rows are at least 8 wide, or 2 to 7 wide with width x
ids of at least 256. Other scatters keep the scalar stage, with the reason
`scalar scatter: rows below the CUDA scatter threshold`. On a row of one
element, a warp compares as many ids as the per-element threads, and its copy
is less coalesced.

**Checks.** The runtime's launch check counts the warps from the plan, so a
CUDA scatter launch needs its plan. CPU backends and WebGPU reject
`CudaScatter`; WebGPU keeps the scalar form. An explicit plan may force
`CudaScatter` on any scatter.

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
[`benchmarks/2026-11-10-embedding-backward`](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-10-embedding-backward).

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

## CUDA reduction launch selection

CUDA `Default` selects a `CudaReduction` layout for strict sum and mean with
nonempty outputs and nonempty reduction domains. A reduction with one output,
such as a loss, gets staged4096 (`output_block = 1`, `reduction_chunk = 4096`)
at every term count and axis layout, with a materialized or fused producer.
Others with materialized inputs get 32-thread scalar blocks up to an output
limit that depends on the reduction's layout and term count.

| Reduction | Maximum outputs for scalar32 |
|---|---:|
| Contiguous suffix, at least 64 terms | 65,536 |
| Strided, at least 64 terms | 4,096 |
| Fewer than 64 terms, any axis layout | 1,024 |

Contiguous reductions have adjacent reduction axes and only singleton dimensions
after the last axis. Prefix, middle and nonadjacent axes use the strided rule
otherwise. Larger outputs retain 256-thread scalar blocks. Empty outputs emit
no launch, and empty domains retain scalar constant lowering.

The named constants in `src/compiler/schedule.cpp` come from perf scout's 2026-10-29
sweep on lyrica at `d6b268b`. The contiguous limit of 65,536 is a **LOWER BOUND**
on the crossover, the edge of the tested range, not a measured crossover.
32-thread blocks still won there. The 1,024 short-reduction limit remains
conservative. `cuda_strided_tree_output_limit` also stays at 1,024; strided
min-tree results became mixed beyond that, and Fast sum/mean trees were not
measured. The 32x32 shared tile remains an explicit candidate.

The 32-thread variant changes launch geometry only. It uses the same scalar
source, accumulation order and mean division, including fused reduction
epilogues. Producer fusion is selected separately as described under
[Reduction prologues](#reduction-prologues). `Baseline`, CPU schedules and the
min/max and `Fast` tree selection policies keep their previous behavior.

The staged4096 variant changes the source, not the arithmetic. Warps 1 to 7
load each chunk of 4,096 terms into one of two shared buffers while thread 0
adds the previous chunk with `__fadd_rn`, from the same `+0` accumulator and in
index order. Thread 0 then runs the same mean division and fused epilogue, so
results equal `Baseline` bit for bit.

Measured on an RTX 5070 (driver 610.88, CUDA 13.3, MSVC 19.44 Release) with
`kernel_analysis --cuda --require --case loss --size N`, built at `main` `cb493f5`
(before) and with staged4096 (after), 5 alternating processes per side and 100
samples per process (200 below N=256). Values are device-resident GPU medians of
the whole loss in ms, with the run range in parentheses:

| Loss size (terms) | Before | staged4096 |
|---|---:|---:|
| N=512 (262,144) | 1.658 (1.654–1.659) | 0.621 (0.619–0.621) |
| N=256 (65,536) | 0.423 (0.422–0.424) | 0.166 (0.165–0.167) |
| N=128 (16,384) | 0.115 (0.115–0.116) | 0.053 (0.053–0.053) |
| N=64 (4,096) | 0.038 (0.038–0.056) | 0.024 (0.023–0.026) |
| N=32 (1,024) | 0.019 (0.019–0.020) | 0.015 (0.015–0.015) |
| N=16 (256) | 0.026 (0.026–0.040) | 0.025 (0.024–0.026) |
| N=8 (64) | 0.020 (0.020–0.021) | 0.020 (0.020–0.021) |
| N=4 (16) | 0.020 (0.020–0.023) | 0.020 (0.020–0.020) |
| N=2 (4) | 0.020 (0.020–0.025) | 0.020 (0.020–0.025) |

Before used scalar32 from 256 terms and a fused scalar256 thread below that.
staged4096 was no slower beyond run-to-run spread at any measured size, so
`Default` uses it at every term count; sums of 1 to 3 terms were not measured.
The other `kernel_analysis` workloads have no one-output sum, and their times
did not change. Thread 0's dependent `__fadd_rn` chain sets a floor: a separate
add-chain microbenchmark measured about 4 cycles per add, about 0.40 ms for
262,144 terms. The staged sum stage takes 0.607 ms at N=512; the remaining
0.2 ms has not been profiled.

## Explicit CUDA reduction schedules

The three layouts use `ScheduleKind::CudaReduction` with zero tile fields. They
require a nonempty output and a positive reduction count. Chunk0 and chunk32
require a materialized reduction input; staged4096 also accepts a fused
producer. All four reduction kinds are supported. Chunk0 and staged4096 support
same-shape reduction epilogues; chunk32 requires an unfused REDUCE stage.

| `output_block` | `reduction_chunk` | Legal input layout | Physical threads per block | Dynamic shared bytes | Execution |
|---:|---:|---|---:|---:|---|
| `32` | `0` | Any nonempty reduction, including nonadjacent axes | 32 | 0 | The same generated scalar code as `Scalar`, with a smaller CUDA thread block |
| `32` | `32` | Adjacent reduction axes with trailing dimension product 1 | 256 | 4224 | Load 32 outputs by 32 consecutive terms into `float tile[32][33]`, then update each output sequentially |
| `1` | `4096` | Any nonempty reduction, including nonadjacent axes | 256 | 32768 | One block per output. Warps 1 to 7 load chunk c+1 into one of two 4,096-float buffers while thread 0 adds chunk c in index order, with one barrier per chunk |

The chunk32 condition includes suffix reductions and axis intervals followed
only by size-1 dimensions. Prefix or middle reductions with a trailing product
larger than 1 are not legal for chunk32. Each layout launches
`ceil(output_numel / output_block)` blocks. For chunk32, all 256 physical threads
cooperate in loading; at most 32 owner threads perform the arithmetic. Each owner
consumes valid terms in ascending order across chunks. Padding is never
accumulated, and all threads reach both barriers. For staged4096, every thread
reaches every chunk's barrier and only thread 0 adds. There is no parallel
reduction tree, shuffle sum or cross-thread accumulation.

For a known suffix reduction, generate source and launch metadata together:

```cpp
#include "intellect.hpp"
#include "backends/cuda/render.hpp"
#include <iostream>
#include <memory>
#include <utility>
#include <vector>

int main() {
    auto x = std::make_shared<Tensor>(std::vector<int>{33, 65}, std::vector<float>(33 * 65, 1.0f));
    auto generated = generate(sum(x, std::vector<int>{1}), {genType::CUDA});
    auto &stage = generated.plan.stages.at(0);
    stage.schedule = {ScheduleKind::CudaReduction, 0, 0, 0, 32, 32};
    stage.reason = "explicit 32x32 tile suffix reduction";
    auto code = generate_cuda(generated.plan, generated.kernel_name);
    generated.source = std::move(code.source);
    generated.launches = std::move(code.launches);
    std::cout << generated.source;
}
```

Use `reduction_chunk = 0` for the smaller-block scalar variant, or
`output_block = 1` with `reduction_chunk = 4096` for the staged variant. Do not edit
`launches` by hand. `generate_cuda` rejects illegal layouts and noncanonical
fields. To execute, pass the regenerated `GeneratedKernel` to
`CudaJitKernel::compile`; the runtime requires its plan for `CudaReduction` and
checks launch geometry against it. Empty-domain sums/means retain their scalar
constant lowering. An empty min/max reduction domain remains an error.

## CUDA tree reductions

A CUDA reduction whose nest has [`Group` axes](#groups) is a tree: it spreads
each output's terms over 32 to 1024 lanes, folds them with warp shuffles, and
can split a wide output across up to 32 blocks. The
[CUDA guide](cuda.md#tree-reductions) has the groups, launch geometry, numerics
and automatic policy. `Default` selects it for min/max, whose
result stays bit-identical; `Fast` also selects it for sum and mean. Request it
explicitly with `tree_reduction_schedule(threads, blocks)` from `compiler/schedule.hpp`:

```cpp
auto generated = generate(sum(x), {genType::CUDA});
auto &stage = generated.plan.stages.at(0);
stage.schedule = tree_reduction_schedule(1024, 8); // group(1,32)+group(1,32)+group(1,8)
stage.reason = "explicit split tree sum";
auto code = generate_cuda(generated.plan, generated.kernel_name);
generated.source = std::move(code.source);
generated.launches = std::move(code.launches);
```

`kernel_analysis --cuda` reports a `fast` variant next to `baseline`, `default`
and `default-reuse`; see [kernel analysis](kernel-analysis.md).

Measured on an RTX 5070 (driver 610.88, CUDA 13.3, MSVC Release) with
`kernel_analysis --cuda --size 512`, 100 interleaved samples, before
[row groups](#cuda-row-groups) replaced these Default and Fast plans. Values are
device-resident GPU execution medians in ms:

| Case | Baseline | Default | Fast |
|---|---:|---:|---:|
| loss | 1.766 | 1.723 | 0.057 |
| norm | 0.115 | 0.115 | 0.027 |
| attention_exp_log_softmax | 0.431 | 0.297 | 0.252 |

Per stage, the loss's full sum over 512x512 terms fell from 1.640 ms on one
thread to 0.008 ms as a 32-block split of 1024 lanes. Row max over 512 terms fell
from 0.050 to 0.004 ms in Default, and row sums and means from about 0.050 to
0.007–0.010 ms in Fast. At N=256 the loss went from 0.483 to 0.058 ms. The
short tree stages have p95 times near 0.03–0.04 ms, so compare medians.
Attention's Default gain over Baseline also includes its existing matmul tiles.

## Bounded opt-in tuning

`CudaJitOptions::tune.enabled` explicitly enables runtime comparison of two
existing strict matmul schedules. Source-only `generate` never tunes, needs no
GPU, and has no tuning option. `GenerateOptions`, the `Default` schedule
and its conservative automatic threshold are unchanged. Tuning does
not rerun graph optimization, change fusion or partition stages. Fixed reduction
schedules remain exactly as requested.

The two candidates set every eligible matmul stage to scalar or a strict tile.
The tiled candidate keeps a 64x64 register tile where the requested plan has
one, keeps a tile the requested plan writes
[as transformations](#blocks-and-shared-tiles), whatever its size, and uses
tile16 for every other eligible stage.
Eligibility follows explicit tile legality, not the automatic crossover threshold.
It includes small, batched and broadcast rank-at-least-two matmuls with positive
K and nonempty output. Vector, zero-K and empty matmuls remain as requested.
An originally mixed requested plan remains an unmeasured fallback. This is not a
search over tile sizes, fusion strategies or reassociated numerical modes.

The [CUDA guide](cuda.md#optional-autotuning) has a complete executable snippet,
state descriptions and the finite `cuda_tuning.cpp` command. That example
uses a 5000 ms budget to make a bounded first attempt easier to observe. The API
still defaults to disabled tuning with a 250 ms budget. The valid range is
0 through 5000 ms even when tuning is disabled.

### Timing and selection

A miss compiles the requested fallback and returns `Pending`. The first execution
that passes ordinary argument validation may compare candidates. Invalid arguments
do not consume the attempt. The active optional timer starts after mandatory
input admission and upload. It includes additional generation, compile/load,
allocation, snapshot copies, validation, warmups, samples and discardable cleanup.
It excludes idle time before that call and the final requested execution. The
runtime checks between blocking operations, but cannot hard-interrupt an NVRTC or
GPU call. A step can exceed the budget before returning. The runtime then stops
further optional work, drains and cleans up, and uses fallback. This is a
cooperative work budget, not a wall-time deadline.

The no-throw executable swap is the commit point. Trial allocations and the
losing candidate module are drained and released, then the final budget and
context health checks run, all before the swap. Expiry before the swap keeps the
requested fallback. Retiring the obsolete fallback after a successful swap is
mandatory cleanup outside the optional budget and cannot roll back. On success,
`CudaTuneInfo::elapsed_ms` stops at the commit point. The whole first call also
includes that retirement and the final requested execution. Cache insertion waits
until retirement and health checks succeed. Fatal errors still propagate.

Both candidates must pass private bitwise/NaN output validation, guard checks and
exact input-preservation checks before timing. The private scalar reference uses
distinct scratch. If `reuse_scratch=true` changes either measured allocation
mapping, that mapping also needs separate validation against the distinct
reference. Trials never write the caller's output. They never replace the final
execution with a trial result.

One untimed warmup runs scalar then tile16. Three timed rounds alternate tile/scalar,
scalar/tile, tile/scalar. GPU events cover all selected stages as one resident
execution, excluding allocation, copies and comparisons. Medians select tile16
only if it improves on scalar by at least 1%. Ties and smaller improvements select
scalar, with explicit handling for zero medians. Neither candidate is required to
win on a particular GPU. NaNs, signed zeros, subnormals and ascending-K separate
multiply/add retain the strict numerical contract.

`CudaTuneInfo` reports the actual state, successful sample medians/counts, extra
candidate compiles, validation runs, active elapsed time, over-budget flag and
reason. Failed/incomplete attempts discard partial measurements and do not cache
a winner. Terminal `Fallback` does not retry on later calls of the same object.
Busy devices, admission limits and recoverable optional compiler/allocation errors
are not proof that a requested kernel is invalid. Fatal driver/context poison is
still an error; it propagates instead of silently selecting fallback.

Ordinary `CudaTimings::nvrtc_ms` and `module_load_ms` describe the initial ordinary
compile/load. Optional candidate work is separate in `CudaTuneInfo`. Per-run
allocation/upload/execution/download timings describe only the final requested
execution. A whole first-call wall timer can include tuning and thus differ
substantially from those ordinary timings. Do not add component medians and call
the result a measured wall time.

### Decision cache identity and lifetime

The cache is process-local and contains decisions, not graphs, input owners,
values, source, PTX, modules, contexts or device buffers. It retains at most 64
decisions within 1 MiB of accounted storage, with LRU eviction. In-flight key
reservations also count toward the storage bound and are limited to 64. A full
canonical key is at most 64 KiB. Hashes only choose a bucket; complete byte
comparison decides identity, including under hash collisions.

Identity includes ordered graph operations and edges, shapes/dtypes, exact
constant bits, normalized reductions, distinct input identities and multiplicity,
logical buffers, stage partition/fusion, fixed schedules and complete original
fallback schedules. It also includes serializer/numerical/planner/pass/codegen/
candidate/allocator versions, a folding-sensitive host build fingerprint, actual
NVRTC and driver versions, compute target and device limits/UUID, and the exact
NVRTC options. `reuse_scratch` is part of the key because it changes the measured
allocation configuration. Verification with tuning enabled does not itself enable
scratch sharing when that flag is false.

Input values, Tensor/IOp pointers, source text, kernel/entry names and host/device
addresses are not keys. Budget, `reuse_device_buffers`, replacement ownership and
context handles are not keys either. A fresh equivalent graph with other values,
a different kernel name and a new context on the same compatible device can use
a retained decision. Changing constants embedded in the graph is different from
changing ARRAY values and does change identity.

Cache lookup occurs at compile time. A hit regenerates and checks the selected
plan and launches, then performs the ordinary selected-module NVRTC compile/load.
It avoids extra candidate compiles, validation, warmups and samples. Its
`measurements` vector is empty because that object did not measure candidates.
A cache hit is not a compiled-module cache or a free compile.

A miss acquires no lease until the first admitted execution. At most one tuning
session per device UUID may hold a nonblocking lease, even across different
context owners. A busy device, duplicate in-flight key or newly published decision
causes that already-Pending object to use fallback without waiting or retrying.
A future compile can hit the new decision. Failed, incomplete, mismatching or
over-budget comparisons never publish. Retention is bounded, so even a measured
result does not promise a later hit.

### Fixed optional-work bounds

| Resource | Maximum |
|---|---:|
| Measured candidates | 2 |
| Extra candidate NVRTC compiles | 2 |
| Live modules, including fallback | 3 |
| Warmups plus timed runs | 1 + 3 per candidate, 8 total |
| Validation executions | 4 |
| Total trial executions, excluding final requested call | 12 |
| Launches per candidate | 64 |
| Candidate source, bounded while emitting | 2 MiB |
| Canonical semantic key | 64 KiB |
| Tune-only device workspace, including guards/private inputs/outputs/scratch | 64 MiB |
| Tune-only host staging | 64 MiB |
| Cache decisions / accounted storage | 64 / 1 MiB |
| Cooperative active-work budget | 0 through 5000 ms, default 250 ms |

Ordinary compilation and execution can still handle a valid kernel that exceeds
optional admission bounds. A valid manual source modification or missing plan
remains on the supported ordinary path; it does not authorize candidate tuning.
Malformed metadata remains an error. No trial workspace is retained after an
attempt. Successful selection replaces executable metadata and scratch planning
together. Fetch `generated()` and `scratch_info()` references, including their
interiors, after the first opt-in call because selection can invalidate earlier
references.

This section specifies behavior and limits, not new measured speedups. The
historical benchmark tables below remain unchanged. Use the finite example for
diagnostics, not as a representative benchmark capture.

## Schedule search

`search_schedule` measures a kernel's plan against other schedules for its
stages and returns the fastest one it found. It runs on the CPU (C and LLVM)
and on CUDA, takes a time budget, and stores what it selects on disk. Results
do not change: every plan it tries computes the requested kernel's bits.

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
`Kernel::compile` gets. `options.graph` and `options.cuda.tune.enabled` are
rejected. [examples/basics/schedule_search.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/basics/schedule_search.cpp)
runs a search on the CPU and needs no GPU:

```sh
intellect examples/basics/schedule_search.cpp
```

The search starts from the plan it is given. It keeps that plan's stages, the
fusion among them and the buffers, and changes only each stage's
`StageSchedule`. To search from fused stages, generate with
`ScheduleMode::Default`; to give the search the most room, generate with
`ScheduleMode::Baseline`, where every stage is scalar.

### Candidates

`schedule_candidates(plan, stage, backend)` lists the schedules one stage may
take while the others keep theirs: the stage's own schedule first, then every
entry of the table below that `validate_plan` accepts in that plan. It needs no
compiler or device.

| Stage | C and LLVM | CUDA |
|---|---|---|
| Matmul | scalar, output block of 4, 8, 16 or 32 lanes | scalar, 16x16x16 tile, 64x64x16 tile |
| Reduction | scalar, 4 or 8 output lanes along each output axis that count divides | scalar, the scalar32, tile32 and staged4096 layouts, and for min and max trees of 32, 256 and 1024 threads, the last also split over 8 and 32 blocks |
| Scatter | scalar, by id position | scalar, by table row |
| Row group | | 32, 64, 128 or 256 threads per block |

No candidate reassociates. A stage whose own schedule does, namely a
[CPU split sum](#cpu-split-sums), a CUDA tree sum or mean, or a tree row
group, has no other candidate and keeps its schedule; `reassociates(stage)`
tells. Assembly stages have only the scatter candidates, and WGSL stages none,
so a WGSL kernel comes back unchanged.

### Search, checks and timing

The search is a beam search over the stages, in order of decreasing work
(outputs times matmul K or reduction terms). For each stage it builds one batch:
the requested plan, and every plan it kept so far under each candidate of that
stage. It measures the batch together, keeps the `beam` fastest plans (2 by
default) and moves to the next stage. A beam of 1 fixes each stage's fastest
schedule before looking at the next. A wider beam also follows plans that
were slower so far, at the cost of more trials per stage.

Each new plan is rendered and compiled like any other kernel, then run twice
on the values the kernel's input tensors hold, into an output filled with a
different value each time. A plan is rejected when any output element differs
from the requested kernel's in any bit (two NaNs compare equal), which also
catches an element it did not write. A plan that fails to render or compile is
rejected too. Rejected plans are counted in `ScheduleSearch::rejected` and never
selected. The requested kernel must pass the same two runs, or the search
throws.

A batch is timed in three rounds, each visiting the plans in rotated order. A
sample repeats a run until the fastest plan's sample lasts about 2 ms, and a
plan's time is the median of its three samples. CPU plans are timed by the
clock around `Kernel::run_into`, on the current
[CPU thread count](#cpu-threads); CUDA plans by the GPU time of their launches
on device buffers (`CudaTimings::execution_ms`), without transfers. The
selection is the fastest plan of the last batch if it took at most 98% of the
requested plan's time in that same batch, and the requested kernel otherwise.
`requested_ms` and `selected_ms` report those two times.

`budget` (10 s by default) bounds the time spent compiling and measuring. It
is checked before each compile and each timing round, so a search overruns it
by at most one of those. When it runs out, the unfinished batch is dropped, the
selection so far stands, and `complete` is false. A budget of 0 returns the
requested kernel without compiling anything.

Trials are hidden from `intellect inspect`, `profile` and `bench`; the kernel
compiled from the selection is captured as usual.

### Cached selections

A complete search stores its selection in `cache_directory`, by default
`schedules` beside the [JIT module cache](api.md#module-cache). The next
search for the same workload on the same device applies the record without
compiling or running anything and reports `cache_hit`. The key covers:

- the requested kernel's source, which holds every shape, constant, stage and
  requested schedule, and its backend
- on the CPU, the processor's model (its brand string on x86; elsewhere only
  the architecture), the thread count and the JIT compiler's path, size and
  modification time
- on CUDA, the device's name
- the intellect version

Input values are not part of the key. A record is applied only if every
schedule in it is one of its stage's candidates, so a damaged or outdated record
can never select a schedule the search would not have measured; such a record
is searched again and replaced. An unfinished search stores nothing. An empty
`cache_directory` disables the cache, and cache errors never fail a search.

### Measured selections

What the search selected on one machine, from
[benchmarks/2026-11-12-schedule-search](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-12-schedule-search):
Ryzen 7 7800X3D, RTX 5070 (driver 595.99.02, CUDA 12.8), a Release build with
GCC 15.2.0 compiling C kernels and clang 21.1.8 compiling LLVM kernels, cache
off, nothing else running. Times are the search's own medians in ms per run,
from the first of two runs. The second selected the same schedule in every
row, and every time in this table differs by at most 3% between the runs.

| Requested plan | Requested | Selected | Requested ms | Selected ms |
|---|---|---|---:|---:|
| C `Baseline` matmul 512^3, 1 thread | scalar | block of 8 | 208.9 | 39.83 |
| C `Baseline` matmul 512^3, 16 threads | scalar | block of 8 | 11.85 | 4.832 |
| LLVM `Baseline` matmul 512^3 | scalar | block of 8 | 220.3 | 18.15 |
| LLVM `Default` matmul 300x17x300 | block of 4 | scalar | 0.1308 | 0.0841 |
| LLVM `Default` matmul 24^3 | block of 4 | block of 8 | 0.00137 | 0.00102 |
| C `Baseline` conv2d [8,16,32,32], 3x3 to 32 channels, 1 thread | scalar | 8 output lanes | 14.66 | 4.653 |
| CUDA `Baseline` matmul 1024^3 | scalar | 64x64x16 tile | 1.197 | 0.2764 |
| CUDA `Default` matmul 256^3 | scalar | 16x16x16 tile | 0.0213 | 0.0173 |
| CUDA `Baseline` max over rows of [4096, 1024] | scalar | tree of 32 threads | 0.0954 | 0.0108 |
| CUDA `Baseline` matmul [12,256,64] x [12,64,256] | scalar | 64x64x16 tile | 0.0501 | 0.0152 |

Where `Default` already picks the schedule the search finds (C and LLVM matmul
512^3, CUDA matmul 1024^3, the CUDA max and the batched matmul), the search
returned the requested kernel. The two LLVM `Default` rows are shapes where
the fixed [block table](#cpu-matmul-selection) picks a block that is slower
than another schedule on this machine. A search of one matmul stage took 0.02
to 1.8 s, most of it running the scalar candidate.

### Limits

- The search covers one `GeneratedKernel`. Programs, `jit()` functions and
  resident training steps are not searched.
- Partition and fusion are fixed by the requested plan; the search does not
  compare `Baseline` stages with `Default` stages.
- Candidates that reassociate are never tried, so the search does not choose
  between a strict and a split or tree sum.
- Times come from the input values present at the search. A kernel whose cost
  depends on its values, such as a scatter, may be measured on unrepresentative
  ones.
- The older [bounded opt-in tuning](#bounded-opt-in-tuning) is separate: it
  compares two matmul schedules inside a CUDA kernel's first run and keeps its
  decisions in memory.

## CPU schedule benchmark

`example_cpu_schedule_bench` builds a finite public-API latency benchmark. It
needs a native JIT compiler, but no CUDA toolkit or GPU:

```sh
cmake --build build/ninja-gcc --target example_cpu_schedule_bench --parallel 4
build/ninja-gcc/examples/cpu_schedule_bench.exe --self-test
build/ninja-gcc/examples/cpu_schedule_bench.exe --cc C:/msys64/ucrt64/bin/gcc.exe --clang C:/Users/ijwu3/AppData/Local/Programs/LLVM/bin/clang.exe --output-dir build/cpu-schedule-results
```

Those compiler paths describe the development Windows machine; substitute your
own paths elsewhere. Multi-configuration builds add `Release/` before the
executable name; non-Windows builds omit `.exe`.

- `--backend c|llvm|both` defaults to `both`. Each backend compares `scalar`,
  `block4` and `block8`, output blocks of 4 and 8 lanes
  (`unroll_flat`); there is no CPU `--schedule` option. Block policies
  start from `Baseline` and force every 2D matmul stage that holds one block,
  recording scalar fallback reasons for the others. Reductions run scalar in
  all three.
- The representative suite has 15 workloads covering wide, tall, odd, tiny and
  batched matmul, and suffix, prefix, middle and nonadjacent-axis reductions.
  `--suite smoke` selects 7 smaller workloads; `--case NAME` selects one.
- `--matmul MxKxN` replaces the measured workloads with one positive 2D shape
  and forces all three variants. It bypasses automatic thresholds. It cannot
  be combined with `--case`; `--suite` still selects the untimed special checks.
- Defaults are 3 warmups, 15 rotating samples and `--batch-ms 10`. Calibration
  chooses a common batch size from scalar timing, capped at 4096 calls, for all
  schedules of the case/backend. Each sample reports milliseconds per public
  `JitKernel::run_into` call, including validation, per-call scratch allocation
  and the native call. It is not kernel-only time or concurrent throughput.
- Output checking occurs outside each timed batch. Untimed special-value checks
  cover tails, ordered recurrences, separate rounding, subnormals, infinities,
  NaNs and signed zeros. Min/max additionally compare exact bits with scalar.
  `--verify-corpus` adds applicable shared cases with both optimize settings.
- `config.json` uses CPU schema version 1 and records policies, plans and
  compiler arguments. Generated `.c`/`.ll` sources, `summary.csv`, `samples.csv`
  and `special.csv` are retained, plus `corpus.csv` when requested. Reference,
  code generation, compilation and first-call costs are separate from steady
  per-call latency. Use explicit `--cc` and `--clang` paths for provenance.

The continuous matmul throughput examples are separate and unchanged. See
[matmul benchmarks](benchmarks.md) for their timing scope.

## Representative CUDA benchmark

`example_cuda_bench` is a finite NVRTC/driver benchmark. Schedules are a
separate axis from `--mode` (explicit allocation versus default buffer reuse):

```sh
cmake --build build/cuda-msvc --config Release --target example_cuda_bench --parallel 4
build/cuda-msvc/examples/Release/cuda_bench.exe --self-test
build/cuda-msvc/examples/Release/cuda_bench.exe --require --schedule all --output-dir build/bench-results
build/cuda-msvc/examples/Release/cuda_bench.exe --require --schedule reductions --output-dir build/reduction-results
```

- `--schedule baseline|default|tile16|scalar-reduction|scalar32-reduction|staged32-reduction|all|reductions|LIST`
  defaults to `baseline`, so an unqualified run measures the scalar schedule.
  `LIST` is comma-separated. Unknown, duplicate or empty names exit 2.
  `all` still means only `baseline,default,tile16`; use `reductions` for
  `default,scalar-reduction,scalar32-reduction,staged32-reduction`.
- `--mode both|allocate|reuse` defaults to `both`. `allocate` sets
  `reuse_device_buffers=false`; `reuse` is the API default.
- `default` is `ScheduleMode::Default`. `tile16` starts from the `Default`
  plan and forces 16x16x16 on every legal matmul stage. Illegal stages stay
  scalar and their reason gains `; tile16 not legal: ...`.
- `scalar-reduction`, `scalar32-reduction` and `staged32-reduction` start from
  `Default`, leaving partitioning and matmul choices unchanged. They force
  scalar256, chunk0 or chunk32 respectively. Scalar256 also supports fused
  prologues and empty domains. When chunk32 is unsupported, it retains an existing
  `Default` min/max tree. Other unsupported chunk0/chunk32 stages use scalar256.
  Each fallback records a `<policy> not legal: ...` reason. An unexpected renderer
  rejection fails the benchmark instead of silently relabelling a fallback.
- The representative suite has 40 workloads: the earlier 33 elementwise,
  broadcast, reduction, composed and matmul cases, plus 7 reduction cases for
  long rows, many outputs, prefix/middle layouts, min, mean and max. Matmul
  references keep the host reference's order and rounding. Explicit tile16
  also supports the batched and broadcast matmuls below the
  [batched threshold](#batched-matmuls), which `Default` leaves scalar.
- The defaults are 3 warmups and 15 samples per case, mode and schedule.
  `--suite smoke` runs the first 8 workloads and `--case NAME` selects one.
- Each schedule compiles and takes one checked first call. Warmups and samples
  then rotate, so sample i runs schedule (i+p) mod S at position p. Outputs are
  NaN-poisoned before every call and checked bitwise outside timing.
- Every variant asserts that each nonempty stage maps to a launch with the same
  destination, reads, kind and tile, so a tile label cannot hide a scalar
  fallback.
- Timed rows keep graph optimization on. `--verify-corpus` adds untimed checks
  of every numeric test case for each schedule, both optimize settings and
  both modes.
- `--self-test` needs no GPU. It checks the matmul reference bitwise and the
  selection, legality and canonical geometry of all five policies.

Without CUDA the benchmark exits 77, or 1 with `--require`. Run it with no
other GPU or build work active.

## Resident CUDA benchmark

`example_cuda_residency_bench` is a separate finite executable. Its default run
uses 1 warmup and 3 samples. Use 3 warmups and 15 samples for a longer comparison:

```sh
cmake --build build/cuda-msvc --config Release --target example_cuda_residency_bench --parallel 4
build/cuda-msvc/examples/Release/cuda_residency_bench.exe --self-test --smoke
python tools/run_cuda_test.py --bin-dir .enma/cuda-prereqs/sdk/bin --cache build/residency-driver-cache --hardware --require -- build/cuda-msvc/examples/Release/cuda_residency_bench.exe --require --warmups 3 --samples 15 --output-dir build/residency-run1 --label RTX3060Ti-driver617.42-NVRTC12.8.93-MSVC-Release
```

The `.enma` SDK and label describe the development machine, not a portable toolkit
location or an automatic device query. Substitute your toolkit's runtime binary
directory and accurate label. On a system with runtime libraries already deployed,
run the executable directly. Other multi-configuration builds likewise add
`Release/`; single-configuration builds omit it, and non-Windows builds omit
`.exe`. Run with no concurrent GPU work. Project build/test/capture lanes hold
`intellect-build`. CTest's wrapped smoke test may share the GPU with one other
GPU test, so its timings are not measurements.

The cases are finite and deterministic:

| Case | Normal input shapes | Policies |
|---|---|---|
| `elementwise` | Three arrays of 65537 elements | Baseline scalar `a*b+bias`, with signed zero, subnormal, NaN and separate-rounding probes |
| `matmul-bias` | 65x129 by 129x81, bias 81 | Separate Baseline stages, fused scalar, explicit strict tile16 plus fused bias |
| `row-sum` | 257x513 | Baseline scalar and explicit strict staged32 reduction |
| `nested-sums` | 17x19x23x29 | Baseline, three nested suffix sums followed by multiplication |
| `device-chain` | 257x513 and broadcast multiplier 513 | Two separately compiled Baseline kernels, elementwise then row sum |

`--smoke` uses smaller shapes but retains all cases, policies and allocation
combinations. `--case NAME` selects one case. `--seed N`, `--device N`, `--warmups N`
and `--samples N` set bounded explicit values. `--output-dir` must be new or empty;
without it the executable creates `build/cuda-residency-<timestamp>`. Unavailable
prerequisites return 77, or 1 with `--require`. Invalid CLI values return 2.
`--self-test` checks the exact-bit checker and case plans without NVRTC or a GPU.

Each policy compares all four combinations of `reuse_device_buffers=false/true`
and `reuse_scratch=false/true`. For each combination, the *same compiled kernels*
run through both APIs in the *same explicit context* with identical inputs and
schedules. Host/resident order rotates by sample. Policy and allocation-combination
order is fixed, so this does not isolate every clock/cache effect. Baseline versus
fused scalar isolates fusion, fused scalar versus tile16 isolates tiling, and
scalar versus staged32 isolates the reduction schedule. Residency and scratch
sharing each have their own explicit false baseline.

The host chain binds its second kernel to the actual host output of the first
kernel. It therefore pays the intermediate download on every iteration. With
`reuse_device_buffers=false` it also re-uploads the intermediate; with retention,
the second kernel compares the unchanged intermediate instead.
The resident chain instead passes the caller-owned intermediate device output to
the second kernel. Inputs upload once per case/policy and remain alive across all
allocation combinations. The benchmark checks every stage output against
`tests/support/reference.hpp`, not a generated scalar kernel. Every non-NaN result
must have identical bits, including signed zero and subnormals; any NaN matches
any NaN. Input readbacks also check that kernels did not change external inputs.

`nested-sums` has scratch lifetimes with a last-read strictly before a later
producer. The benchmark reconstructs and records closed producer/read intervals
from emitted launches and fails if no such pair exists. It requires exact source
verification and a reduction in both physical scratch bytes and slot count when
sharing is enabled. It reports `scratch_info` per kernel, including logical and
physical bytes/slots and `verified_access`. These are planned scratch quantities,
not retained-memory telemetry or counts of driver calls.

The standalone artifact format is `intellect-cuda-residency-1`. It is deliberately
separate from the existing CUDA/CPU benchmark manifest schema and validator:

- `config.txt` records argv, seed, device ordinal, label, host compiler/build,
  strict math flags, pairing and timing scope. Record GPU name/UUID, driver and
  NVRTC version in the label or alongside the run; the executable does not query
  these through the public runtime. For a reproducible capture, also save the git
  revision/status and hashes of sources, core library and executable. Rebuild
  after source changes and refuse results if sources change during a capture.
- Generated `.cu` and `.plan.txt` files retain schedules, launch geometry, bindings,
  shapes and per-input FNV-1a fingerprints. The seed regenerates nonconstant
  values. Fingerprints identify inputs, not artifact integrity.
- `summary.csv` reports compile wall/NVRTC/module-load costs separately from the
  checked first call and steady medians. A paired host/resident row repeats the
  same one-time pipeline compilation costs; do not add them twice.
- `samples.csv` retains each timed call and its position. Allocation, upload,
  GPU execution, download and public-call wall time are separate milliseconds.
  Chain GPU time is the sum of per-kernel event intervals, not one GPU event
  spanning the public calls. Wall time includes synchronous public API boundaries.
- `setup.csv` reports independent host-reference generation, code generation,
  caller-owned buffer allocation, one-time input upload bytes/time and final input
  readback/check costs. Buffer allocation can include lazy physical context
  creation. The context-owner creation wall time is in `config.txt`.
- Correctness work stays outside resident call timing. Before each call, output
  poison uploads prevent stale data from passing. After it, every stage output
  downloads and is checked. `check_prepare_ms`, `check_download_ms` and `compare_ms`
  report those costs separately. Host outputs are also poisoned and checked, but
  their ordinary downloads are already in public-call time. These check transfers
  are benchmark overhead, not transfers performed by `run_device`.
- `scratch.csv` reports per-kernel allocation plans for each combination;
  `lifetimes.csv` records the producer/last-read evidence for logical scratch.

The checked first call is not a controlled cold-cache measurement. Alternating
host/device calls share retained private scratch and the driver cache. Resident
wall time is useful for repeated public calls on already uploaded data, but it is
not a transfer-free end-to-end application cost. Include setup uploads, required
final downloads, compilation and application work when comparing end-to-end use.
Do not add component medians and call the sum a measured wall time.

See [device-resident execution](cuda.md#device-resident-execution) for the complete
API example, owner identity, readiness, moves and synchronous boundaries, and
[scratch sharing](cuda.md#scratch-sharing-versus-allocation-retention) for source
verification and manual-source fallback. This resident benchmark does not enable
tuning; the separate [finite tuning example](cuda.md#optional-autotuning) does.

### Measured resident and scratch comparisons

Step 6 source-final confirmation passed the full working-tree and proposed-tree
gates and a fresh standalone capture with 3 warmups and 15 samples. The earlier
local capture predates the reviewed runtime fix and remains historical evidence
only. Final verification is recorded under `.enma/perf-step6-final/`; historical
scalar and step 5 tables below are unchanged.

## Captures, artifacts and freshness

`examples/benchmarks/capture_cuda_bench.py` wraps a run with build provenance. It owns
`--output-dir`, which must be inside the project and new or empty. It puts the
CUDA build's `bin` directory on `PATH` and uses a fresh `CUDA_CACHE_PATH` inside
the capture directory. `--target cpu_schedule_bench` captures the CPU benchmark
instead and requires explicit paths for the selected JIT compilers:

```sh
python examples/benchmarks/capture_cuda_bench.py --build-dir build/cuda-msvc --output-dir build/captures/run1 -- --require --verify-corpus --schedule reductions
python examples/benchmarks/capture_cuda_bench.py --build-dir build/cuda-msvc --target cpu_schedule_bench --output-dir build/captures/cpu1 -- --cc C:/msys64/ucrt64/bin/gcc.exe --clang C:/Users/ijwu3/AppData/Local/Programs/LLVM/bin/clang.exe --verify-corpus
```

Before running, it refuses a stale build: the binary and core library must be
newer than compiled-source, CMake and toolchain inputs, the binary newer than the
library, and objects older than what they were linked into. If a
configuration-only change trips this, rebuild with
`cmake --build build/cuda-msvc --config Release --target example_cuda_bench --clean-first`.
After the run, it rejects the capture if sources, binary or build inputs
changed. `capture.json` records the command, git state, hashes, compiler,
device, driver, NVRTC version and flags. Run it with no other build or GPU work
active, and rebuild before capturing after any source or CMake change.

The benchmark writes `results/` inside the capture directory with
`config.json`, one generated `.cu` source per case and schedule,
`summary.csv`, `samples.csv` and optionally
`corpus.csv`. `config.json` has its own `schema_version`, separate from
`capture.json`:

- Version 1 (older captures) has one `schedule` and a single plan per case.
- Version 2 adds `schedules`, policy and pairing descriptions, and per case a
  `reference` and `plans{policy}` with the source file, launch count, logical
  scratch bytes, tiled and fused counts, bindings, stage records (shapes,
  fusion, schedule, tile, reads, reason) and launch records (tile, operands,
  shared bytes). `summary.csv` appends `stage_schedules,tiled_stages,fused_stages`,
  `samples.csv` appends `order`, `corpus.csv` adds `schedule` and
  `tiled_stages`. The `path` column now names the schedule.
- Version 3 adds reduction kind, input shape and axes to stage records,
  `output_block` and `reduction_chunk` to stages and launches, and
  `reduction_stages` counts to plans, summary and corpus rows. It retains the
  existing tiling, fusion and pairing records.
- Version 4 is the current CUDA format. A fused stage's `stage_schedules` suffix
  is `+epilogue` instead of `+bias`, and a fused matmul stage's value may be any
  [matmul epilogue](#matmul-epilogues) operation. CPU results use their
  separate schema version 1; the outer capture manifest also remains version 1.

`validate()` in `tests/examples/test_cuda_bench.py` accepts CUDA versions 1 to 4;
`validate_cpu()` checks CPU results. Schedule-aware records check policy
legality from recorded shapes, stage/launch identity, counts and rotation order. The
`example.cuda_bench` test retains its `--schedule all` smoke comparison of the
three older policies; reduction schedules need `--schedule reductions` or an
explicit list. `example.cpu_schedule_bench` checks CPU CLI behavior and smoke
artifacts. `example.cpu_schedule_bench.corpus` runs a `--verify-corpus` smoke
capture and checks its rows against the hand-written inventory in
`expected_cpu_checks()`, so a corpus case that starts or stops blocking fails
until that inventory is updated. `tools.benchmark_validator` runs the artifact and freshness controls
without a GPU, as `python tests/examples/test_cuda_bench.py --unit-tests --work-dir DIR`.
The CUDA corpus must cover every name in `tests/support/numeric_case_names.txt`,
not just the names its own rows contain.

### Saved captures and bare results

`validate(directory, *, require_manifest=False)` and `validate_cpu` automatically
enforce an existing parent `capture.json`. The shared
`verify_capture_artifacts` in `examples/benchmarks/capture_cuda_bench.py` checks every
results file's SHA256 and byte count, exact file coverage and contained,
canonical, unique paths. Missing files, duplicate manifest keys, malformed
records and aliased or escaping paths reject. An invalid existing manifest
never falls back to bare-results validation. Successful capture assembly also
requires manifest verification after writing `capture.json`.

For a saved capture, use `require_manifest=True` so a missing manifest is an
error too. Run this Python example from the repository root after the two
capture commands above:

```python
from pathlib import Path
import sys

sys.path.insert(0, "tests/examples")
from test_cuda_bench import validate, validate_cpu

validate(Path("build/captures/run1/results"), require_manifest=True)
validate_cpu(Path("build/captures/cpu1/results"), require_manifest=True)
```

Only when no parent `capture.json` exists does default validation accept bare
executable results or a pre-manifest assembly directory with structural,
timing and source-length checks. That legacy path does not establish content
integrity and can accept a same-size source edit. Empty directories are not
hashed, but an existing manifest must cover every results file, including
nested or unreferenced files. Saved byte hashes are checked against their own
manifest, not today's source/build files. Copies with different modification
times still validate when their bytes match. The separate pre/post build
freshness checks establish what a new capture measured; saved-artifact
verification does not establish that an old capture measures current code.

## Step 5 measurements

The observations below come from the 2026-10-18 production captures in
`.enma/perf-step5-benchmark/cpu-1`, `cuda-reductions-1` and
`cuda-reductions-reversed-1`. Each has 3 warmups and 15 rotating samples.
The CPU capture covers 15 workloads and both backends; each CUDA capture
covers 40 workloads and both allocation modes. Timed outputs and untimed
special/corpus checks passed where requested in those runs.

These are recorded captures from before the final helper-defensiveness and
saved-capture hash-verification fixes. Fresh confirmation captures used identical
generated source and preserved the reported performance directions. Final
CPU-off and CUDA-required code checks passed in the working tree and proposed
commit tree. Keep the saved source/binary hashes when interpreting the tables.
They do not establish new automatic crossover thresholds or performance on
other machines.

### Toolchain and timing provenance

The host was an Intel Core i7-12700 on Windows 11. Both benchmark executables
used MSVC 19.51.36248 Release from
`D:/vstudio/VC/Tools/MSVC/14.51.36231/bin/Hostx64/x64/cl.exe`; their host references
used `/fp:strict`. The native JIT compilers were explicit executable paths:

- C used GCC 15.2.0 at `C:/msys64/ucrt64/bin/gcc.exe`.
- LLVM used Clang 23.1.3 at
  `C:/Users/ijwu3/AppData/Local/Programs/LLVM/bin/clang.exe`.

Both JIT commands start with `-std=c11 -O2 -fno-fast-math -ffp-contract=off`
and build a shared module with a C entry wrapper. The capture records compiler
versions and SHA256 hashes, not just PATH names. CPU affinity and clocks were
not pinned.

CUDA used the RTX 3060 Ti, compute 8.6, driver 617.42 and NVRTC 12.8.93 from the
project-local pinned SDK described in [CUDA deployment](cuda.md#build-and-deployment).
Recorded NVRTC flags were `--gpu-architecture=compute_86 --fmad=false --ftz=false
--prec-div=true --std=c++11`. The driver cache started in a new project-local
directory for each capture.

CPU numbers below are public whole-call `JitKernel::run_into` latency, averaged
over calibrated batches. CUDA GPU numbers are events around ordered stage
launches only. CUDA whole-call wall includes context/runtime work, transfers,
allocation and cleanup. Reuse retains allocations, not input values. Do not
compare CUDA event time directly with CPU public-call latency.

### CPU observations

Times are median milliseconds per public call. Ratios are the median of scalar
sample i divided by the candidate's sample i; higher is faster. They are not
ratios of independent medians.

| Workload/backend | Scalar / block4 / block8 public-call ms | Paired scalar/block4 | Paired scalar/block8 |
|---|---:|---:|---:|
| 64x256x512 matmul, C | 5.529300 / 3.574700 / 3.506050 | 1.553x | 1.558x |
| 64x256x512 matmul, LLVM | 4.035833 / 1.057500 / 1.047433 | 3.769x | 3.842x |
| 63x257x65 matmul, LLVM | 0.391650 / 0.378743 / 0.390753 | 0.967x | 1.049x |
| 9x21x13 matmul, LLVM | 0.000826 / 0.001299 / 0.001321 | 0.725x | 0.736x |
| sum [1024,1024], axis 1, C | 0.452453 / 0.188312 / 0.184365 | 2.418x | 2.411x |
| sum [2048,512], axis 0, LLVM | 2.058043 / 0.569857 / 0.295614 | 4.032x | 7.848x |
| sum [17,33], axis 1, C | 0.000230 / 0.000241 / 0.000241 | 0.949x | 0.961x |

The wide LLVM matmul gains about 3.8x, but neither width wins universally.
Tiny LLVM matmul regresses, odd LLVM matmul is neutral/noisy, and tall C matmul
has no reliable win. Batched matmul and nonadjacent reductions are scalar
fallback controls, not blocked executions. Differences between their timings
are not evidence for blocking.

Compiled-object inspection of the exact captured sources found packed
multiply/add across independent LLVM matmul outputs, packed reduction updates,
and no FMA or horizontal-add instructions in the 30 inspected objects. The C
matmul then stored each product through a `volatile` temporary, which the
C renderer no longer emits. Packed instructions alone do
not establish a speedup, as the odd/tiny cases show.

The estimator can even change the direction of a noisy comparison. For the
odd LLVM block4 row, scalar median divided by block4 median is 1.034x, while
the median paired ratio is 0.967x. These are different statistics on irregular
samples, not an arithmetic discrepancy. Keep the raw samples and label the
estimator; neither supports a robust win for that case.

### CUDA reduction observations

These rows use allocation reuse. Times are forward-order median GPU-event
milliseconds. The ratio columns are medians of paired Scalar32/staged32 ratios
from forward and reversed kernel-creation order separately. In these historical
captures, `Default` was the scalar256 reduction control. Current `Default`
selects scalar32 for strict sums and means with few outputs; use
`scalar-reduction` to force the old launch geometry in new captures. This policy
also replaces Default's min/max trees with sequential scalar256 reductions.

| Reduction | Default / Scalar32 / staged32 GPU ms | Paired Scalar32/staged32, forward | Paired Scalar32/staged32, reverse |
|---|---:|---:|---:|
| sum [1024,1024], axis 1 | 0.162816 / 0.039936 / 0.040960 | 0.975x | 1.000x |
| mean [1024,1024], axis 1 | 0.162816 / 0.039936 / 0.039936 | 1.000x | 1.051x |
| max [1024,1024], axis 1 | 0.165888 / 0.046080 / 0.037888 | 1.216x | 1.297x |
| sum [64,8192], axis 1 | 0.351232 / 0.262144 / 0.204800 | 1.279x | 1.269x |
| sum [4096,256], axis 1 | 0.045056 / 0.025600 / 0.016384 | 1.500x | 1.562x |
| sum [257,513], axis 1 | 0.027648 / 0.014336 / 0.018432 | 0.778x | 0.778x |
| sum [1023,1025], all axes | 14.910464 / 14.726144 / 22.094849 | 0.669x | 0.666x |

The 2026-10-29 sweep on lyrica at `d6b268b` reproduced the direction of the
historical `[4096,256]` axis-1 sum result, not its absolute timings. Across seven
fresh processes, warm single-launch GPU-event medians were **0.02646 ms** for
scalar256 and **0.01213 ms** for scalar32. Their 95% bootstrap intervals were
[0.026432, 0.026592] ms and [0.012128, 0.012224] ms. The historical row above is
retained as an observation from its original run.

The sweep covered 684 CUDA cases with five warmups and 35 rotating-variant
samples per broad case. Broad event times amortized 2 to 100 repeated launch
sequences; those values are distinct from the single-launch reproduction.
Outputs were checked against strict host references. Warm public-call medians
for the single-launch control were 0.3321 ms and 0.3178 ms, so the GPU-event
gain is not an application speedup. Host work and transfers dominate that call.
Hardware limiters were not isolated for every shape, and identical-code controls
showed residual timing effects. These cutoffs are measured policy candidates,
not exact crossovers or a fresh benchmark of the updated policy.

Most of the 1024-square reduction gain comes from the smaller 32-thread block,
not shared staging: paired `Default`/Scalar32 event ratios are about 3.4-4.1x.
All 40 Default/Scalar32 source pairs are byte-identical; launch geometry changes.
Production staging adds little or nothing to square sum/mean, helps max and the
long-row/many-output sums, and loses on the odd count 513 and single-output
cases. These rows measured the 32x32 tile; `Default` now stages one-output
sums and means with staged4096 instead.
In these historical captures, non-suffix staged-policy rows used scalar256.
Current staged32 retains an existing `Default` min/max tree on fallback. Do not
interpret them as shared-staging measurements or infer a general sum/mean-only
staging rule.

Whole-call gains are smaller and noisier. For the 1024-square sum, forward wall
medians are 0.8778 / 0.7624 / 0.7453 ms, versus the GPU-event row above. Reversing
creation order changes wall medians to 0.6083 / 0.4952 / 0.4994 ms. Each public
kernel owns a separate context. Creation slot, copies, runtime work and clocks
therefore affect wall comparisons. Keep both order controls rather than
reporting an event ratio as an end-to-end speedup. Microsecond event
quantization and large tiny-case outliers also prevent a small-kernel policy
conclusion.

An earlier design prototype suggested different staging advice, but its
generated kernel was different. A controlled experiment compiled the exact
saved prototype and production sources into one context/module, then ran both
resident and per-call-copy cadences with the same inputs and strict flags.
The sum/mean versus max reversal persisted under both cadences. It therefore
cannot be explained by residency alone. Production loop/base/column arithmetic
and max seeding differ from the prototype. This experiment does not isolate
the cost of an individual source statement or reproduce separate public-runtime
contexts; policy advice here follows the production captures.

### Compile and first-call costs

Compilation is not part of any steady-state ratio above. CPU compile wall
ranged from 108.50 to 180.91 ms, with a median of 141.96 ms across distinct
workload/backend/schedule rows. CUDA forward compile wall ranged from 51.24 to
122.65 ms, with a median of 68.37 ms; NVRTC and module-load medians were
22.61 ms and 0.414 ms. These are single compile observations per row, not
repeated compile benchmarks or measured per-policy compile improvements.
Reference, codegen, first-call and warm timings remain separate in the CSVs.

Those measurements did not establish automatic crossover thresholds. The later
[lyrica CPU sweep](benchmarks.md#cpu-matmul-calibration-on-lyrica) informed the
current [CPU matmul policy](#cpu-matmul-selection) on one Windows machine.
Pinned-clock crossovers, native Linux performance and kernel-only CPU latency
remain unestablished. Step 6
provides explicit synchronous [device residency](cuda.md#device-resident-execution)
and opt-in [verified scratch sharing](cuda.md#scratch-sharing-versus-allocation-retention).
Step 7 adds [optional tuning](cuda.md#optional-autotuning) of strict scalar and
tile16 schedules for eligible matmul stages; tuning is disabled by default.

## Earlier tiled matmul measurements

The first milestone measurement used one RTX 3060 Ti (compute 8.6, driver 617.42),
NVRTC 12.8 and an MSVC 19.51 Release build with `/fp:strict`: 3 warmups and 15
samples, both modes, all three schedules, run once in forward and once in
reversed schedule order. All results matched bitwise.

For each run, the ratio is the median over samples of Baseline time divided by
`Default` time for the same sample index. The figures below are the geometric
mean of the forward and reversed runs, rounded; ranges cover both allocation
modes. Higher is faster.

| Workload | `Default` plan | GPU events | Whole call |
|---|---|---:|---:|
| 1024³ matmul | tiled | ~1.95x | ~1.35-1.45x |
| 1024³ matmul + bias | fused, tiled | ~1.9-1.95x | ~1.3-1.4x |
| 512³ matmul | tiled | ~1.4-1.6x | ~1.1-1.15x |
| 512³ matmul + bias | fused, tiled | ~1.45-1.6x | ~1.2x |

GPU events time the stage launches only. Whole call is the complete `run_into`,
including uploads and downloads, so its gain is smaller. On this GPU, expect
roughly 2x less kernel time and 1.3-1.45x faster calls for 1024³ matmuls, not a
fixed factor.

The estimator matters. An earlier 1024³ measurement reported 2.195x as a ratio
of independent medians (3.658 / 1.666 ms GPU events). The same estimator on the
new forward reuse run gives 2.185x, so the results agree. The ~1.95x above is a
median of paired ratios, which is a different statistic. Separate same-source
control runs of the 1024³ case gave paired-ratio medians from 1.78x to 2.37x
depending on context count, schedule order and output-checking cadence.

Other observations:

- Bias fusion alone removes a launch and its scratch buffer. On small matmuls
  it reduces GPU-event time by roughly 1.2-1.45x, but whole-call differences
  stay within noise.
- Forced tile16 helps the 256-sized square, batched and broadcast cases in GPU
  events, slows irregular shapes such as 127x129x65 and 63x127x95, and has no
  measurable effect on tiny shapes. This supports keeping the conservative
  automatic threshold and leaving batched tiles explicit. This note predates
  the [batched threshold](#batched-matmuls), above which `Default` now tiles
  batched matmuls.

Read the numbers with these limits:

- Each `CudaJitKernel` owns a separate context, and the first-created kernel
  shows slower wall time even with byte-identical sources. Reversing the
  schedule order flips the bias. Combine forward and reversed runs, and treat
  whole-call differences under about 10% on small cases as noise.
- GPU events on kernels of a few microseconds are quantized near 1 µs, so
  small-case event ratios are noisy.
- Clocks were not pinned and absolute times vary between runs. These are
  single-machine observations, not hardware-independent speedups.

[Documentation home](index.md)
