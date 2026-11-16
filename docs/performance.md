# Performance schedules and benchmarks

This guide covers how a kernel's stages run: stage plans, the
[loop transformations](#loop-transformations) a stage's schedule is a list
of, [the default recipe](#the-default-recipe) that picks them, matmul and
reduction epilogue fusion, CUDA row groups and scatters, device residency and
verified scratch sharing,
bounded opt-in tuning, and [schedule search](#schedule-search). Everything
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

Tuning stays disabled by default and is separate from source generation and
schedule policy. Host CUDA calls upload the inputs whose bytes changed and
download their output on every run. The explicit synchronous resident API does
not change that host behavior.

No mode runs matmuls on Tensor Cores or enables FMA. Measured on
`Default`'s plans, FMA made CUDA matmuls at most 6.5% faster and no C or LLVM
kernel more than 3.6% faster
([benchmarks/2026-11-15-fma](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-15-fma)).
TF32 Tensor Cores in the 64x64 tile made 1024^3 and 2048^3 matmuls about 1.5
times faster but attention's `QK^T` only 1.2 times, and its largest error,
relative to the sum of the absolute products, was 135 to 600 times today's
([benchmarks/2026-11-16-tensor-cores](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-16-tensor-cores)).
`Default` picks matmul tiles of
16x16, 32x32 and 64x64 outputs and the [reduction tile](#explicit-cuda-reduction-schedules)
of 64 outputs by 32 terms; other tiles are explicit plans or
[seeds of the search](#moves). Reassociated reductions exist only as CUDA
tree sum/mean stages, the sums of CUDA row groups, CPU split sums and WebGPU
workgroup sums.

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
why a stage has its schedule:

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
| `matmul below measured tile threshold` | a CUDA matmul of fewer than 2^24 products and fewer than 24 tiles of 64x64 outputs, or of fewer than 16 output rows or columns |
| `strict 16x16x16 matmul` | tiled automatically: [`shared_tile(stage, 1)`](#blocks-and-shared-tiles) |
| `strict 64x64x16 register-tiled matmul` | tiled automatically, with at least 24 tiles of 64x64 outputs across all batches: `shared_tile(stage, 4)` |
| `strict 32x32x16 register-tiled matmul` | tiled automatically, with fewer, M and N of 32 or more and no operand read in place through a view: `shared_tile(stage, 2)` |
| `matmul whose padded tiles exceed the int index range` | a matmul above its tile threshold whose output, padded to whole 16x16 tiles, has more than 2^31 - 1 positions; scalar |
| `strict 16x16x16 matmul reads a transposed operand in place` | ordinary 2D with M, N >= 32, tiled to read a transpose in place |
| `strict 64x64x16 register-tiled matmul reads a transposed operand in place` | the same, with at least 24 tiles of 64x64 outputs |
| `matmul too small for 4 CPU lanes` | a C or LLVM matmul whose N 8 does not divide, with K below 32 or fewer than 4 outputs |
| `CPU matmul output block` | a C or LLVM [output block](#cpu-matmul-selection) of 4 to 32 lanes, selected automatically: `unroll(0,N)`, on C also in two rows, `unroll(0,N)+split(0,M)+unroll(0,2)` |
| `split CPU sum` | a C or LLVM [split sum](#cpu-split-sums): `group(1,8)`, `group(1,16)` from 128 terms, `group(1,32)` from 1,024 |
| `CPU output lanes` | a C or LLVM sum in [output lanes](#cpu-output-lanes): an `unroll` |
| `WGSL output block` | a WebGPU matmul or sum of a product in [output blocks](webgpu.md#output-blocks): one or two `unroll`s |
| `CUDA output block` | a CUDA sum of a product in an [output block](#cuda-output-blocks): one or two `unroll`s |
| `sequential sum of math library calls` | a C or LLVM sum of 32 or more terms over trailing axes that call `exp`, `log` or another math function |
| `reassociated tree sum`, `exact tree min/max` | a CUDA [tree reduction](#cuda-tree-reductions): one to three `group`s |
| `reduction below tree threshold` | a CUDA reduction of fewer than 32 terms, or with an empty output |
| `strided reduction keeps coalesced scalar loads` | a CUDA reduction over other than trailing axes with more than 1,024 outputs, or such a WebGPU reduction |
| `..., in 32-thread blocks` | either of the two above as a sum or mean in [32-thread blocks](#cuda-reduction-launch-selection): `local(0,32)` |
| `scalar reduction of a fused producer` | a CUDA sum or mean that would take 32-thread blocks but evaluates a fused producer |
| `row group with tree sums` | a [CUDA row group](#cuda-row-groups) |

A `; fused matmul epilogue`, `; fused reduction epilogue`, or `; fused reduction prologue`
suffix marks a fused stage.

Empty stages stay in the plan but emit no code or launch. CUDA launches match
the nonempty stages one to one, in order. Scalar launches have zero
`shared_bytes`. Tiled launches cover a T x T output tile, T = 16 or 64, with a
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
| `{TransformKind::Group, axis, n}` | Deals the steps of the `Reduce` axis across `n` partials, a power of two from 2 to 1024. Applied again, it deals those groups in turn, up to three times; each [backend](#groups) takes its own sizes. |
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
auto generated = generate(sum(x * w, {2}), {genType::C}); // [8, 64, 64] outputs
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
  padded axis, or lanes outside it;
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
- `CpuScatter` and `CudaScatter`, the [CPU](#cpu-scatters) and
  [CUDA](#cuda-scatters) scatters. A scatter iterates over id positions by
  table slices, not over a loop nest of its outputs, so the loop model is not
  extended to express it. They stay separate lowerings by decision. The CPU
  scatter is IR instructions. The CUDA scatter is a kernel the renderer
  writes, because the IR has no instruction for its
  [warp vote](#cuda-scatters).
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
auto generated = generate(matmul(a, b), {genType::CUDA}); // [1024, 1024] outputs
auto &stage = generated.plan.stages.at(0);
stage.schedule = shared_tile(stage, 4);
// split(0,1024)+local(0,16)+unroll(0,4)+local(3,16)+unroll(3,4)+share(6,16)
auto code = generate_cuda(generated.plan, generated.kernel_name);
```

Where 16 times the lanes does not divide M or N, `shared_tile`
[pads](#padded-axes) the columns, then the rows, up to a multiple of it, and
the stage launches a block per tile of the padded output:

```cpp
auto generated = generate(matmul(a, b), {genType::CUDA}); // [520, 517] outputs
auto &stage = generated.plan.stages.at(0);
stage.schedule = shared_tile(stage, 4);
// split(0,517)+pad(1,64)+pad(0,64)+local(0,16)+unroll(0,4)+local(3,16)+unroll(3,4)+share(6,16)
```

A tile's coordinates are digits of the padded rows and columns, so a block
at the edge of the output copies whole tiles too: a copy of an element past
the operand's rows or columns loads row or column 0 through an `INDEX`, and
only lanes that store nothing read it.

The stage needs 1 to 8 lanes, a nonempty output of at least 2 rows and 2
columns, and K of at least 1, and each block's tiles must fit 48 KiB of shared
memory. A block need not be a tile: any run of the output that its operands'
axes divide will do, such as two whole rows. `Default` writes every matmul
tile with `shared_tile`.

Where a thread's share of a tile is a whole number of elements, the copy is
that thread's own few instructions; otherwise the block's threads deal the
elements in a loop. The renderer unrolls that loop and a chunk's steps. Both
choices are measured on the 64x64 register tile of a 1024x1024x1024 matmul,
where a handwritten kernel of the tile took 0.273 ms (`ablation.sh` in the
directory below; ms):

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
[benchmarks/2026-11-13-cuda-ragged-tiles](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-13-cuda-ragged-tiles)).

#### Shared tiles against the handwritten tiles

The tiles were measured against handwritten kernels of the same tiles, which
the CUDA renderer wrote as text for a `ScheduleKind` of their own; the
benchmark directories name the commits that have both. Measured on an RTX
5070 (CUDA 12.8), GPU events, medians of 7 samples with the variant order
rotating, the output of every call compared bit for bit with the scalar
stage's. Two passes over 291 shapes agree within 2.4%. This sweep times a
recipe where 16 times its lanes divides M and N. Ratios are the recipe's time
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
0.235 ms. The handwritten tile kept the column innermost too and mixed the
step into it by exclusive or; the lowering takes its order from where the
coordinates lie in the operand.

`Default` therefore writes its tiles as transformations. Its plans against
the same plans with the handwritten tile of the same size in place of the
recipe, on the same machine and method (`default_tiles.cpp`; ms, the means of
two passes that agree within 0.4%):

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

The programs and all passes are in
[benchmarks/2026-11-12-cuda-shared-tiles](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-12-cuda-shared-tiles).

#### Padded tiles against the handwritten tiles

Where its tile did not divide M or N, a handwritten kernel skipped the rows
and columns past the output, as a padded tile's masked stores do. The same
machine and method, two passes over 178 shapes that agree within 1.6%:
outputs 1, 8, 17 and 63 past a multiple of 64 along M, along N and along
both; outputs of a few tiles, from 7x13x11 to 300x17x300, alone and in batches
of 4 and 16; large ones, from 520x500x517 to 2000x2000x2000; attention shapes
of 100 to 1000 tokens and other batches; the ragged shapes this guide and the
thresholds of the recipe cite; and K with a last chunk of one step,
without one and below one chunk. Ratios are the recipe's time over the
handwritten tile's:

| Recipe against tile | Shapes | Median | Range | More than 2% slower |
|---|---:|---:|---|---:|
| `shared_tile(stage, 1)` against 16x16x16 | 178 | 0.99 | 0.58 to 1.51 | 5 |
| the same, where `Default` picks that tile | 5 | 0.98 | 0.96 to 0.98 | 0 |
| `shared_tile(stage, 4)` against 64x64x16 | 178 | 0.83 | 0.73 to 1.04 | 2 |
| the same, where `Default` picks that tile | 71 | 0.85 | 0.73 to 0.92 | 0 |

By what the tile does not divide, and by kind of shape, as shapes, median and
range, with the count more than 2% slower in parentheses:

| Shapes | 1 lane against 16x16x16 | 4 lanes against 64x64x16 |
|---|---|---|
| the tile does not divide M | 34, 0.98, 0.79 to 1.00 (0) | 24, 0.82, 0.76 to 0.86 (0) |
| it does not divide N | 14, 1.00, 0.97 to 1.00 (0) | 24, 0.80, 0.78 to 0.85 (0) |
| it divides neither | 117, 1.00, 0.58 to 1.04 (4) | 129, 0.84, 0.73 to 1.04 (2) |
| it divides both | 13, 1.00, 0.93 to 1.51 (1) | 1, 0.81 (0) |
| outputs of a few tiles | 48, 0.97, 0.73 to 1.04 (2) | 48, 0.85, 0.73 to 1.04 (2) |
| 1 to 63 past a multiple of 64 | 36, 1.00, 0.98 to 1.00 (0) | 36, 0.82, 0.76 to 0.86 (0) |
| large 2D | 10, 0.99, 0.91 to 1.00 (0) | 10, 0.84, 0.73 to 0.87 (0) |
| batched | 52, 0.99, 0.79 to 1.02 (1) | 52, 0.86, 0.76 to 0.95 (0) |
| cited | 7, 0.98, 0.92 to 1.02 (0) | 7, 0.81, 0.76 to 0.89 (0) |
| short and whole last chunks | 30, 0.99, 0.58 to 1.51 (2) | 30, 0.80, 0.78 to 0.99 (0) |

The seven slower shapes take 0.0013 to 0.0046 ms. With 4 lanes they are
batches of 4 and 16 33x64x33 matmuls, 4% and 3% slower. With 1 lane they are
17x64x17, alone 4% slower and in a batch of 16 2%, 12x100x32x100 and 65x64x81
at 2%, and 64x112x80 at 1.51. That last ratio and the 0.58 of 65x113x81 are
one effect: at these sizes the time of a launch hardly depends on M and N,
and it steps from about 0.0017 ms to between 0.0026 and 0.0030 ms as K grows,
for the recipe between K = 96 and 112 and for the handwritten tile between
112 and 113. Twelve outputs from 32x80 to 128x80 gave 1.32 to 1.51 at K = 112,
and 64x80 gave 0.89 and 0.86 at K = 108 and 111 (`latency-step-probe.csv`).
Times in ms, the means of the two passes:

| Matmul | Scalar | 16x16 tile | 64x64 tile | Recipe, 1 lane | Recipe, 4 lanes |
|---|---:|---:|---:|---:|---:|
| 127x65x129 | 0.0023 | 0.0020 | 0.0055 | 0.0020 | 0.0043 |
| 300x300x300 | 0.0313 | 0.0244 | 0.0206 | 0.0235 | 0.0156 |
| 520x500x517 | 0.1652 | 0.1067 | 0.0525 | 0.1041 | 0.0426 |
| 1030x512x1030 | 0.6391 | 0.4012 | 0.1659 | 0.4011 | 0.1356 |
| 1000x1000x1000 | 1.112 | 0.7407 | 0.2740 | 0.7343 | 0.2303 |
| 2000x2000x2000 | 8.860 | 5.641 | 1.894 | 5.647 | 1.624 |
| 4x127x129x65 | 0.0057 | 0.0069 | 0.0098 | 0.0063 | 0.0079 |
| 8x127x127x127 | 0.0177 | 0.0148 | 0.0092 | 0.0139 | 0.0077 |
| 16x300x17x300 | 0.0251 | 0.0240 | 0.0100 | 0.0242 | 0.0089 |

With one operand read in place through a transposed view, over the 132 of
those shapes whose view `Default` reads in place, two passes within 1.5%:

| Transposed operand | Recipe against tile | Shapes | Median | Range | More than 2% slower |
|---|---|---:|---:|---|---:|
| right | 1 lane against 16x16x16 | 132 | 0.98 | 0.70 to 1.05 | 7 |
| right | the same, where `Default` picks that tile | 58 | 0.98 | 0.70 to 1.03 | 5 |
| right | 4 lanes against 64x64x16 | 132 | 0.82 | 0.65 to 1.01 | 0 |
| right | the same, where `Default` picks that tile | 73 | 0.84 | 0.65 to 0.91 | 0 |
| left | 1 lane against 16x16x16 | 132 | 0.99 | 0.66 to 1.04 | 3 |
| left | the same, where `Default` picks that tile | 58 | 0.97 | 0.66 to 1.04 | 3 |
| left | 4 lanes against 64x64x16 | 132 | 0.96 | 0.73 to 1.09 | 2 |
| left | the same, where `Default` picks that tile | 73 | 0.97 | 0.75 to 0.99 | 0 |

The slowest are 319x256x319 and 90x33x150 with a transposed left operand on
4 lanes, 9% and 8% slower, where `Default` picks the 16x16 tile; batches of 16
129x65x127 and 127x65x129 with a transposed right operand on 1 lane, 5%; and,
where `Default` picks the tile, a batch of 2 64x784x250 with a transposed left
operand on 1 lane, 4%.

`Default` plans whose tile pads M or N, against the same plans with the
handwritten tile of the same size in place of the recipe (`default_tiles.cpp`;
ms, the means of two passes that agree within 0.2%):

| `Default` plan | Handwritten tile | Padded tile of transformations | Ratio |
|---|---:|---:|---:|
| `matmul` 520x500x517 | 0.0524 | 0.0425 | 0.81 |
| `matmul` 1000x1000x1000 | 0.2727 | 0.2285 | 0.84 |
| `matmul` 1030x512x1030 | 0.1653 | 0.1352 | 0.82 |
| `matmul` 2000x2000x2000 | 1.8812 | 1.6098 | 0.86 |
| `matmul` 1100x128x1100 | 0.0436 | 0.0362 | 0.83 |
| `relu(x @ w + b)` 500x1000x1000 | 0.1462 | 0.1208 | 0.83 |
| `relu(x @ w + b)` 4000x250x250 | 0.0711 | 0.0597 | 0.84 |
| batched `matmul` 12x500x64x500 | 0.0477 | 0.0426 | 0.89 |
| batched `matmul` 12x500x500x64 | 0.0498 | 0.0418 | 0.84 |
| batched `matmul` 2x65x784x250, a 16x16 tile | 0.0321 | 0.0314 | 0.98 |
| batched `matmul` 8x130x129x130 | 0.0143 | 0.0123 | 0.86 |
| `matmul(a, transpose(b))` 500x500x500 | 0.0515 | 0.0426 | 0.83 |
| `matmul(a, transpose(b))` 1000x1000x1000 | 0.2800 | 0.2298 | 0.82 |
| `matmul(a, transpose(b))` 100x100x100, a 16x16 tile | 0.0034 | 0.0028 | 0.82 |
| attention `QK^T`, 12x500x64x500 | 0.0494 | 0.0428 | 0.87 |

So every tile is a recipe, and the renderer has no matmul template. The
programs, all passes and their analysis are in
[benchmarks/2026-11-13-cuda-ragged-tiles](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-13-cuda-ragged-tiles).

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

Each threshold is a named constant above its rule in `recipe.cpp`, with the
measurement that set it, and the section linked beside a rule holds the
tables. Every rule was measured on one or two machines, which its section
names.

The recipe needs only a stage and the stored values, so the planner asks it
about stages before a plan exists, and repeats no rule's condition:
[reduction prologues](#reduction-prologues) ask whether a CUDA reduction is a
tree, and view selection asks whether a matmul that read a transposed operand
in place would be [tiled](#strict-tiled-matmul).

On every backend, before the rules of the stage's operation:

| # | Stage | Schedule | Measured in |
|---|---|---|---|
| 1 | CUDA: a stage without a compute whose expression is a row group | `CudaTreeRow`: one block per row, of the smallest power of two of threads from 32 to 256 that covers the row's columns | [CUDA row groups](#cuda-row-groups) |
| 2 | An unfused `scatter` or `scatter_add` with a nonempty result, off WebGPU | C, LLVM and assembly: `CpuScatter`. CUDA: `CudaScatter` for rows of 8 or more elements, or of 2 to 7 with width x ids of 256 or more, else scalar | [CPU scatters](#cpu-scatters), [CUDA scatters](#cuda-scatters) |
| 3 | A gather, or any other scatter | scalar | |

A C or LLVM reduction takes a rule only as a sum or mean with a nonempty
output; min and max stay scalar:

| # | Condition | Transformations | Measured in |
|---|---|---|---|
| 1 | 32 or more terms over trailing axes | `{Group, 1, P}`, P 8, or 16 from 128 terms and 32 from 1,024; scalar when its terms call a math library function | [CPU split sums](#cpu-split-sums) |
| 2 | 4 or more terms over other axes, and an output axis that 8 or 4 divides along which part of the operand is broadcast | an `Unroll` of 8 lanes, else 4, along the innermost such axis, preferring one whose lanes call no math library function | [CPU output lanes](#cpu-output-lanes) |

"Over trailing axes" means adjacent reduction axes followed only by
dimensions of 1, so that an output's terms are neighbors in memory.

A matmul takes a rule, on any backend, only with operands of rank 2 or more,
a nonempty output and K of at least 1. On C and LLVM:

| # | Condition | Transformations | Measured in |
|---|---|---|---|
| 1 | 8 divides N | `{Unroll, 0, L}`, L the widest of 32, 16 and 8 that divides N; on C, where L is below N and 2 divides M, those lanes in two rows: `unroll_axis` of 2 along M after them | [CPU matmul selection](#cpu-matmul-selection) |
| 2 | K of 32 or more, and 4 or more outputs | `{Unroll, 0, 4}` | [CPU matmul selection](#cpu-matmul-selection) |

A CUDA reduction:

| # | Condition | Transformations | Measured in |
|---|---|---|---|
| 1 | Over trailing axes, without a fused producer or epilogue: 32 to 256 terms that 32 divides, an output count that 64 divides, and at least 128 outputs per term | the [reduction tile](#explicit-cuda-reduction-schedules), `reduction_tile(stage)` | [The tile against the tree](#the-tile-against-the-tree) |
| 2 | A nonempty output and 32 or more terms, over trailing axes or with at most 1,024 outputs, except a sum or mean over other axes of fewer than 128 terms that rule 3 takes | a tree: `Group`s of 32 lanes, then of warps, then of blocks, sized as [launch selection](#cuda-reduction-launch-selection) describes | [CUDA reduction launch selection](#cuda-reduction-launch-selection) |
| 3 | A sum or mean with a nonempty output and domain, at most 4,096 outputs and an output count that 32 divides | `{Local, 0, 32}`; scalar when the stage evaluates a fused producer | [CUDA reduction launch selection](#cuda-reduction-launch-selection) |
| 4 | A sum or mean of a product over other than trailing axes | an [output block](#cuda-output-blocks) of `Unroll`s, if it has 4 or more lanes | [CUDA output blocks](#cuda-output-blocks) |

A CUDA matmul:

| # | Condition | Transformations | Measured in |
|---|---|---|---|
| 1 | Both operands 2D, one read in place through a transposed view, and M and N of 32 or more | a tile | [Strict tiled matmul](#strict-tiled-matmul) |
| 2 | M and N of 16 or more, and batches x M x N x K of 2^24 or more or 24 or more blocks of the 64x64 tile | a tile | [Strict tiled matmul](#strict-tiled-matmul) |

A tile is `shared_tile(stage, 4)`, the 64x64 register tile, where the output
has 24 or more of its blocks, `batches * ceil(M / 64) * ceil(N / 64)`, and its
padding to whole 64x64 tiles has at most 2^31 - 1 positions; it is
`shared_tile(stage, 2)`, the 32x32 tile, elsewhere where M and N are 32 or
more and no operand is read in place through a view, and `shared_tile(stage, 1)`,
the 16x16 tile, otherwise. A matmul whose padding to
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

On CUDA, `Default` fuses every eligible producer of a sum or mean, apart from
the permute and random-draw rules below. A long sum over trailing axes is a
[tree](#cuda-tree-reductions), whose lanes evaluate the producer in parallel.
A sum or mean that [launch selection](#cuda-reduction-launch-selection) would
run in 32-thread blocks keeps 256-thread blocks when it evaluates a fused
producer, because the 32-thread blocks were measured on stored operands only;
its reason is `scalar reduction of a fused producer`. A min or max fuses its
producer when it is a tree, and on the scalar path above 1,024 outputs
(`cuda_minmax_scalar_prologue_output_cutoff`). CPU backends fuse without a
cost guard.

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
value. A plan that stores such a value or a pad for another reason, such as two
stages reading it, still counts views of it as views of stored data: two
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
[benchmarks/2026-11-12-cuda-strict-sums](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-12-cuda-strict-sums)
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
[benchmarks/2026-11-12-cuda-lanes](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-12-cuda-lanes).

An explicit plan may unroll lanes on any CUDA stage whose compute is a
nonempty matmul, sum, mean, min or max, with `unroll_axis` as on
[the CPU](#cpu-output-lanes); the lanes must divide their axes, since a CUDA
thread runs no tail.

### Register blocks against the matmul tiles

The same sweep directory holds the measurement that keeps a matmul's
operands in shared memory, timed against handwritten kernels of the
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
than it can run. `Default` in this table is the selection of the commit the
sweep ran at. On the 7 shapes where a block beat the scalar stage it picked
by more than 5%, the 64x64 tile was faster than the block: a 2D 4096x64x4096
matmul took 1.123 ms scalar, 0.272 with 16x4 blocks and 0.247 tiled, and the
other six, batches of 128x32x128, 128x64x128, 256x32x256 and 300x17x300, take
0.0030 to 0.0062 ms tiled. [The tile size threshold](#the-tile-size-threshold)
tiles the first of them and leaves the six batches scalar. So no mode gives a
matmul a register block without shared memory. [Shared tiles](#blocks-and-shared-tiles) have the
transformation that stages operands there.

## Strict tiled matmul

`Default` tiles a CUDA matmul stage by the two CUDA matmul rules of
[the default recipe](#the-default-recipe):

- Both operands are ordinary 2D matrices, M >= 32, N >= 32, and the matmul
  can read a transposed operand in place.
- M >= 16, N >= 16, and batches*M*N*K >= 2^24 (`cuda_tile_min_products`) or
  an output of 24 or more 64x64 tiles, where batches is the number of M x N
  matrices in the broadcast output, 1 for 2D operands. There is no minimum K.
  See
  [the tile size threshold](#the-tile-size-threshold) and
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
matmul under the size threshold. A 2D matmul of fewer than 32 output rows or
columns, and a batched matmul such as attention's per-head `QK^T`, read a
transposed or permuted view in place only from the size threshold.

Card #95 timed the tile over a 2D transposed view in place against copying
the view and tiling the copy, on an RTX 3060 Ti (CUDA 12.9), with M of 16 to
64, N of 16 to 1,024 and K of 256 to 16,384, two passes; every plan matched
the scalar stage bit for bit. A right operand read in place took 0.60 to
1.00 of the copy's time where M or N is 16 to 31 (median 0.82) and 0.63 to
0.99 where both are 32 or more, so `Default` keeps reading it in place. A
left operand read in place took 1.09 to 1.42 of the copy's time (median
1.17) and 1.08 to 1.42 (median 1.18): there the copy wins on this GPU, but
no other GPU has timed it, and `Default` still reads a left view in place.
The sweep is the `transposed` set of
[benchmarks/2026-11-14-cuda-matmuls](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-14-cuda-matmuls).

The tile is [`shared_tile`'s transformations](#blocks-and-shared-tiles),
padded where it does not divide M or N. The measurements in the rest of this
section were taken on handwritten kernels of the same tiles, against which
the transformations take a median 0.83 of the 64x64 tile's time and 1.00 of
the 16x16 tile's.

A tiled matmul uses the 64x64x16 register tile when its output covers at least
24 tiles of 64x64 (`cuda_register_tile_min_blocks`), counting every batch;
below that, the 32x32x16 tile where M and N are 32 or more
(`cuda_wide_tile_min_extent`) and it reads no view in place, and the
16x16x16 tile otherwise ([the 32x32 tile](#the-tile-size-threshold), card #95). Each of the 64x64 tile's 256 threads keeps a 4x4 block of outputs in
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
batches, so 2x64x784x256, with 8 blocks, takes the 32x32 tile. A sweep of 283
batched shapes on an RTX 5070, run twice, set the 2^24 threshold. Each sample alternates two input sets and compares every tiled
output bit for bit with the scalar result for its set. The shapes below are
batches x M x K x N, with GPU-event times in ms, the mean of the two runs'
medians. The sweep program, its data and `analyze.py`, which counts for a
candidate rule the tiled shapes slower than scalar in any run and in every run,
are in
[benchmarks/2026-11-09-batched-tiles](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-09-batched-tiles).

| Shape | Products / 2^24 | `Default` when measured | Scalar | 16x16 tile | 64x64 tile |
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
8x127x127x127, just under it, gains 1.7x on the 64x64 tile, and since #95
takes it with its 32 blocks: see [the tile size threshold](#the-tile-size-threshold).
Outputs of one row ran about 3x slower on either tile, hence the 16-row and
16-column floor.

In `kernel_analysis --cuda --case attention --size 1024 --heads 16`, Default's
GPU time fell from 2.69 ms to 0.93 ms, medians of five runs per build
alternated with the build before this threshold. `QK^T` went from 1.04 ms to
0.28 ms and PV from 1.20 ms to 0.30 ms, and the three copies of the head views
were no longer launched. The unchanged softmax row group took 0.33 ms in both
builds and is now the slowest stage.

### The tile size threshold

A 2D matmul takes the threshold that [batched matmuls](#batched-matmuls) set:
`[M, K]` by `[K, N]` is the computation of a batch of one. The sweeps of the
[shared](#shared-tiles-against-the-handwritten-tiles) and the
[padded](#padded-tiles-against-the-handwritten-tiles) tiles time the scalar
stage, `shared_tile(stage, 1)` and `shared_tile(stage, 4)` on 270 and 178
shapes, with operands stored (RTX 5070, two passes each, times their means).
They score a rule by the shapes where its pick is not the fastest of the
three, by its largest such loss, and by how much slower its pick is than that
of the rule it replaces, on any shape. The rule replaced gave a 2D matmul a
tile only from K >= 128 and M*N*K >= 2^27. The shared sweep timed a recipe
only where its tile divides M and N, so it scores a rule on the shapes whose
pick has a time:

| Rule | Padded sweep: not the fastest, largest loss | Shared sweep: not the fastest, largest loss | Slower than the replaced rule by at most |
|---|---|---|---:|
| 2D from K >= 128 and M N K >= 2^27, batched from 2^24 (replaced) | 84 of 178, 5.14 | 85 of 248, 5.28 | |
| One threshold of 2^24 (selected) | 82 of 178, 2.33 | 84 of 248, 3.07 | 1.00 |
| One threshold of 2^22 | 68 of 178, 2.06 | 65 of 232, 1.71 | 1.11 |
| 64x64 tile from 32 blocks, else 16x16 tile from 2^24 | 70 of 178, 2.06 | 73 of 235, 1.80 | 1.01 |

The selected rule changes 17 of these shapes, all 2D, and each runs in 0.19
to 0.86 of the scalar stage's time (ms):

| Matmul | Scalar | Tile | Selected |
|---|---:|---:|---|
| 4096x64x4096 | 1.1203 | 0.2121 | 64x64 |
| 4000x64x4000 | 1.0666 | 0.2075 | 64x64 |
| 1000x64x1000 | 0.0646 | 0.0165 | 64x64 |
| 300x300x300 | 0.0313 | 0.0235 | 16x16 |
| 319x256x319 | 0.0300 | 0.0223 | 16x16 |
| 256x256x256 | 0.0194 | 0.0156 | 16x16 |
| 264x256x264 | 0.0207 | 0.0177 | 16x16 |

The other ten are outputs of 256 to 319 rows and columns at K = 256, at 0.74
to 0.84. On the 14 that take the 16x16 tile, by their block count, the 64x64
tile was faster still.

Neither wider rule was taken then. Below 2^24, over the 165 shapes of 16 or more
rows and columns in the two sweeps, the 16x16 tile took 0.49 to 1.14 of the
scalar stage's time, and more than 1.05 on 8 of them, seven at K of 100 to
129, past the [latency step](#padded-tiles-against-the-handwritten-tiles). The last rule
would also tile batches such as 12x128x64x128, 0.0129 ms scalar and 0.0042
on the 64x64 tile, but 9 of the shapes it changes have no time for the padded
64x64 tile in either sweep, and on one of them, 8x65x97x81, whose 65 by 81
outputs fill a third of their four tiles, the handwritten 64x64 tile took
1.39 times the scalar stage's time. `cuda_matmul_rule.py` and its output for
both sweeps, with every changed shape, are in
[benchmarks/2026-11-13-default-recipe](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-13-default-recipe).

Card #95 timed all 426 shapes of both sweeps on an RTX 3060 Ti (CUDA 12.9),
every tile padded where it does not divide, two passes within 5.7% of each
other, and scored rules against the one above. The 64x64 tile from 24 of
its blocks at any size, and below that the 16x16 tile from 2^24, changes 47
shapes there, each to 0.36 to 0.93 of its time under the rule above; on the
RTX 5070 sweeps it changes 35 timed shapes, to 0.33 to 1.02. Most of them are
batches below 2^24 that stayed scalar, such as 12x128x64x128 at 0.40 and
0.33; the rest are 2D outputs of 256 to 319 rows and columns at 25 blocks,
which move from the 16x16 to the 64x64 tile, at 0.50 to 0.65 and 0.64 to
0.80. From 16 blocks the 64x64 tile lost, by 1.36 and 1.89 at 4x65x97x81,
and #93's rule of 32 blocks below 2^24 changes fewer shapes for the same
gains, so `Default` takes 24 (`cuda_register_tile_min_blocks`). Where it
still took the 16x16 tile, at 2^24 products and fewer than 24 blocks with M
and N of 32 or more, the 32x32 tile, `shared_tile(stage, 2)`, ran 0.56 to
0.81 of its time on the 16 such shapes of the RTX 3060 Ti sweep and 0.72 to
0.83 on the 5 the RTX 5070 shared sweep timed, among them 256^3, which the
schedule search of #93 found faster in larger tiles; `Default` takes it
there, and keeps the 16x16 tile over a view read in place, which no sweep
timed in the 32x32 tile. Twelve of the
changed shapes have no 64x64 time on the RTX 5070, among them 8x65x97x81,
which took 0.93 of the scalar stage's time on the RTX 3060 Ti. The sweep and
the scoring are in
[benchmarks/2026-11-14-cuda-matmuls](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-14-cuda-matmuls).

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
  two rows, which share each element of the right operand they read
  ([lanes in two rows](#lanes-in-two-rows)).
- Elsewhere it has 4 lanes, from K = 32 (`cpu_narrow_lanes_min_k`) and 4
  outputs: a group of 4 may cross into the next row, where each lane reads its
  own operands, and a [tail](#loop-transformations) computes the outputs left
  over.
- Any other matmul stays scalar, as `9x21x13` and `300x17x300` do.

Only nonempty matmuls with positive K whose operands both have rank 2 or more
qualify. A qualifying matmul
with a [matmul epilogue](#matmul-epilogues) stays blocked, and each lane
evaluates the epilogue after its sum. Vector matmuls
retain their automatic scalar schedules, and CPU sums and means use
[split sums](#cpu-split-sums) or [output lanes](#cpu-output-lanes). `Baseline`
stays scalar.

### When a matmul takes lanes

The rule comes from the sweep [below](#lanes-against-the-block-kernels),
which timed the scalar stage and lanes of each width on 220 shapes on each of
C and LLVM: one thread, a Ryzen 7 7800X3D, GCC 15.2.0 and clang 21.1.8, the
medians of the passes a shape has on a quiet machine. A rule says which
matmuls take lanes, of the width above. It is scored by the shapes where it
picks the slower of the scalar stage and the lanes, by its largest such loss,
and by how much slower its pick is than that of the rule it replaces, on any
shape. The rule replaced was a table of minimum M, K and N for each backend:
C took lanes from M >= 8, K >= 64 and N >= 8, LLVM from M >= 8, K >= 8 and
N >= 16, or from K >= 64 where N is 8, and a batched matmul on either only
from K = 32.

| Rule | C: slower pick, largest loss | LLVM: slower pick, largest loss | Slower than the tables by at most, C and LLVM |
|---|---|---|---|
| The tables (replaced) | 105 of 220, 20.82 | 69 of 220, 22.05 | |
| Lanes on every matmul | 4, 1.43 | 8, 1.54 | 1.43, 1.54 |
| Lanes along a row, else 4 from K = 32 (selected) | 14, 2.70 | 9, 3.35 | 1.00, 1.00 |
| Lanes along a row, else 4 from K = 16 | 10, 2.49 | 13, 3.35 | 1.07, 1.42 |
| Lanes along a row only | 32, 3.58 | 27, 3.43 | 2.04, 1.82 |
| Lanes from K = 32 | 62, 7.96 | 57, 4.08 | 1.00, 1.14 |

The selected rule decides 91 C and 60 LLVM shapes differently from the
tables, and on every one its pick was the faster in each counted pass. On
the 24 shapes of the 16-thread passes it is never slower than the tables
either. Some of the changed shapes, in ms:

| M x K x N | Backend | Tables | Rule | Scalar | Lanes |
|---|---|---|---|---:|---:|
| 300x17x300 | LLVM | 4 lanes | scalar | 0.0840 | 0.1188 |
| 1x512x512 | LLVM | scalar | 32 lanes | 0.4307 | 0.0195 |
| 1x512x512 | C | scalar | 32 lanes | 0.4094 | 0.0197 |
| 256x48x256 | C | scalar | 32 lanes | 1.911 | 0.1866 |
| 32x32x32 | C | scalar | 32 lanes | 0.0107 | 0.0014 |
| 12x32x16x32 (`QK^T`) | C | scalar | 32 lanes | 0.0625 | 0.0079 |
| 12x512x16x512 (`QK^T`) | LLVM | scalar | 32 lanes | 3.168 | 2.719 |
| 512x512x1 | C | scalar | 4 lanes | 0.1411 | 0.0405 |
| 31x47x29 | C, batch of one | scalar | 4 lanes | 0.0161 | 0.0098 |
| 8x8x16 | LLVM, batch of one | scalar | 16 lanes | 0.00021 | 0.00020 |

Lanes along a row took 0.02 to 0.95 of the scalar stage's time on all 366
such shapes, 0.57 or less on C. LLVM gains least at short K, where clang's
scalar loop is already fast: 0.82 to 0.95 on 8x8x16, 16x16x16, 24x24x24 and
256x4x256. Four lanes took
0.28 to 0.82 from K = 47. Below K = 32 they won on some shapes, 0.37 on C's
300x17x300 and 0.30 to 0.53 on 12x12x12, and lost on others: 1.41 on LLVM's
300x17x300, 1.38 to 1.54 on batches of 7x13x11 and 1.06 to 1.10 on batches of
9x21x13. The rule leaves all of those scalar, so "lanes on every matmul"
picks the faster on more shapes and still loses to the tables on those. The
sweep has no K below 4. `cpu_matmul_rule.py` and its output, with every
changed shape and its times, are in
[benchmarks/2026-11-13-default-recipe](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-13-default-recipe).

Card #95 timed the same 220 shapes per backend on an Intel Core i7-12700,
one thread, GCC 13.3.0 and clang 18.1.3, three passes. The rule still picks
the faster of scalar and lanes on more shapes than the tables, 63 slower
picks against 99 on C and 34 against 60 on LLVM, but 27 of the C shapes it
changed and 10 of the LLVM ones ran slower than under the tables, LLVM's by
at most 5% and C's by up to 1.35. Every such C shape has lanes equal to N,
16 or 32, and there the two machines disagree by their compilers: GCC 13.3
ran a group of lanes that spans the whole row 5 to 8 times slower than half
as many lanes (0.0107 against 0.0014 ms on 32x32x32), where its code for the
row's constant column offset spills the accumulators, while GCC 15.2 ran the
same source fastest, half the lanes costing a median 1.19 times. A plan
cannot depend on the compiler that will run it, so `Default` keeps the rule.
The times and scores are in
[benchmarks/2026-11-14-cpu-matmul-lanes](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-14-cpu-matmul-lanes).

### Lanes in two rows

The schedule search of #93 found C's and LLVM's 512^3 matmuls faster with 2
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

Over the 110 C and 143 LLVM shapes that took a block kernel when the sweep
ran, as the ratio of the recipe's time to that kernel's:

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

Before and after for some of those shapes, in ms: the block kernel the shape
took, then the lanes that replace it:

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
them that took a C block kernel, the selected lanes took 0.22 to 1.00 times
the kernel's time, median 0.28. LLVM kernels run on the calling thread.

The sweep also timed lanes along rows and columns together, on the shapes
where 4 divides M and 8 divides N. A block of 4 rows by 8 columns took 0.65 to
1.13 times the selected lanes' time on LLVM, median 0.90, and 2.0 to 5.6 times
on C, where GCC does not vectorize it. No mode selects one.

### Batched CPU blocks

A batched or broadcast matmul takes the lanes of its per-matrix K and N by
the same two rules. So attention's `[heads, T, d]` products block like a
`[T, d]` matmul of the same K and N, and a batch of one blocks like the 2D
matmul it contains.

A sweep of 196 batched shapes on lyrica (Ryzen 7 7800X3D, clang 23.1.4 for
generated C and LLVM, Release, one thread), run twice, measured batches on
the handwritten block4 and block8 kernels that lanes have since replaced
([lanes against the block kernels](#lanes-against-the-block-kernels) has
their times on the same shapes). It
forced scalar, block4 and block8 on each shape's `Default` plan and timed
whole `run_into` calls, medians of 7 samples with the variant order rotating.
Each sample alternates two input sets into a NaN-poisoned output and compares
every blocked output bit for bit with the scalar result for its set. The
shapes below are batches x M x K x N, in ms, the mean of the two runs'
medians. The sweep program, its data and `analyze.py`, which counts for a
candidate rule the blocked shapes slower than scalar in any run and in every
run, are in
[benchmarks/2026-11-10-cpu-batched-blocks](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-10-cpu-batched-blocks).
Its `Default` and `default_plan` columns are the selection of the builds
that ran it.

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

In that sweep the block kernels ran 0.54-0.95x scalar's speed on all 38 LLVM
shapes of K = 8 to 24, batches of one among them: at such K the scalar loop
is already fast, 6x faster than C's at 12x512x16x512. From K = 32 they ran
1.09-16x faster. Lanes along a row do not lose at short K: on the attention
shapes of K = 16 in the [lanes sweep](#when-a-matmul-takes-lanes), 16 and 32
lanes took 0.73 to 0.86 of the scalar stage's time on LLVM and 0.13 to 0.18
on C.

With the block kernels, on a 2D-equivalent `[1, 1024, 1024]` by `[1, 1024, 1024]`, C `Default` went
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
`Default` therefore gives a C or LLVM sum or mean stage of 32 or more
terms over a run of trailing axes, such as a row sum, the
[transformation](#loop-transformations) `{TransformKind::Group, 1, P}`, which
adds the terms into P partial sums and combines them in the fixed order given
under [reductions](operations.md#reductions): 8, 16 from 128 terms and 32 from
1,024 (`cpu_split_sum_partials` in `recipe.cpp`, measured
[below](#how-many-partials)). On x86-64, GCC keeps the partial sums in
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
domains, and together with lanes. The measurements below are of 8 partial
sums; [how many partials](#how-many-partials) compares 4 to 64.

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

### How many partials

Card #95 timed row sums of 32 to 4,096 terms, at 2^18 and 2^22 elements, in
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
terms in 0.77 of the time with 16. The schedule search of #93 found the same
direction on a Ryzen 7 7800X3D, 32 partials at 0.57 of 8 on C and 16 at 0.80
on LLVM for 4,096 rows of 1,024 terms; no sweep there covers the other row
lengths. The program, the passes and the scoring are in
[benchmarks/2026-11-14-cpu-split-sums](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-14-cpu-split-sums).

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
[`benchmarks/2026-11-16-cuda-scatter-ir`](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-16-cuda-scatter-ir).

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

Under `Default`, the CUDA reduction rules of
[the default recipe](#the-default-recipe) give each reduction one of four
launches. `Baseline` keeps one thread per output
in 256-thread blocks.

| Reduction | Launch |
|---|---|
| Over trailing axes, unfused, 32 to 256 terms that 32 divides, an output count that 64 divides and at least 128 outputs per term | the [reduction tile](#explicit-cuda-reduction-schedules), `CUDA reduction tile`: 64 outputs to a block, chunks of 32 terms, each output added in the scalar order |
| Any other reduction with a nonempty output and 32 or more terms, over trailing axes or with at most 1,024 outputs, except a sum or mean over other axes of fewer than 128 terms that the next row takes | a [tree](#cuda-tree-reductions): `reassociated tree sum` for a sum or mean, `exact tree min/max` for a min or max |
| Any other sum or mean with a nonempty output and domain, at most 4,096 outputs, and an output count that 32 divides | the scalar path in 32-thread blocks, `local(0,32)`; over other than trailing axes this takes sums of fewer than 128 terms from the tree, unless they evaluate a fused producer |
| Everything else | the scalar path in 256-thread blocks |

"Over trailing axes" means adjacent reduction axes followed only by
dimensions of 1. Empty outputs emit no launch, and empty domains keep the
scalar constant lowering.

A tree starts with 32 lanes per output. The lanes double while
`outputs * lanes * 2 <= 65536` and `lanes * 16 <= terms`, up to 1024; at 1024
lanes, the blocks double up to 32 under the same two limits with
`lanes * blocks` in place of `lanes`. A tree over other than trailing axes
with 256 or more outputs keeps 32 lanes. The sizes aim for about 64K threads
in flight with at least 8 terms per lane.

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

Each rule replaced a strict layout that `Default` selected for sums and means:
a 32-thread scalar block (scalar32 below), a one-output block whose thread 0
added chunks of 4,096 staged terms in order (staged4096), and for other shapes
the 256-thread scalar path. The measurements compare those layouts with the
launches above on an RTX 5070 (CUDA 12.8, Release): GPU events, medians of 7
samples after one warm-up with the variant order rotating, two passes of each
program with the rounds fixed beforehand. Times are microseconds, the means of
the two passes, which agree within 3.3% for the layouts and 5.8% for the lane
counts. A strict layout had to match the 256-thread scalar path bit for bit; a
tree had to repeat its own result bit for bit and stay within `2 n u sum|x|`
of it. The programs, CSVs and `analyze.py`, which prints every row, are in
[benchmarks/2026-11-12-cuda-strict-sums](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-12-cuda-strict-sums).
They need the deleted layouts, so they compile only at `d0403cb`.

**Trees against the strict layouts.** "Tree" is the tree the lane rule above
selects; the 32x32 tile is a handwritten kernel of the
[reduction tile](#explicit-cuda-reduction-schedules), which that section
measures against the tile of transformations.

| Sum | Outputs | Terms | 256-thread scalar | scalar32 | 32x32 tile | staged4096 | Tree |
|---|---:|---:|---:|---:|---:|---:|---:|
| `[1024,1024]`, axis 1 | 1,024 | 1,024 | 93.70 | 17.29 | 21.25 | 25.58 | 2.47 |
| `[64,8192]`, axis 1 | 64 | 8,192 | 203.56 | 132.37 | 164.53 | 22.05 | 2.66 |
| `[4096,256]`, axis 1 | 4,096 | 256 | 24.12 | 9.66 | 6.06 | 31.10 | 2.71 |
| `[257,513]`, axis 1 | 257 | 513 | 15.23 | 5.22 | 11.54 | 4.13 | 1.60 |
| `[1024,32]`, axis 1 | 1,024 | 32 | 3.72 | 1.22 | 1.26 | 3.86 | 1.21 |
| `[4096,32]`, axis 1 | 4,096 | 32 | 3.73 | 1.91 | 1.33 | 13.05 | 1.38 |
| `[16384,256]`, axis 1 | 16,384 | 256 | 47.24 | 32.87 | 11.98 | 121.80 | 8.12 |
| `[65536,64]`, axis 1 | 65,536 | 64 | 36.09 | 34.71 | 12.04 | 233.00 | 15.46 |
| `[131072,64]`, axis 1 | 131,072 | 64 | 65.67 | 64.62 | 22.70 | 468.20 | 30.05 |
| `[8,8]`, all axes | 1 | 64 | 1.25 | 1.25 | 1.23 | 1.25 | 1.24 |
| `[32,32]`, all axes | 1 | 1,024 | 7.08 | 7.06 | 10.36 | 3.65 | 1.28 |
| `[512,512]`, all axes | 1 | 262,144 | 1,633.74 | 1,633.67 | 2,471.16 | 617.41 | 2.15 |
| `[1023,1025]`, all axes | 1 | 1,048,575 | 6,984.37 | 6,763.40 | 13,877.95 | 2,521.26 | 3.15 |

On one-output sums a tree ran level with staged4096 at 64 terms and then
pulled away, to 3.15 against 2,521 at 1,048,575 terms. Below 32 terms, where
no tree is selected, staged4096 and the 256-thread path ran within 2% of each
other at the cost of one launch, 1.2. Over trailing axes the tree took 0.02 to
0.74 of the time of the layout it replaced from 64 terms up, and ran within 3%
of scalar32 on 1,024 sums of 32 and 63 terms. The 32x32 tile beat the tree on
the two 64-term sums of 65,536 and 131,072 outputs, ran within 4% of it at 32
terms and on the 64-term one-output sum, and lost elsewhere. The reduction
tile of transformations that replaced it is measured against the tree
[below](#the-tile-against-the-tree).

The largest difference between a tree and the strict sum was 0.205 of the
bound `2 n u sum|x|`. The 1,048,575-term sum differed by 1,423 ulps of its
result, less than 0.001 of its bound: see the
[mode contract](#graph-optimization-versus-schedules).

**32-thread blocks against 256-thread blocks.** These are the sums that keep
the scalar path. `Local(0, 32)` has scalar32's launch geometry and bits. One
pass of `thread_blocks.cpp` measured the three side by side:

| Sum | Outputs | Terms | 256-thread scalar | scalar32 | `Local(0, 32)` |
|---|---:|---:|---:|---:|---:|
| `[32,8]`, axis 1 | 32 | 8 | 1.21 | 1.22 | 1.21 |
| `[1024,16]`, axis 1 | 1,024 | 16 | 1.54 | 1.23 | 1.23 |
| `[1024,31]`, axis 1 | 1,024 | 31 | 1.63 | 1.22 | 1.22 |
| `[4096,16]`, axis 1 | 4,096 | 16 | 1.54 | 1.24 | 1.23 |
| `[4096,31]`, axis 1 | 4,096 | 31 | 1.62 | 1.21 | 1.21 |
| `[256,2048]`, axis 0 | 2,048 | 256 | 4.46 | 3.76 | 3.82 |
| `[64,4096]`, axis 0 | 4,096 | 64 | 1.71 | 1.36 | 1.25 |
| `[256,4096]`, axis 0 | 4,096 | 256 | 4.57 | 4.09 | 4.17 |
| `[1024,4096]`, axis 0 | 4,096 | 1,024 | 14.77 | 14.17 | 14.54 |
| `[64,256,64]`, axis 1 | 4,096 | 256 | 4.21 | 3.11 | 3.01 |
| `[256,8192]`, axis 0 | 8,192 | 256 | 4.92 | 4.65 | 4.74 |
| `[65536,4]`, axis 1 | 65,536 | 4 | 1.21 | 1.80 | 1.77 |

`Local(0, 32)` ran within 3% of scalar32, and 8% faster on `[64,4096]`. From
1,024 to 4,096 outputs it took 0.71 to 0.98 of the 256-thread blocks' time,
and in the two-pass sweep no sum of that size or smaller ran more than 1%
slower in scalar32 than in 256-thread blocks. At 8,192 outputs the 32-thread
blocks were 4% ahead, and at 65,536 outputs they lost on sums of 4 terms, so
the limit is 4,096 outputs (`cuda_sum_block_output_limit`). Min and max were
not measured in 32-thread blocks, nor were sums that evaluate a fused
producer.

**Trees over other than trailing axes.** There a tree's lanes read addresses
a row apart, and the scalar path's threads read neighbors.

| Sum over axis 0 | Outputs | Terms | 256-thread scalar | scalar32 | 32 lanes | 64 lanes | 256 lanes | Lane rule's tree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `[1024,128]` | 128 | 1,024 | 14.26 | 12.31 | 3.79 | 3.34 | 3.28 | 3.28 |
| `[4096,128]` | 128 | 4,096 | 53.14 | 47.25 | 12.66 | 10.21 | 10.17 | 10.13 |
| `[1024,256]` | 256 | 1,024 | 14.40 | 12.34 | 3.81 | 5.94 | 5.82 | 5.85 |
| `[4096,256]` | 256 | 4,096 | 54.58 | 47.29 | 12.71 | 21.62 | 20.84 | 20.84 |
| `[1024,512]` | 512 | 1,024 | 14.44 | 12.36 | 6.77 | 10.62 | 10.95 | 11.09 |
| `[1024,1024]` | 1,024 | 1,024 | 14.52 | 12.45 | 9.81 | 20.07 | 18.38 | 20.12 |
| `[4096,1024]` | 1,024 | 4,096 | 54.92 | 48.07 | 36.70 | 80.98 | 76.22 | 82.04 |
| `[256,4096]` | 4,096 | 256 | 4.58 | 4.09 | 9.99 | 16.82 | 18.87 | |

"Lane rule's tree" is the tree the doubling rule alone selects. From 256
outputs a 32-lane tree, whose block of 256 threads holds 8 outputs so that its
warps read neighboring addresses, took 0.45 to 0.65 of that tree's time on
sums of 1,024 and 4,096 terms; at 128 outputs and below the wider tree was
level or ahead. So such a tree keeps 32 lanes from 256 outputs
(`cuda_strided_narrow_tree_outputs`). At 1,024 outputs of 1,024 and 4,096
terms the wider tree lost to scalar32 and the 32-lane tree won. Maxima behaved
alike: 37.67 against 82.08 for 1,024 maxima of 4,096 terms. Past 1,024 outputs
(`cuda_strided_tree_output_limit`) the scalar path won, as in the last row,
and such a reduction keeps it. The sweep covered sums and maxima of 32 to
4,096 terms at 32 to 1,024 outputs, over the trailing and the leading axis.

Two of the 70 sums measured against the strict layouts are more than 5% slower
under this selection than under the layout it replaced: 1,024 sums of 63 and
of 64 terms over the leading axis took 1.45 as 32-lane trees, against 1.26 and
1.25 in scalar32 and 1.69 and 1.70 in 256-thread blocks. From 128 terms the
tree won there, 1.99 against 2.15.

Card #95 timed `local(0,32)` against the 32-lane tree on an RTX 3060 Ti, for
sums over axis 0 of 16 to 1,024 terms at 256 to 4,096 outputs, two passes
that agree within 15%. Below 128 terms the 32-thread blocks took 0.60 to 1.00
of the tree's time on all 19 sums the tree took, and 0.62 to 0.67 on 1,024
sums of 63 and 64 terms, so such sums take them again
(`cuda_strided_tree_min_terms`), unless they evaluate a fused producer,
which 32-thread blocks leave scalar. From 128 terms the two GPUs disagree:
the RTX 3060 Ti still ran 512 and 1,024 outputs faster in 32-thread blocks,
0.54 to 0.96 of the tree's time, and 256 outputs of 256 and 1,024 terms
slower, 1.19 and 1.52, while the tree led on the RTX 5070; those keep the
tree. Min and max keep it too: 32-thread blocks are measured only for sums.
The times are in
[benchmarks/2026-11-14-cuda-reductions](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-14-cuda-reductions).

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
    auto generated = generate(sum(x, std::vector<int>{1}), {genType::CUDA});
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
padded axes or with lanes outside its padded axis. For the scalar path in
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

The tile was measured against a handwritten kernel of it, which the CUDA
renderer wrote as text for a `ScheduleKind` of its own: a block of 256
threads loaded 32 outputs by 32 terms into `float tile[32][33]`, and 32 of
its threads added. The benchmark directory names the commit that has both.
Measured on an RTX 5070 (CUDA 12.8, Release): GPU events, medians of 7
samples after one warm-up with the variant order rotating, every call
compared bit for bit with the 256-thread scalar stage over alternating input
sets, two passes with the rounds fixed beforehand, which agree within 5.3%.
The 119 reductions are the sums the earlier
[strict-layout sweep](#measurements-behind-the-selection) measured the
handwritten tile on; 32 and 64 terms at 1,024 to 262,144 outputs; 33, 63, 65,
100 and 256 terms; output counts 32 and 64 do not divide; rank-3 inputs over
the last axis and the last two; and mean, min and max. Ratios are the
recipe's time over the handwritten tile's:

| Reductions | Count | Median | Range | More than 3% slower |
|---|---:|---:|---|---:|
| all | 119 | 0.92 | 0.46 to 1.55 | 18 |
| where the handwritten tile was the fastest of the scalar stage in 256- and 32-thread blocks, itself and the tree `Default` plans | 42 | 0.64 | 0.49 to 1.05 | 2 |
| sum | 93 | 0.96 | 0.46 to 1.55 | 16 |
| mean | 10 | 0.70 | 0.61 to 1.19 | 2 |
| min and max | 16 | 0.54 | 0.49 to 0.99 | 0 |
| output count 64 does not divide | 34 | 1.00 | 0.56 to 1.55 | 12 |

Times in microseconds, the means of the two passes. "Tree" is the tree
`Default` plans:

| Reduction | Outputs | Terms | 256-thread scalar | `local(0,32)` | Handwritten tile | Recipe | Tree | Recipe / handwritten |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sum` `[4096,32]`, axis 1 | 4,096 | 32 | 3.71 | 1.90 | 1.32 | 1.22 | 1.38 | 0.92 |
| `sum` `[262144,32]`, axis 1 | 262,144 | 32 | 65.93 | 63.65 | 24.94 | 13.54 | 43.35 | 0.54 |
| `sum` `[4096,64]`, axis 1 | 4,096 | 64 | 6.58 | 2.95 | 1.98 | 2.10 | 1.67 | 1.06 |
| `sum` `[8192,64]`, axis 1 | 8,192 | 64 | 6.61 | 5.14 | 2.20 | 2.29 | 2.68 | 1.04 |
| `sum` `[65536,64]`, axis 1 | 65,536 | 64 | 36.03 | 34.41 | 12.01 | 7.65 | 15.43 | 0.64 |
| `sum` `[131072,64]`, axis 1 | 131,072 | 64 | 65.59 | 64.41 | 22.66 | 13.74 | 30.01 | 0.61 |
| `sum` `[65536,100]`, axis 1 | 65,536 | 100 | 24.57 | 22.43 | 24.31 | 13.44 | 18.17 | 0.55 |
| `sum` `[16384,256]`, axis 1 | 16,384 | 256 | 47.16 | 32.80 | 11.96 | 8.61 | 8.11 | 0.72 |
| `sum` `[65536,256]`, axis 1 | 65,536 | 256 | 258.19 | 242.30 | 116.73 | 108.11 | 107.84 | 0.93 |
| `sum` `[1024,1024]`, axis 1 | 1,024 | 1,024 | 93.53 | 17.26 | 21.15 | 18.80 | 2.47 | 0.89 |
| `sum` `[1000,64]`, axis 1 | 1,000 | 64 | 6.58 | | 1.88 | 2.55 | 1.23 | 1.35 |
| `sum` `[4097,64]`, axis 1 | 4,097 | 64 | 6.60 | | 1.99 | 2.63 | 1.67 | 1.32 |
| `sum` `[65537,64]`, axis 1 | 65,537 | 64 | 36.25 | | 12.06 | 8.30 | 15.51 | 0.69 |
| `sum` `[257,513]`, axis 1 | 257 | 513 | 15.16 | | 11.48 | 17.77 | 1.61 | 1.55 |
| `sum` `[512,512]`, all axes | 1 | 262,144 | 1,633 | | 2,471 | 2,933 | 2.16 | 1.19 |
| `sum` `[256,256,64]`, axis 2 | 65,536 | 64 | 36.14 | 34.52 | 12.05 | 7.67 | 15.48 | 0.64 |
| `sum` `[65537,4,16]`, axes 1 and 2 | 65,537 | 64 | 36.25 | | 12.07 | 8.30 | 15.51 | 0.69 |
| `mean` `[65536,64]`, axis 1 | 65,536 | 64 | 36.19 | 34.76 | 12.04 | 7.67 | 15.52 | 0.64 |
| `min` `[65536,64]`, axis 1 | 65,536 | 64 | 35.91 | 33.36 | 15.10 | 7.88 | 25.27 | 0.52 |
| `max` `[65536,64]`, axis 1 | 65,536 | 64 | 35.90 | 33.34 | 15.10 | 7.87 | 25.25 | 0.52 |

Where the handwritten tile was the fastest variant, the recipe took 0.49 to
0.97 of its time on 40 of the 42 reductions. The other two are 8,192 sums of
64 terms, 4% slower, and one sum of 64 terms, 5% slower at 1.27 against 1.21
microseconds, where every variant costs one launch.

Every thread of the recipe's block adds, where 32 of the handwritten block's
256 did, which is what the recipe gains once the blocks fill the GPU. It
loses where few blocks run and the time is a chunk's latency, because a
thread of the recipe copies 32 elements a chunk and a thread of the
handwritten kernel 4: 4,096 sums of 64 to 100 terms ran 6% to 15% slower, and
one-output sums of 256 terms or more 17% to 19%. A padded block's copies
select their row, which cost 32% and 35% on 4,097 and 1,000 sums of 64 terms
and 55% on 257 sums of 513; at 65,537 sums of 64 terms the recipe took 0.69
of the handwritten tile's time, against 0.64 at 65,536. On each of those
slower reductions a tree, or the scalar stage in 32-thread blocks, was the
fastest variant.

Blocks of 32 to 256 outputs and chunks of 16 to 64 terms, against the
handwritten tile on the same 119 reductions:

| `reduction_tile(stage, outputs, steps)` | Median | Range | More than 3% slower | Median where the handwritten tile was fastest |
|---|---:|---|---:|---:|
| 32, 32 | 0.93 | 0.47 to 1.65 | 28 | 0.70 |
| 64, 32 | 0.92 | 0.46 to 1.55 | 18 | 0.64 |
| 128, 32 | 0.94 | 0.46 to 1.60 | 29 | 0.67 |
| 256, 32 | 1.00 | 0.48 to 1.74 | 45 | 0.73 |
| 64, 16 | 0.98 | 0.31 to 1.47 | 43 | 0.71 |
| 64, 64 | 0.91 | 0.56 to 1.49 | 35 | 0.69 |

The recipe was also more than 3% faster than the tree `Default` plans on 50
of the 93 reductions it plans one for: sums and means of 32 terms from 4,096
outputs and of 33 to 100 terms from 8,192, and min and max. The programs, both passes
and their analysis are in
[benchmarks/2026-11-13-cuda-reduction-tile](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-13-cuda-reduction-tile).

### The tile against the tree

Card #95 timed the tile against the tree `Default` plans again on an RTX 3060
Ti (CUDA 12.9), with the same 119 reductions and checks, two passes that
agree within 15%. On the 85 reductions where `Default` planned a tree and the
tile applies, a rule's pick was more than 3% slower than the other on:

| Rule | RTX 3060 Ti: reductions, largest loss | RTX 5070: reductions, largest loss |
|---|---|---|
| always the tree | 28, 1.61 | 47, 3.58 |
| the tile for min and max only | 14, 1.50 | 35, 3.20 |
| the tile from 4,096 outputs that 64 divides | 14, 1.48 | 21, 3.01 |
| the tile where 64 divides the outputs, 32 divides the terms, the terms are at most 256 and the outputs at least 128 per term (`Default`) | 8, 1.24 | 15, 3.01 |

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
[benchmarks/2026-11-14-cuda-reductions](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-14-cuda-reductions).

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
auto generated = generate(sum(x), {genType::CUDA});
auto &stage = generated.plan.stages.at(0);
stage.schedule = tree_reduction_schedule(1024, 8); // group(1,32)+group(1,32)+group(1,8)
stage.reason = "explicit split tree sum";
auto code = generate_cuda(generated.plan, generated.kernel_name);
generated.source = std::move(code.source);
generated.launches = std::move(code.launches);
```

## Bounded opt-in tuning

`CudaJitOptions::tune.enabled` explicitly enables runtime comparison of two
existing strict matmul schedules. Source-only `generate` never tunes, needs no
GPU, and has no tuning option. `GenerateOptions`, the `Default` schedule
and its automatic thresholds are unchanged. Tuning does
not rerun graph optimization, change fusion or partition stages. Fixed reduction
schedules remain exactly as requested.

The two candidates set every eligible matmul stage to scalar or a strict tile.
The tiled candidate keeps the [blocks](#blocks-and-shared-tiles) a stage of
the requested plan has, whatever their size, and uses tile16,
`shared_tile(stage, 1)`, for every other eligible stage.
Eligibility follows explicit tile legality, not the automatic crossover threshold.
It includes small, batched and broadcast rank-at-least-two matmuls with positive
K and a nonempty output of at least 2 rows and 2 columns. Vector, zero-K,
empty, one-row and one-column matmuls remain as requested.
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

One untimed warmup runs scalar then tiled. Three timed rounds alternate tiled/scalar,
scalar/tiled, tiled/scalar. GPU events cover all selected stages as one resident
execution, excluding allocation, copies and comparisons. Medians select the tiled
candidate only if it improves on scalar by at least 1%. Ties and smaller improvements select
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
fallback schedules. It also includes the compute target, device limits and
UUID, and the exact NVRTC options. The build, NVRTC library and driver cannot
change while the process runs, so they are not part of it. `reuse_scratch` is part of the key because it changes the measured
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
`Kernel::compile` gets. `options.graph` and `options.cuda.tune.enabled` are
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
| `Group` | the `Reduce` axis of a reduction | 8, 4, 16, 2, 32 partials | C and LLVM: one group, of a sum or mean. CUDA: 32, then a block's warps, then blocks ([groups](#groups)) |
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
and an unfused scatter between its lowering and the scalar stage. An
elementwise stage, a gather, and a stage with an empty output or domain have
no move. Assembly lowers no transformation, so its stages have only the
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
  each batch, each compile and each timing round, so a search overruns it by
  at most one of those. The unfinished batch is dropped, the selection so far
  stands, and `complete` is false. A budget of 0 returns the requested kernel
  without compiling anything.

`ScheduleSearch::rounds` counts the rounds that measured a plan.

A trial's native compile (C and LLVM) may take `compile_timeout`, 10 s by
default, or the `options.native.compile_timeout` the search was given if that
is shorter. A compile that runs longer is stopped and its plan is rejected
like one that fails to compile, and the search goes on with the next plan.
NVRTC compiles CUDA plans inside the process and cannot be stopped, so CUDA
trials have no compile timeout.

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
on device buffers (`CudaTimings::execution_ms`), without transfers. Times are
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
([aa_timing.cpp](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/2026-11-15-schedule-search-limits/aa_timing.cpp)).

Trials are hidden from `intellect inspect`, `profile` and `bench`; the kernel
compiled from the selection is captured as usual.

### Cached selections

A complete search stores its selection in `cache_directory`, by default
`schedules` beside the [JIT module cache](api.md#module-cache). The next
search for the same workload on the same device applies the record without
compiling or running anything and reports `cache_hit`. The key covers:

- the requested kernel's source, which holds every shape, constant, stage and
  requested schedule, its backend, and the sum order of its mode
- on the CPU, the processor's model (its brand string on x86; elsewhere only
  the architecture), the thread count and the JIT compiler's path, size and
  modification time
- on CUDA, the device's name
- the intellect version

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
kernel's key and the schedules of its stages.

### Measured selections

What the search selected on one machine, from
[benchmarks/2026-11-13-schedule-search-moves](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-13-schedule-search-moves):
Ryzen 7 7800X3D, RTX 5070 (driver 595.99.02, CUDA 12.8), a Release build with
GCC 15.2.0 compiling C kernels and clang 21.1.8 compiling LLVM kernels, cache
off, the limits of then (four rounds and a budget of 10 s), nothing else
running. Times are the search's
own medians in ms per run of the kernel, from the first of two runs. "Moves"
is 0 where the search kept the requested plan, 1 where the selection is one
move from the requested schedule or from the scalar stage (a seed or a single
step), and 2+ where it is further away.

| Requested plan | Requested | Selected | Requested ms | Selected ms | Moves |
|---|---|---|---:|---:|---|
| C `Baseline` matmul 512^3, 1 thread | scalar | `unroll(0,32)+split(0,16)+unroll(0,2)` | 204.5 | 8.191 | 2+ |
| C `Default` matmul 512^3, 1 thread | `unroll(0,32)` | `unroll(0,32)+split(0,16)+unroll(0,2)` | 9.812 | 8.220 | 1 |
| C `Default` matmul 512^3, 16 threads | `unroll(0,32)` | `unroll(0,32)+split(0,16)+unroll(0,2)` | 1.259 | 1.005 | 1 |
| LLVM `Baseline` matmul 512^3 | scalar | `unroll(0,16)+split(0,32)+unroll(0,2)` | 220.5 | 8.566 | 2+ |
| LLVM `Default` matmul 512^3 | `unroll(0,32)` | `unroll(0,32)+split(0,16)+unroll(0,2)` | 9.895 | 9.410 | 1 |
| LLVM `Default` matmul 300x17x300 | scalar | scalar | 0.0839 | 0.0839 | 0 |
| C `Default` matmul 16x300x17x300 | scalar | `unroll(0,4)+split(0,75)+unroll(0,2)` | 7.097 | 1.623 | 2+ |
| LLVM `Default` matmul 32x12x12x12 | scalar | `unroll(0,4)+split(0,3)+unroll(0,2)` | 0.01354 | 0.00309 | 2+ |
| LLVM `Default` matmul 256x256x2 | `unroll(0,4)` | `unroll(0,32)` | 0.01896 | 0.00933 | 1 |
| C `Default` conv2d [8,16,32,32], 3x3 to 32 channels, 1 thread | `split(0,900)+unroll(0,8)` | the same | 4.646 | 4.646 | 0 |
| LLVM `Default` conv2d, the same | `split(0,900)+unroll(0,8)` | `split(0,900)+unroll(0,8)+unroll(2,4)` | 3.911 | 2.038 | 1 |
| LLVM `Baseline` conv2d, the same | scalar | `split(0,900)+unroll(0,8)+unroll(2,4)` | 15.34 | 2.107 | 2+ |
| C `Default` sum over rows of [4096, 1024], 1 thread | `group(1,8)` | `group(1,32)` | 0.2681 | 0.1520 | 1 |
| CUDA `Default` matmul 256^3 | 16x16 tile | that tile and `unroll(0,8)`: 8 lanes a tile apart along the rows | 0.01739 | 0.01134 | 1 |
| CUDA `Default` matmul 1024^3 | 64x64 tile | 80x80 tile: `shared_tile(stage, 5)`, padded | 0.2308 | 0.2220 | 1 |
| CUDA `Default` `QK^T` [12,512,64] by [12,512,64] transposed | 64x64 tile | 128x128 tile: `shared_tile(stage, 8)` | 0.04406 | 0.03795 | 1 |
| CUDA `Default` matmul [12,128,64] x [12,64,128] | scalar | 64x64 tile | 0.01531 | 0.00539 | 1 |
| CUDA `Default` matmul [12,256,64] x [12,64,256] | 64x64 tile | the same | 0.01345 | 0.01345 | 0 |
| CUDA `Baseline` max over rows of [4096, 1024] | scalar | `group(1,32)+group(1,2)` | 0.09542 | 0.00934 | 2+ |
| CUDA `Default` max over rows of [4096, 1024] | `group(1,32)` | `group(1,32)+group(1,2)` | 0.01053 | 0.00926 | 1 |
| CUDA `Default` max over rows of [65536, 64] | `group(1,32)` | `local(0,64)+share(2,32)`, the reduction tile | 0.02754 | 0.00929 | 1 |
| CUDA `Default` sum over rows of [65536, 64] | `group(1,32)` | `local(0,64)+share(2,32)` | 0.01737 | 0.00923 | 1 |
| CUDA `Baseline` conv2d, as above | scalar | `split(0,900)+unroll(0,4)+split(2,30)+unroll(2,2)` | 0.03577 | 0.01941 | 2+ |
| CUDA `Default` conv2d, as above | `split(0,900)+unroll(0,4)+unroll(2,2)` | the same | 0.01977 | 0.01977 | 0 |

Of the 66 searches of the first run, 9 kept the requested plan, 39 selected a
plan one move away and 18 one further away, and none rejected a plan. The
plans further away are ones no builder writes: lanes along a matmul's rows
and columns at once, on which the two rows share each load of the right
operand; a convolution's lanes along two of its output axes; and a tree of 64
threads, where the seeds have 32, 256 and 1024.

The `Default` rows are measurements against
[the default recipe](#the-default-recipe) as it was before card #95, which
re-measured these findings on a second machine and changed the rules that
recipe's tables name. Its pick was the fastest plan the search found for LLVM's 300x17x300, for
C's convolution and for the CUDA batches and convolution that keep their
plans. Elsewhere the search found a faster one: 2 more lanes along a column
on the 512^3 matmuls, at 0.80 to 0.95 of the 32 lanes' time; lanes for the
small-K batches the recipe leaves scalar, at 0.23; a second lane axis for
LLVM's convolution, at 0.52; 16 or 32 partials in place of 8 on a long row
sum, at 0.57 on C and 0.80 on LLVM; a reduction tile in place of a tree on
65,536 reductions of 64 terms, at 0.34 for a maximum and 0.53 for a sum; and
matmul tiles of other shapes than 16x16 and 64x64, at 0.65 to 0.96.

Every search of a kernel of one or two stages ended on its own, in 0.07 to
6.8 s; the longest are the 512^3 matmuls searched from the scalar stage,
which takes 0.2 s a run. A kernel of more stages reached the budget of then:
the loss of a two-layer perceptron, 4 stages under `Default` and 9 under
`Baseline` on CUDA, measured 80 and 93 plans on CUDA in 10 s without
finishing its first round and returned the fastest so far, 0.0131 against
0.0151 ms under `Default`. With 60 s the same searches ended on their own
after 211 plans and 21 to 25 s, at 0.0113 against 0.0150 ms.

The same kernels searched again under today's limits, beside the limits of
then
([benchmarks/2026-11-15-schedule-search-limits](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-15-schedule-search-limits)):
no search took more than three rounds under either, so the round limit
stopped none of them, and the 2% rule ended every one. The budget stopped
only the perceptron's loss, on CUDA in both runs and on C in one; without it
the CUDA searches ran 14.7 to 31.1 s and measured 141 to 275 plans. Every
other selection took the same time within the noise of two runs.

A search's time grows with its kernel's stages, since each round visits
every stage and each trial compiles and times the whole kernel. The
transformer example's two single kernels on the CPU, of 49 and 55 stages,
took 209 to 231 s (381 plans) and 368 s (621 plans), with other builds
running on the machine. Give such a search a `budget`.

The search is greedy within its beam, and the LLVM 512^3 rows show it. From
`Default`'s 32 lanes it selected 2 more lanes along a column, 9.41 ms. The
`Baseline` search of the same matmul found 16 lanes by 2, 8.57 ms: under
`Default` the 16 lanes are a seed that did not stay in the beam of 2, so the
step after them was never measured.

The second run selected the same plan in 55 of the 66 searches, and where it
did the times differ by at most 7.1% on the CPU and 2.6% on CUDA. Three of
the others are near ties, such as 16 against 32 partials on C's row sum, and
eight are the perceptron loss, whose small stages have several plans within
noise of each other. `analysis-cpu.txt` and `analysis-cuda.txt` in the
directory list every search.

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
  kernel. A requested `options.cuda.tune` then tunes the selected kernel as
  before.
- A `jit()` function searches when it traces for a call, with the placeholders
  of the trace holding that call's inputs, so the search checks and times its
  plans on real values, and `fn` sees those values instead of zeros. A
  function that runs as a program (C, CUDA) searches each stage of the
  program; one that compiles a kernel per output (LLVM, assembly) searches
  each kernel. `compile(shapes)` of a function that takes inputs does nothing
  while the switch is on, since there is no call to take values from; the
  first call traces and searches. A WebGPU function traces and compiles as it
  does with the switch off.
- `Optimizer::compile` and `nn::compile_resident` take no inputs, so they
  search when they compile, on the parameters, data and optimizer state they
  read then. They search programs on C and CUDA and a kernel per output on
  LLVM; `compile_resident` takes no LLVM.
- WebGPU kernels and programs are not searched: WGSL stages have no moves.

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

What it costs, measured on a Ryzen 7 7800X3D on 16 threads and an RTX 5070,
before `Default` was retuned in #185
([benchmarks/2026-11-15-compile-search](https://github.com/KrispWaffle/intellect/tree/main/benchmarks/2026-11-15-compile-search)):

| Program | Off | On, first run | On, later run |
|---|---:|---:|---:|
| `BEAM=2 intellect examples/training/transformer.cpp`, CPU | 4.5 s | 141 s | 1.3 s |
| the same, CUDA | 7.4 s | 187 s | 8.6 s |
| Adam step of width 128, C: compile | 2.6 s | 106 to 108 s | 0.1 s |
| the same, LLVM, a kernel per output: compile | 22 s | 417 to 419 s | 5.6 s |
| the same, CUDA: compile | 4.5 s | 126 to 140 s | 4.6 s |
| inference program of width 128: compile | 0.4 to 1.1 s | 31 to 40 s | 0.04 to 1.1 s |

The first run searches every kernel with moves, a stage at a time, and a
later run takes every selection from the cache. A first run on CUDA also
waits for the driver to compile each trial's PTX, while the driver's own
cache of compiled code is empty: 720 s instead of 98 s for the example with
`--steps 20 --layers 1`. On these models the selections gain little: the
width-128 step takes 3 to 6% less time on C and 4% less on LLVM, and the
same on CUDA and in inference, within the spread of two passes. Most of their
kernels take under 25 us, mostly dispatch and launch.

`compile_search_tally()` counts what the switch has done in the process:
kernels with moves that it searched, how many of those the cache answered,
and how many plans the searches measured.

The [CUDA first-run tuner](#bounded-opt-in-tuning) stays as it is. Its two
candidates, the scalar matmul and the 16x16 tile, are among the search's
moves, but it is an opt-in option of single kernels with its own contract (a
budget at the first run, decisions in memory), and removing a public option
is a change of its own. With both on, the tuner works on the kernel the
search selected; programs reject tuning, with the switch on or off.

### Limits

- Programs are searched a stage at a time. The search does not change how a
  program is partitioned into stages, and does not time the program as a
  whole.
- Partition and fusion are fixed by the requested plan; the search does not
  compare `Baseline` stages with `Default` stages.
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
  recording scalar fallback reasons for the others. A block policy that blocks
  no stage, such as every policy on a reduction, renders the scalar source, so
  its plan is recorded but only `scalar` is timed.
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
- `config.json` uses CPU schema version 2 and records policies, plans and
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

- `--schedule baseline|default|tile16|scalar-reduction|all|reductions|LIST`
  defaults to `baseline`, so an unqualified run measures the scalar schedule.
  `LIST` is comma-separated. Unknown, duplicate or empty names exit 2.
  `all` means `baseline,default,tile16`; use `reductions` for
  `default,scalar-reduction`.
- `--mode both|allocate|reuse` defaults to `both`. `allocate` sets
  `reuse_device_buffers=false`; `reuse` is the API default.
- `default` is `ScheduleMode::Default`. `tile16` starts from the `Default`
  plan and forces 16x16x16, `shared_tile(stage, 1)`, on every legal matmul
  stage: rank >= 2 operands, K > 0 and a nonempty output of at least 2 rows
  and 2 columns. Illegal stages stay scalar and their reason gains
  `; tile16 not legal: ...`.
- `scalar-reduction` starts from `Default`, leaving partitioning and matmul
  choices unchanged, and forces every REDUCE stage to the 256-thread scalar
  path, which supports every shape, fused prologues and empty domains. An
  unexpected renderer rejection fails the benchmark instead of silently
  relabelling a fallback.
- The representative suite has 40 workloads: the earlier 33 elementwise,
  broadcast, reduction, composed and matmul cases, plus 7 reduction cases for
  long rows, many outputs, prefix/middle layouts, min, mean and max. Matmul
  references keep the host reference's order and rounding. Explicit tile16
  also supports the batched and broadcast matmuls below the
  [size threshold](#the-tile-size-threshold), which `Default` leaves scalar.
- The defaults are 3 warmups and 15 samples per case, mode and schedule.
  `--suite smoke` runs the first 8 workloads and `--case NAME` selects one.
- Each schedule compiles and takes one checked first call. Warmups and samples
  then rotate, so sample i runs schedule (i+p) mod S at position p. Outputs are
  NaN-poisoned before every call and checked outside timing against the strict
  host reference: bit for bit, or, for a variant whose plan reorders a sum,
  within `2 n u` of the larger of the element and the output's largest
  magnitude, with n the most terms of a reordered sum and u = 2^-24.
- Every variant asserts that each nonempty stage maps to a launch with the same
  destination, reads, kind and tile, so a tile label cannot hide a scalar
  fallback.
- Timed rows keep graph optimization on. `--verify-corpus` adds untimed checks
  of every numeric test case for each schedule, both optimize settings and
  both modes.
- `--self-test` needs no GPU. It checks the matmul reference bitwise, the
  reordered-sum check with cases it must reject, and the selection, legality
  and canonical geometry of all four policies.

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
| `row-sum` | 257x513 | Baseline scalar and the explicit [reduction tile](#explicit-cuda-reduction-schedules) (`reduction-tile`) |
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
scalar versus the reduction tile isolates the reduction schedule. Residency and scratch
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
  their ordinary downloads are already in public-call time. The host path's reused
  device outputs keep the previous result, so one more untimed host call starts
  from poisoned device memory and must write every output. These check transfers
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
- Version 4 has `+epilogue` instead of `+bias` as a fused stage's
  `stage_schedules` suffix, and a fused matmul stage's value may be any
  [matmul epilogue](#matmul-epilogues) operation.
- Version 5 has the policies `baseline`, `default`, `tile16`,
  `scalar-reduction` and `staged32-reduction`. A `Default` plan may hold tree
  sums and 32-thread blocks, and `comparison` records the tolerance of a
  variant that reorders a sum.
- Version 6 has the policies `baseline`, `default`, `tile16` and
  `scalar-reduction`; no stage has a `cuda_reduction` schedule, and plans,
  summary and corpus rows have no `reduction_stages` count.
- Version 7 is the current CUDA format. It names a tree reduction `cuda_tree`
  and a shared-memory matmul tile `shared_tile`, the library's names for those
  layouts, instead of `cuda_tree_reduction` and `cuda_matmul`. CPU results use
  their separate schema version 2, which names an output block `unroll_flat`
  instead of `cpu_output_block` and times only the schedules that block a
  stage. The outer capture manifest remains version 1.

`validate()` in `tests/examples/test_cuda_bench.py` accepts only CUDA version 7,
the format the benchmark writes.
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
milliseconds from the 2026-10-18 captures, for the 256-thread scalar path,
which `scalar-reduction` forces, and a handwritten 32x32 kernel of the
[reduction tile](#explicit-cuda-reduction-schedules), which those captures
forced with a policy of its own. `Default` selects neither for these shapes;
the [RTX 5070 measurements](#measurements-behind-the-selection) compare both
with the trees it selects.

| Reduction | 256-thread scalar | Handwritten 32x32 tile |
|---|---:|---:|
| sum [1024,1024], axis 1 | 0.162816 | 0.040960 |
| mean [1024,1024], axis 1 | 0.162816 | 0.039936 |
| max [1024,1024], axis 1 | 0.165888 | 0.037888 |
| sum [64,8192], axis 1 | 0.351232 | 0.204800 |
| sum [4096,256], axis 1 | 0.045056 | 0.016384 |
| sum [257,513], axis 1 | 0.027648 | 0.018432 |
| sum [1023,1025], all axes | 14.910464 | 22.094849 |

Whole-call gains are smaller and noisier. For the 1024-square sum, forward wall
medians are 0.8778 and 0.7453 ms, versus the GPU-event row above. Reversing
creation order changes wall medians to 0.6083 and 0.4994 ms. Each public
kernel owns a separate context. Creation slot, copies, runtime work and clocks
therefore affect wall comparisons. Keep both order controls rather than
reporting an event ratio as an end-to-end speedup. Microsecond event
quantization and large tiny-case outliers also prevent a small-kernel policy
conclusion.

### Compile and first-call costs

Compilation is not part of any steady-state ratio above. CPU compile wall
ranged from 108.50 to 180.91 ms, with a median of 141.96 ms across distinct
workload/backend/schedule rows. CUDA forward compile wall ranged from 51.24 to
122.65 ms, with a median of 68.37 ms; NVRTC and module-load medians were
22.61 ms and 0.414 ms. These are single compile observations per row, not
repeated compile benchmarks or measured per-policy compile improvements.
Reference, codegen, first-call and warm timings remain separate in the CSVs.

Those measurements did not establish automatic crossover thresholds. The later
[lyrica CPU sweep](benchmarks.md#cpu-matmul-calibration-on-lyrica) calibrated
the block kernels on one Windows machine, and the
[lanes sweep](#when-a-matmul-takes-lanes) set the current
[CPU matmul rule](#cpu-matmul-selection) on one Linux machine.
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
  measurable effect on tiny shapes. These measurements predate
  [the tile size threshold](#the-tile-size-threshold), from which `Default`
  tiles 2D and batched matmuls.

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
