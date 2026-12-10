# API reference

This page describes the C++ library. Include `intellect.hpp`. Training helpers
live in `nn::` and the viewer in `viz::`; everything else is in the global
namespace. [Operations](operations.md) describes what each tensor operation
computes.

| To | Use | Section |
|---|---|---|
| Build input tensors | `tensor`, `zeros`, `ones`, `full`, `arange`, `eye` | [Creating tensors](#creating-tensors) |
| Compile an expression and run it on a device | `Kernel::compile(expression, device)` | [Execution](#execution) |
| Trace a function once per input shape and replay it | `jit(fn, options)` | [Function JIT](#function-jit) |
| Get source code without a compiler | `generate(expression, options)` | [Source generation](#source-generation) |
| Set the CPU compiler, threads and module cache | `CompileOptions::native`, `set_cpu_threads` | [CPU execution](#cpu-execution) |
| Differentiate, train and save models | `gradients`, `nn::` modules and optimizers, `nn::save` | [Gradients and training](#gradients-and-training) |

## Creating tensors

Each constructor returns a new ARRAY tensor that holds its values on the host,
like `tensor(shape, values)`.

- `zeros(shape)`, `ones(shape)` and `full(shape, value)` fill every element.
  `full` copies the bits of `value`, so `-0`, infinities and NaN payloads
  survive.
- `arange(stop)` and `arange(start, stop, step = 1)` follow `torch.arange`. The
  arguments are doubles, as PyTorch's scalars are, and the length is
  `ceil((stop - start) / step)` computed in double. Thus `arange(0, 0.3, 0.1)`
  has 3 elements and `arange(1, 1.3, 0.1)` has 4, as in PyTorch. Element `i` is
  `start + i * step` computed in double and rounded once to float32. A
  nonfinite argument, a zero step, or a step pointing away from `stop` throws
  `std::invalid_argument`. More than `INT_MAX` elements, or an element beyond
  float32's range, throws `std::overflow_error`. `start == stop` gives an empty tensor.
- `eye(n)` and `eye(n, m)` build an `[n, m]` matrix with 1 on the diagonal and
  +0 elsewhere.

Like every shape, a negative dimension throws `std::invalid_argument`. Like
every stored value, an array of more than `INT_MAX` elements throws
`std::overflow_error`. An unstored shape may count up to `INT64_MAX`, so
`numel()` returns `std::int64_t`; see
[limits on shapes](operations.md#broadcasting).

`numel()` is a tensor's element count, computed from `shape`. An ARRAY tensor
owns its values. `values()` returns them as a writable span and marks the
tensor as possibly changed for executors that keep inputs on a device; on a
const tensor, `values()` returns a read-only span and marks nothing. Both throw
`std::logic_error` unless `has_storage()`, which is true for an ARRAY that
holds `numel()` values. A CONST scalar such as `tensor(2.0f)` holds its value
in `const_value`. Tensors are graph nodes, so they cannot be copied. Code holds
them through `TensorPtr`, the alias of `std::shared_ptr<Tensor>` that
`frontend/tensor.hpp` declares beside `Tensor`; `nn::TensorPtr` names the same
type.

An ARRAY can hold narrow elements instead of float32 values, to cut the bytes
a kernel reads: f16 or bf16 bit patterns, unsigned integers of 8 or 4 bits, or
the e2m1, e4m3 and e8m0 codes of the
[microscaling formats](operations.md#narrow-inputs) that NVFP4 and MXFP8
weights are built from.
`tensor(shape, StorageType::BF16, bits)` keeps `bits`, a
`std::vector<std::uint16_t>` of `numel()` patterns, as given, and throws
`std::invalid_argument` for a type other than F16 and BF16 or another count.
`packed(shape, StorageType::U4, bytes)` keeps `bytes`, a
`std::vector<std::uint8_t>`, as given: one byte an element for U8, E4M3 and
E8M0, and for U4 and E2M1 two, element `i` in bits `(i & 1) * 4` of byte
`i >> 1`. It throws
`std::invalid_argument` for a type wider than 8 bits, a byte count other than
`storage_size(type, numel())`, or a set bit after the last element, so equal
bytes mean equal tensors. `storage_bits(type)` is the bits of one element and
`storage_size(type, n)` the bytes `n` elements take, rounded up to a whole
byte. `storage_type()` is `F16`, `BF16`, `U8`, `U4`, `E2M1`, `E4M3` or `E8M0`
for such a tensor and `F32` for every other one: no operation produces narrow
values. `bytes()`
returns any ARRAY's storage as raw bytes, 16- and 32-bit elements in host
order, `storage_size(storage_type(), numel())` of them.
A narrow tensor is read-only: both `values()` overloads throw
`std::logic_error`, and its `version` stays 0. `widen(t)` returns a new
float32 ARRAY holding each element widened exactly, subnormals, `-0`,
infinities and NaN payloads included and each integer to its value, or `t`
itself when it holds float32.
Every load a kernel makes of such an input widens it the same way, and all
arithmetic stays float32, so a run on narrow inputs gives the same bits as
the run on their `widen()`ed copies, within WGSL's
[floating-point latitude](webgpu.md#numerical-behavior) on WebGPU. C, LLVM, CUDA and WGSL read narrow
inputs; for assembly, `generate()` throws `std::invalid_argument` naming
the input binding, its shape and its storage, and no backend widens an input
on the host. See [narrow inputs](operations.md#narrow-inputs).

## Execution

`Kernel` is the common move-only executor. Include `intellect.hpp`, or include
`runtime/execution.hpp` directly. CPU execution uses C by default:

```cpp
#include "intellect.hpp"

auto x = tensor({3}, {1.0f, 2.0f, 3.0f});
auto w = tensor({3}, {2.0f, 2.0f, 2.0f});
auto bias = tensor({3}, {1.0f, 1.0f, 1.0f});
auto expression = x * w + bias;
auto kernel = Kernel::compile(expression);
auto first = kernel.run(); // {3, 5, 7}; each call returns a fresh vector.
std::vector<float> output(3);
kernel.run_into(output);  // Reuses caller-owned output storage.
```

The single options parameter is `CompileOptions`, implicitly constructible from
`Device`. Thus `Kernel::compile(expression, Device::cpu())` and
`Kernel::compile(expression, Device::cuda(0))` use the same entry point.
Omitted options, `{}`, and `CompileOptions{}` all select CPU for expressions.
Constructing a `Device` does not probe hardware or find a compiler.

| Device selection | Accepted `Backend` values | Default backend |
| --- | --- | --- |
| Omitted for an expression, or `Device::cpu()` | `C`, `LLVM`, `ASM` | `C` |
| Explicit `Device::cuda(ordinal)` | `CUDA` | `CUDA` |
| Explicit `Device::webgpu(ordinal)` | `WGSL` | `WGSL` |
| Explicit `Device::nerve(ordinal)` | `CUDA` | `CUDA` |

`Backend` names a source generator, not a device. `genType` is its former
name and remains an alias, so `genType::C` and `Backend::C` are the same value.
Setting `backend = Backend::CUDA` alone does not select CUDA for an expression.
Invalid device/backend pairs fail; no automatic GPU selection or silent fallback
occurs when a compiler or runtime is missing. CUDA execution requires an enabled
runtime and the explicitly selected GPU. Negative CUDA ordinals are invalid.
`Device::nerve` runs the same CUDA source on an NVIDIA GPU without calling the
CUDA driver library; see [Nerve](nerve.md) for where it runs.

| `CompileOptions` field | Default and applicability |
| --- | --- |
| `device` | Unset: CPU for expressions; infer kind from an existing artifact, with CUDA ordinal 0. |
| `backend` | Unset: C on CPU, CUDA on CUDA; existing artifacts keep their recorded backend. |
| `graph` | Unset: name `"kernel"`, optimize true, native x86 ABI, `ScheduleMode::Default`. Engage with `emplace()` only for expressions. |
| `native` | CPU only. The `JitOptions` compiler path, work root, 60-second compile timeout, artifact-retention, module cache and `shared_library` settings. |
| `cuda.context` | CUDA only. An optional shared `CudaContext`; its ordinal must equal the selected device. It does not select that device. |
| `cuda.reuse_device_buffers` | True; CUDA host execution retains allocations and skips [unchanged inputs](cuda.md#unchanged-inputs): a kernel skips a tensor input, and a `jit()` function a captured tensor, whose `version` has not moved since its last upload. |
| `cuda.reuse_scratch` | True; a kernel's scratch bindings share memory when their lifetimes allow ([scratch sharing](cuda.md#scratch-sharing-versus-allocation-retention)). A program's stages have no scratch, so `jit()` functions and training steps ignore it. |
| `cuda.graphs` | Unset by default; multi-launch kernels and programs replay as a [CUDA graph](cuda.md#cuda-graph-replay) when `reuse_device_buffers` is true and `stage_timing` is false. Set `true` to force graphs (even for one launch) or `false` for direct launches. |
| `cuda.timing` | False; GPU event timing in `timings().execution_ms` is opt-in ([GPU timing](cuda.md#gpu-timing)). Also enabled automatically by `stage_timing`, viz tracing, and `intellect profile`. |
| `cuda.stage_timing` | False; per-launch GPU times in `timings().stage_ms` are opt-in ([stage timing](cuda.md#per-stage-timing)). Falls back to direct launches when `cuda.graphs` is unset; rejected with explicit `cuda.graphs = true`. |
| `cuda.compile_cache_directory` | Empty, which disables the PTX cache. A directory keeps NVRTC's PTX for later compiles of the same source, by any process ([caches](benchmarks.md#ptx-cache)). |
| `nerve.context` | Nerve only. An optional shared [`NerveContext`](nerve.md#keep-buffers-on-the-device); its ordinal must equal the selected device. |
| `nerve.compile_cache_directory` | Nerve only. Empty, which disables the cubin cache. A directory keeps NVRTC's device code for later compiles of the same source, by any process ([cache](nerve.md#cache-compiled-code)). |
| `nerve.stage_timing` | Nerve only. False; per-launch GPU times in `timings().stage_ms` and `nerve_timings()` are opt-in ([stage timing](nerve.md#time-each-stage)). |

Nondefault settings for the inactive executor are rejected rather than ignored.
For example, CPU compilation rejects CUDA graphs, and CUDA compilation rejects a
native compiler path. Assigning an inactive setting its default value is harmless.
Graph optimization and scheduling are separate controls; to measure other
schedules for a kernel, use the [schedule search](performance.md#schedule-search).
`ScheduleMode::Default` splits C and LLVM sums and means of 32 or
more terms over trailing axes ([CPU split sums](performance.md#cpu-split-sums)), and on CUDA
it folds sums and means as [trees](cuda.md#tree-reductions) and in
[row groups](performance.md#cuda-row-groups). These reassociate additions, so
under `Default` sums and means may round differently from `Baseline` on every
backend but assembly; everything else keeps `Baseline`'s bits, and repeated
calls agree bit for bit. `ScheduleMode::Baseline` is the mode that keeps the
sequential order everywhere.

```cpp
CompileOptions options{Device::cpu()};
options.backend = Backend::LLVM; // Or Backend::ASM with the native x86 ABI.
auto &graph = options.graph.emplace();
graph.kernel_name = "forward_pass";
graph.schedule = ScheduleMode::Default;
options.native.work_root = "build/execution-work";
// options.native.compiler = "/path/to/clang"; // One executable, not a shell command.
auto compiled = Kernel::compile(expression, options);
```

`CompileOptions` has a converting constructor and is not an aggregate. Set its
fields after construction rather than using designated initializers.

### Inputs and advanced CUDA execution

`bind_input(argument_index, values)` replaces one input with a span or a
Tensor; [CPU execution](#cpu-execution) gives the rules. Use an input binding's
`argument_index`; original binding metadata remains unchanged after rebinding.
Span bindings borrow storage, and Tensor bindings retain their owners. Host execution reads the current values
each call, including after borrowed storage changes. On CUDA, Nerve and WebGPU, a
write through a span that an earlier `values()` call returned is not seen; call
`values()` again before writing, as [unchanged inputs](cuda.md#unchanged-inputs)
describes. A span bound with `bind_input` has no `version`, so those devices
upload it on every run.
Shapes are fixed at compile time. `reset_inputs()` restores original inputs. Output spans must have the exact
size and must not overlap active inputs. Do not run or rebind one kernel concurrently.
See [examples/basics/execution.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/basics/execution.cpp) for checked rebinding and
output reuse through the common API.

`kernel.device()`, `backend()`, and `generated()` describe the selected executor.
`kernel.cuda()` returns a checked `const CudaJitKernel &`; it throws
`std::logic_error` for a CPU or moved-from kernel. Use that view for `context()`,
resident `run_device`, timings, scratch inspection, and graph counters. It cannot
replace the owned executor and does not extend the kernel's lifetime.

### Compile generated source

`generate()` is source-only, including CUDA in runtime-disabled builds.
It does not find a compiler, discover devices, allocate runtime buffers, or execute
code. Compile an artifact separately when execution is wanted:

```cpp
GenerateOptions source_options;
source_options.backend = Backend::LLVM;
auto generated = generate(expression, source_options);
auto loaded = Kernel::compile(generated); // Infers CPU/LLVM from the artifact.
```

For generated artifacts, recorded backend metadata is authoritative. CUDA implies
ordinal 0 unless an explicit compatible device selects another ordinal. An explicit
backend must match exactly. Any engaged `options.graph`, even default-valued
`options.graph.emplace()`, is rejected because generation already happened. The
wrapper forwards the supplied source, bindings, ABI, and launch metadata without
regeneration.

`search_schedule(generated, options)` measures other schedules for a generated
kernel's stages on the selected device and returns the fastest plan it found as
another `GeneratedKernel`. It searches
[loop transformations](performance.md#loop-transformations): each move gives
one stage one more, or a whole named recipe, and the search goes on from the
fastest plans it measured while each round gains, within an optional time
budget. A kernel generated under
`Baseline` keeps its results bit for bit; one generated under `Default` may
get its sums and means added in another order, within a rounding bound.
`schedule_moves(plan, stage, backend, sums)` lists the moves of one stage
without compiling anything; see
[schedule search](performance.md#schedule-search).

`set_compile_search(ScheduleSearchOptions)`, or the environment variable
`BEAM=N`, makes every compile search: `Kernel::compile` of an expression,
`jit()` functions on their first call for each input shape, `Optimizer::compile`
and `nn::compile_resident`, on C, LLVM, assembly and CUDA. On assembly, only
scatter stages have moves. A `jit()` function on those backends traces on that
call's input values while it is on, and `compile(shapes)` of a function with
inputs waits for the first call. WebGPU functions are not searched and compile
as before. `compile_search_tally()` reports how many
kernels it searched and how many came from the cache; see
[searching every compile](performance.md#searching-every-compile).

## Function JIT

`jit(fn, options)` wraps a function from input tensors to output tensors, like
`jax.jit` or tinygrad's `TinyJit`. On the first call with a given list of input
shapes, it traces `fn`, compiles the outputs and caches the plan: one program
for all outputs with the C backend on the CPU, the default, with LLVM, or on CUDA or
Nerve, and one `Kernel` per output with assembly or WebGPU. Later calls with the same
shapes bind the new inputs and replay the plan. They do not call `fn`, rebuild
the graph or recompile:

```cpp
auto w = tensor({3}, {0.5f, 1.0f, 2.0f});
auto f = jit([&](const TensorList &in) -> TensorList {
  auto y = in.at(0) * w + in.at(1);
  return {y, sum(y)};
}, Device::cpu());

auto out = f({tensor({3}, {1, 2, 3}), tensor({3}, {1, 1, 1})}); // traces, compiles
out = f({tensor({3}, {4, 5, 6}), tensor({3}, {0, 0, 0})});      // replays
f({tensor({2, 3}, std::vector<float>(6, 1.0f)), tensor({3}, {0, 0, 0})}); // new shapes: traces again
f.traces();          // 2
f.specializations(); // 2
```

The second argument is a `FunctionOptions`, implicitly constructible from a
`Device` or `CompileOptions`. Its `compile` field configures the program or
every output kernel. Options the program cannot honor, such as CUDA options for
a C function, fail at construction. `max_specializations` (default 16, must be
nonzero) bounds the cached plans: a new signature past the limit evicts the
least recently called plan.

A program works like `Optimizer::compile` and a
[resident training step](resident-training.md): a subexpression shared by
several outputs, such as `y` in `{y, sum(y)}`, runs once per call, and each
output keeps the float32 rounding and reduction order it has when compiled
alone. Each specialization keeps storage between calls. On the CPU and CUDA,
a value's storage passes to later values once its last reader has run, so a
specialization holds the values live at once rather than every value.

- On the CPU, a call reads its inputs and captured ARRAY tensors in place and
  writes each output directly, so the program allocates nothing for them. New
  values of `write_back` tensors keep their storage, because the call copies
  them into their tensors after the last stage. An output that is an input, a
  captured tensor or a repeat of an earlier output gets its own copy stage.
- On CUDA, each call uploads its inputs, and each captured ARRAY tensor only
  when its `version` moved since its last upload
  ([unchanged inputs](cuda.md#unchanged-inputs)), so unchanged parameters stay
  on the device without a host copy or a comparison. Small uploads (up to
  16 KiB) and medium downloads (32 KiB to 2 MiB) stage through reusable pinned
  host memory. A `call_into` runs upload, launch,
  and download in one context operation on one stream, caching static binding
  and overlap checks across calls. Multi-launch programs replay as a CUDA graph
  by default when `compile.cuda.graphs` is unset and `stage_timing` is false;
  set `compile.cuda.graphs = false` for direct launches or `true` to force
  graphs. The function's specializations run in one
  context, `compile.cuda.context` or one its first trace creates, and share one
  device copy of each captured ARRAY tensor, so another input shape adds only
  its own values ([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-jit-captured-copies.md)). The program needs persistent device
  buffers, so the constructor rejects
  `compile.cuda.reuse_device_buffers = false`, and explicit `graphs = true`
  combined with `stage_timing`. A CUDA function whose outputs are all its inputs or captured
  tensors compiles no kernels; each call uploads those values that changed and
  downloads them back.

Each call returns new ARRAY tensors. `call_into(inputs, outputs)` writes into
existing ARRAY tensors with the output shapes instead. Outputs must not share
storage with each other or with any tensor the plan reads. Inputs must be
ARRAY tensors with storage, so pass the outputs of an earlier call directly but
compile a lazy expression first. A plan binds the caller's inputs only during the
call and does not keep them alive. If a call fails, its outputs' values are
unspecified.

The function sees placeholder inputs while it is traced:

- Tracing only builds expressions. A branch on input values or host state is
  frozen into the plan, as in JAX.
- The placeholders hold values only while the function is traced. Every call
  binds its own inputs in their place, so the plan keeps no storage for them,
  and a kernel from `kernels()` runs only with its inputs bound.
- ARRAY tensors the function closes over, such as parameters, stay live. Every
  call reads their current values, so updating `w->values()` changes the next
  result without recompiling. On CUDA, Nerve and WebGPU, call `values()` for
  each update: writing through a span that an earlier `values()` call returned
  leaves the tensor's `version`, so the next call does not upload it. A captured tensor
  or a call's input may hold a narrow type on C, CUDA, Nerve and WebGPU: the
  kernels' loads widen it, and an output that is such a tensor gets a copy stage that
  widens it. A function traces a plan per input shapes and storage types, so a bf16
  input and a float32 input of one shape run two plans; `compile()`, `kernels()`,
  `cuda_timings()` and `cuda_graphs()` name the plan for float32 inputs of the shapes
  they take. Outputs and `write_back` tensors hold float32, the values the kernels
  compute, and a narrow one throws `std::invalid_argument` naming its storage.
- Tensors the function creates, and host values such as `tensor(scale)`, become
  constants of the trace.
- With assembly and WebGPU, outputs compile as separate kernels, so a
  subexpression shared by two outputs runs once per output, the same tradeoff
  as `Optimizer::compile` with the assembly or WebGPU backend.
- Gradients built inside the function with `gradients()` compile like any other
  output.

For assembly and WebGPU functions, `f.kernels(input_shapes)` returns the
cached plan's kernels in output order, or null. A program has no per-output
kernels, so `kernels()` throws `std::logic_error` for C, LLVM and CUDA functions;
`intellect inspect` lists a program's stages. For a CUDA function,
`f.cuda_graphs(input_shapes)` and `f.cuda_timings(input_shapes)` return the
program's graph counters and timings, or null when those shapes have no plan;
they throw `std::logic_error` for other functions. `execution_ms` stays `0`
unless `compile.cuda.timing`, `compile.cuda.stage_timing`, viz tracing, or
`intellect profile` is active. For a Nerve function,
`f.nerve_timings(input_shapes)` returns the program's
[stage times](nerve.md#time-each-stage) the same way. Inspection does not count as a
call for eviction. A returned pointer stays valid while its plan is cached:
calls that add plans keep it, and evicting that plan, `clear()` or destroying the
function ends it. Moving a function moves its plans. `clear()` drops every plan.
`f.compile(input_shapes)` traces and compiles the plan for those shapes without
running it. While the [compile search](performance.md#searching-every-compile) is on, it does nothing
for a function that takes inputs on C, LLVM or CUDA: the search needs a call's
values, so the first call traces, searches and compiles. Do not call one
`CompiledFunction` concurrently.
[examples/basics/function_jit.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/basics/function_jit.cpp) runs a jitted layer on
the available device and, with `--cuda`, times graph replay.

### Updating captured tensors

`FunctionOptions::write_back` lists ARRAY tensors that the function updates,
in the spirit of `jax.jit`'s `donate_argnums`. The function returns its outputs
followed by one new value per listed tensor, in order. A call returns only the
outputs, then writes each new value into its tensor. A training step returns
`{loss, new_w, ...}`:

```cpp
auto w = tensor({2, 1}, {0.5f, -1.0f});
auto x = tensor({4, 2}, {1, 2, 3, 4, -1, 0.5f, 2, -3});
auto y = tensor({4, 1}, {1, 0, -2, 0.5f});
FunctionOptions options = Device::cpu();
options.write_back = {w};
auto step = jit([&](const TensorList &) -> TensorList {
  auto error = matmul(x, w) - y;
  auto loss = mean(error * error);
  auto grad = gradients(loss, {w}).at(0);
  return {loss, w - tensor(0.1f) * grad};
}, options);
float loss = step({})[0]->values()[0]; // w now holds the updated weights
```

- Every new value reads the old state. A call computes all of them before it
  writes any, so returning `{w - m, m + w}` for `{w, m}` updates both from
  their old values.
- A call is all or nothing for the listed tensors. It checks every tensor
  before it runs and writes them only after the whole program has succeeded,
  so a failed call changes none of them. CUDA downloads the outputs and the new
  values in one batch, so a failed copy writes neither.
- The listed tensors must be distinct, keep the shapes they had when the
  function was traced, and not be passed as outputs. A new value
  may be the tensor itself, which writes nothing, an output, another tensor's
  new value or another captured tensor.
- With assembly and WebGPU, each new value compiles as one more kernel.
  Every kernel runs before any tensor is written, and `kernels()` lists them
  after the outputs. A resident WebGPU function runs as one program instead.
- On CUDA, a call downloads the new values into the host tensors, and the next
  call uploads them again without checking their `version`, because each call
  rewrites them.

Set `FunctionOptions::resident` to keep the listed tensors in the program
between calls instead. It needs C or LLVM on the CPU, CUDA, Nerve or WebGPU. Calls
neither read nor write the tensors' host storage, so on CUDA, Nerve and WebGPU
the state stays on the device:

| Operation | Behavior |
|---|---|
| First call, or `compile(input_shapes)` | Traces, compiles and uploads the tensors' host values. With the [compile search](performance.md#searching-every-compile) on, `compile(input_shapes)` of a function with inputs leaves this to the first call, except on WebGPU. |
| A call | Runs on the program's copy and keeps every new value only if the whole call succeeds, except a state it [updates in place](#states-updated-in-place). |
| `download_state()` | Copies the program's values into the host tensors, all or nothing. |
| `upload_state()` | Replaces the program's values with the host tensors', discarding updates not yet downloaded. After a failed upload, calls and downloads throw `std::logic_error` until an upload succeeds. |
| `clear()` or destruction | Discards updates not yet downloaded. |

#### States updated in place

When a listed tensor's new value is a `scatter` or `scatter_add` into that
tensor, as a decode step's `scatter(cache, position, row, 1)` is, a resident
function can give the tensor and its new value one buffer. The scatter then
binds no table and copies nothing: it reads and rewrites only the rows its
ids name, in the state's own buffer. A step costs what it writes instead of
a copy of the table, and the program holds the table once instead of twice.
The results keep the copy's bits: the positions apply in order, repeated ids
included, and an id that names no row writes nothing
([in-place scatters](performance.md#in-place-scatters)).

`FunctionOptions::in_place_states` says which programs do this, also for a
tensor [placed](#one-model-on-two-devices) on another device than the
function's:

| `in_place_states` | Programs that update in place |
|---|---|
| unset | C and LLVM on the CPU, and WebGPU |
| `true` | those, CUDA and Nerve |
| `false` | none |

CUDA and Nerve keep the copy unless asked, because there the copy costs a
step almost nothing and its absence costs time. On an RTX 5070 a decode of
SmolLM2-360M's shape at context 512 ran at 347 tokens per second with the
copy and 312 in place: each copy takes about as long as its launch, and it
leaves the cache in the GPU's own cache for the attention that reads it
next, which otherwise fetches it from memory
([measurements](performance.md#in-place-scatters)). Set it to `true` there
when the second buffers' memory matters more, as with caches of a long
context on a GPU that the model nearly fills. The option needs `resident`.

In such a program a state is updated in place when all of these hold:

- Nothing that runs after the scatter reads the old value. An output computed
  from the old tensor and the new value together, an output that is the
  tensor itself, and another listed tensor whose new value is the old one each
  keep the copy. A value computed before the scatter may read the old tensor,
  such as the `gather` in `scatter(cache, ids, gather(cache, other))`.
- The new value is the scatter itself: not also an output, and not computed
  further, as `scatter(cache, ids, rows) * scale` is.
- The scatter's values are not the tensor itself, as in
  `scatter(cache, ids, cache)`.
- The ids name at least one position and at most as many as the table has
  rows along the axis, so the scatter writes no more than the copy would.

Any other step keeps the copy and two buffers for the state, and gives the
same results. Exported programs ([C](c-export.md), [browser](webgpu.md#export-for-the-browser))
always copy.

An in-place state is written when its scatter runs, not when the call
succeeds. A call that fails later, in another stage, in a download or in a
later program of a placed function, has already written those rows, while
every other listed tensor keeps its old value. Repeating a failed call
writes the same rows again for `scatter` and adds twice for `scatter_add`,
so after a failed call of a step that adds in place, restore the state with
`upload_state()`.

The state lives in one plan, so a call with input shapes or storage types other
than the first call's throws; `compile(input_shapes)` traces that plan for
float32 inputs. Before the first call, `download_state()` and `upload_state()`
do nothing; a function without `resident` throws `std::logic_error` from both.
`Optimizer::compile` on C, CUDA and Nerve builds a function whose `write_back` tensors
are the optimizer's targets, and a [resident training step](resident-training.md)
is the resident version of that function plus the optimizer's step count.

On WebGPU a resident function compiles every output and new value into one
program of WGSL stages, so a subexpression they share runs once, and `kernels()`
throws `std::logic_error`. Each value has a device buffer; values other than
inputs, outputs and new state share buffers whose lifetimes do not overlap. A
call uploads its inputs, uploads a captured tensor only when its `version`
changed since its last upload (as a WebGPU `Kernel` does), submits every stage
in one compute pass, reads back the outputs, and then copies each new value
over its state on the device, except a state it
[updates in place](#states-updated-in-place), which has one buffer.
[smollm_chat.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/webgpu/smollm_chat.cpp)
keeps a language model's keys and values this way.

### One model on two devices

`place(tensor, device)` says where a `jit()` function keeps an ARRAY tensor,
as llama.cpp's `--n-gpu-layers` gives each layer's weights a device. A
function whose tensors live on two devices runs on both, so a model whose
weights do not all fit in a GPU's memory can still run some of its layers
there. The model's code does not change:

```cpp
for (const auto &[name, weight] : weights) // layers 6 to 17 on the GPU
  if (in_layers(name, 6, 18))
    place(weight, Device::cuda());
auto step = jit([&](const TensorList &in) -> TensorList { return {model(in[0])}; }, Device::cpu());
```

The function decides where each operation runs from the tensors it reads:

- A tensor the function captures lives on the device it was placed on. An
  unplaced one lives on the function's own device, the one in its options.
- An operation that reads captured tensors runs on their device. A view of
  one captured tensor, which is a value computed from that tensor and
  constants such as `transpose(weight)` or `weight * tensor(2.0f)`, counts as
  the tensor, so `matmul(x, transpose(weight))` runs with the weight and only
  `x` crosses. One operation over tensors or views on two devices throws
  `std::invalid_argument` that names both. A view the function returns is
  computed by the one program that already reads its tensor, or by the one
  that replaces a resident tensor, or else on the tensor's device.
- Any other operation runs where its operands were computed. When they come
  from two devices, it runs on the one that puts the fewest hand-overs behind
  it, so in `h + layer(h)` the sum runs with the layer, and a tie goes to the
  function's own device. A value computed from several captured tensors, such
  as `weight + matmul(a, b)`, is such an operand and may cross.
- The function's inputs, and the tensors it creates while it is traced, live
  on no device. An operation over those alone is computed by every program
  that reads it.

The function compiles each run of operations that share a device into one
program. A call runs the programs in order and hands each value that another
program reads through host memory: one download and one upload. A device
holds only the tensors its own programs read. A GPU that holds an unwritten
tensor `nn::load` [mapped from a file](#checkpoint-files) asks the OS to take
the tensor's whole host pages back. A tensor built in memory keeps its host
values. A program on the function's own device takes the
function's backend and device options; a program on another device takes that device's
defaults and the function's graph options. `intellect profile` prints a
`function` row for each program, while `cuda_graphs()`, `cuda_timings()` and
`nerve_timings()` describe the function's own program alone. The programs on
the CPU are C, or LLVM for an LLVM function, and a function
compiled with assembly refuses tensors placed on another device. With the
[compile search](performance.md#searching-every-compile) on, a program is
searched before the programs ahead of it have run, on zeros for the values
they hand it.

With `resident`, a `write_back` tensor stays on the device that computes its
new value. An operation on another device that reads it would see a stale
value, so the trace throws `std::invalid_argument`. Without `resident`, a
call writes every new value back on the host as before. A tensor the
function returns unchanged stays with the one program that reads it.
`download_state()` stays all or nothing with state on several devices.

Only `jit()` functions read a tensor's device. `Kernel::compile` runs a
graph on its one device wherever its tensors are placed.
[smollm.hpp](https://github.com/KrispWaffle/intellect/blob/main/examples/webgpu/smollm.hpp)
places SmolLM2's layers for `--gpu-layers`. With layers 6 to 17 of
SmolLM2-1.7B's 24 on an RTX 5070 through CUDA, the function is three
programs, on the CPU, the GPU and the CPU, and one that copies the logits out.
Decoding ran at 22.9 tokens/s against 13.3 on the CPU alone, the fastest
calls of the four add up to 42.5 of a token's 43.6 ms, and the fastest GPU
call took 0.08 ms longer than the fastest run of its stages
([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-23-split-layers.md)).

## Source generation

```cpp
#include "intellect.hpp"

auto x = tensor({3}, {1.5f, 2.0f, 3.5f});
auto w = tensor({3}, {0.5f, 0.1f, -0.5f});
auto b = tensor({3}, {0.1f, 0.1f, 0.1f});

GenerateOptions options;            // defaults: C, "kernel", optimize = true
options.backend = Backend::C;
options.kernel_name = "forward_pass";
options.optimize = true;
options.x86_abi = X86ABI::SystemV;  // ASM only; default native_x86_abi

GeneratedKernel k = generate(x * w + b, options);
// k.source        the kernel text, with no debug output mixed in
// k.bindings      one entry per kernel parameter, in call order
```

`kernel_name` starts with an ASCII letter and holds only ASCII letters, digits
and underscores. C reserves names that start with an underscore, and clang on
Windows takes some, such as `_cdecl`, as keywords. C keywords, `main`, C's
float math functions, which LLVM and CUDA kernels and C kernels' `pow` call, and the names
generated C defines, such as `intellect_expf`, are also rejected. Other C library names,
such as `memcpy` or `exit`, are allowed: a JIT module defines the kernel under
an internal symbol, so the library calls its compiler adds, such as `memcpy`
for a copy loop, still reach the library.

For CPU backends, the callable entry has this C signature:

```c
void forward_pass(float *buf0, float *buf1, ..., float *output);
```

An f16 or bf16 input is `const unsigned short *bufN` instead, and a u8, u4,
e2m1, e4m3 or e8m0 input `const unsigned char *bufN`, in this entry and in
every stage function, and takes the input's `bytes()`. The C source then
defines `intellect_f16`, `intellect_bf16`, `intellect_e2m1`, `intellect_e4m3`
or `intellect_e8m0`, the functions that widen its loads, so those names cannot
be kernel names. LLVM parameters are opaque
`ptr` either way. Compile such C without flush-to-zero or
denormals-are-zero modes, which `-ffast-math` can enable: the f16 widening
reads a float32 subnormal for an f16 subnormal.

C source also defines one function per stage, which that entry calls in order
over each stage's full range. A stage function takes only the buffers the stage
reads and writes, so the source grows with the number of stages rather than
with stages times buffers:

```c
void forward_pass_stage_0(float *restrict buf1, float *restrict scratch3, int begin, int end);
```

`k.cpu_stages[k]` describes stage `k`, named `stage_name("forward_pass", k)`.
Its pointer parameter `i` is binding `k.cpu_stages[k].buffers[i]`. The list
ascends and ends with the binding the stage writes: the `k`-th scratch or output
binding that has elements. `cpu_stage_outputs(k.bindings)[k]` is that binding's
`numel`, `n`. The stage's function runs iterations `[begin, end)` of the stage, for
`0 <= begin <= end <= k.cpu_stages[k].iterations`. Each iteration writes
outputs of that binding that no other iteration writes: one, or one per lane
of a stage in [output lanes](performance.md#cpu-output-lanes), whose last
iteration writes the outputs left over when its lanes do not divide `n`. Each output's arithmetic does
not depend on the range, so splitting a stage into disjoint ranges gives the
same results as one call, apart from unspecified NaN payload bits. Ranges of one stage may run
concurrently, but every range of a stage must finish before the next stage
starts, because later stages read earlier stages' scratch. `work` estimates the
stage's scalar instructions. LLVM IR and assembly define only the entry, and
their `cpu_stages` is empty.

CUDA emits `__global__` stage entries with the same pointer argument order,
an f16 or bf16 input as `const unsigned short *__restrict__ bufN`, and a u8,
u4, e2m1, e4m3 or e8m0 input as `const unsigned char *__restrict__ bufN`.
`k.launches` lists their names and launch dimensions.

`k.bindings[i]` describes parameter `i`: `argument_index`, `role`, `dtype`,
`shape`, `numel`, `byte_size` and `storage`. `storage` is the input Tensor's
`storage_type()`, and `F32` for scratch and output; `byte_size` is
`storage_size(storage, numel)`, and `dtype` stays `FLOAT`, the type each load
yields. Inputs used by the generated code come first, then any
`BufferRole::Scratch` buffers, then `BufferRole::Output` last. Input entries
retain a `std::shared_ptr<const Tensor>` in `input`; scratch/output entries
have null `input`. Check for `BufferRole::Input` before dereferencing `input`.
An input used several times appears once.

When calling generated code yourself, allocate each scratch and output buffer
separately using its exact `byte_size`. Pass every pointer in binding order. Scratch contents
need not be initialized. Scratch and output buffers must not overlap each other or any input. Inputs
may overlap each other. Elementwise kernels without scratch take the inputs
followed by the output. C stage functions declare their pointers `restrict`,
which lets the C compiler vectorize their loops without checking for overlap,
so passing an output that overlaps an input there is undefined behavior, not
only a wrong result. A stage that calls `powf` keeps plain pointers: GCC
vectorizes `powf(x, 0.5f)` as a square root, which gives NaN for `-inf`. Inputs may still alias each other, because a stage only
reads them. `Kernel`, `JitKernel`, programs and `jit()` functions keep their
buffers apart. Their `run_into` and `call_into` reject an output that
overlaps an input, each scratch buffer has its own allocation, and a program
writes each new state value to its own buffer, never over the state it reads.
`generate()` allocates no runtime buffers and never invokes a compiler.

## CPU execution

A `Kernel` on the CPU compiles its source with a native compiler and loads the
result. `options.native`, a `JitOptions`, configures that compiler. The rules
below apply to every CPU `Kernel`, and to `JitKernel`, the
[low-level CPU executor](#low-level-executors) that `Kernel` wraps.

```cpp
auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
auto b = tensor({3, 2}, {1, 2, 3, 4, 5, 6});
auto bias = tensor({2}, {10, 20});
CompileOptions options{Device::cpu()};
options.native.work_root = "build/jit-work";
auto kernel = Kernel::compile(sum(matmul(a, b) + bias, std::vector<int>{1}), options);
auto first = kernel.run();  // {80, 143}
auto again = kernel.run();
```

[examples/basics/execution.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/basics/execution.cpp)
replaces inputs with spans or Tensors, runs a kernel again, and uses `run_into`.

`bind_input(argument_index, span<const float>)` borrows without copying. Keep
that storage alive until you reset or replace the input, or finish the last
run. Later writes to the storage are visible to the kernel. The Tensor overload
retains its owner.

Use the input binding's `argument_index`, not its position among inputs.
Scratch and output bindings cannot be rebound. Spans need the exact element
count and a float32 binding: bind a narrow input with a Tensor of the same
storage type. Tensor replacements also need the exact compiled shape and
storage type, and hold their elements.
`reset_inputs()` restores the original owners. At execution, each bound Tensor
must still have the compiled shape and its storage.

`run()` allocates output; `run_into(span<float>)` requires exact-size output
that does not overlap active inputs, including borrowed spans. Both reuse the
scratch that `compile` allocates, which the kernel holds until it is destroyed.
Do not concurrently execute, mutate inputs or rebind the same kernel. Separate
kernels may run concurrently. `JitKernel` can be moved but not copied.
Its destructor unloads the module before removing its work directory.

### CPU threads

A C kernel runs its stages in order. A stage with enough work splits its
iterations into contiguous ranges, and the calling thread and up to
`cpu_threads() - 1` worker threads run them. Every range of a stage
finishes before the next stage starts. Each output's arithmetic is the same on
any number of threads, so results match a single-threaded run bit for bit, NaN
payloads aside. `Kernel`, CPU `CompiledFunction`, training steps and resident
CPU training share this process-wide setting:

```cpp
set_cpu_threads(4); // the caller and at most 3 workers per stage
set_cpu_threads(1); // every kernel runs on its caller's thread
set_cpu_threads(0); // the default: the CPUs this process may run on
unsigned n = cpu_threads();
```

The default counts the CPUs in the process's affinity mask, as `taskset` or a
cpuset sets it; on Linux that is the main thread's mask. On Linux a cgroup v2
CPU quota, such as `docker --cpus 2.5`, caps it at the quota rounded up to
whole CPUs. The default is fixed at its first use. `set_cpu_threads` caps a
larger count at the CPUs the process may run on at the time of the call,
counted the same way, so `set_cpu_threads(-1)` means all of them and
`cpu_threads()` reports the capped count.

The workers start on first use and stay for the life of the process. They run
on the process's CPUs even when the thread that starts them is pinned to fewer.
A child process created by `fork` starts workers of its own.
If the process cannot start another thread, stages split across the workers it
already has, or run on the caller alone. One stage at a time uses the workers.
A kernel that finds them busy, for example one called from another thread,
runs its stage on its own thread. Stages with little work run whole on the
caller; [CPU threads](performance.md#cpu-threads) gives the rule and its
measurements. LLVM and assembly kernels always run on the caller's thread.

A C source you supply must define the `cpu_stages` functions its
`GeneratedKernel` lists, and each must be safe to call concurrently on
disjoint ranges. `cpu_stages` must be empty or list one stage for each
scratch or output binding that has elements, each with finite, nonnegative
`work` and from 1 to the binding's `numel` `iterations`; the JIT rejects
anything else. With stages listed, the JIT calls the stage functions and never
the entry, so it also rejects a source that does not contain the entry exactly
as the C renderer writes it, which runs each stage over its iterations. To run a source whose
entry you changed, clear `cpu_stages`: the JIT then calls the entry once on
the caller's thread, as it does for LLVM and assembly.

The JIT compiles every backend's kernels with clang, even when the library is
built with GCC or MSVC. C is the default, and assembly must use the native ABI.
Foreign assembly ABIs are rejected. Compiler selection uses
`JitOptions::compiler`, then the configured `INTELLECT_JIT_CLANG`, then `clang`
on PATH. A compiler that is not clang, such as GCC, fails the compile with an
error that says to install clang.

Compilation failures throw exceptions with compiler diagnostics.
`compile_timeout` defaults to 60 seconds. The JIT invokes the compiler directly,
without a shell, so on Windows the compiler must be an `.exe`.

`compile_memory_limit` bounds the bytes the compiler and every process it
starts hold together. The JIT runs one compiler per source at once (see
[loading modules](#loading-modules)), and each has the whole limit. It defaults to `default_compile_memory_limit()`: half the
machine's physical memory, at most 16 GiB. The largest kernel measured, a
96-layer transformer's training step, compiles with clang 21 in 16 files of
at most 0.31 GiB each, 4.85 GiB together
([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-clang-defaults.md#compile-memory-limit)).
GCC 13.3, which the JIT ran before, compiled it as one file in 9 GiB, and one
generated kernel once grew past 50 GB, which the limit stops in under half a
minute instead of at the timeout
([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-19-compiler-memory.md)).
Linux counts the resident and swapped memory of the compiler and its
descendants, macOS their physical footprint, and Windows the most the
compiler's job has committed. On Linux and macOS a process whose parent
exits before it is no longer a descendant and no longer counts. The JIT checks every 200 ms, so on
Linux and macOS a compile that ends sooner is never measured. Windows keeps
the job's peak, so it also checks the limit when the compile ends. Other
systems do not enforce the limit.

A compile that times out or exceeds the limit throws an error that says which,
without the compiler's output. On Linux and macOS the JIT first sends SIGABRT
to the compiler process using the most memory among those that catch it, and
gives the compiler up to a second to end. clang then names the function it was
compiling, a stage or the program entry it was inlined into, and the error names
that stage:

```text
jit: compiling stage 6 of the C kernel 'kernel' with '/usr/bin/clang' used more than its 16 GiB memory limit; raise JitOptions::compile_memory_limit
```

On POSIX the compiler runs with `TMPDIR` set to the compile's work directory,
so its temporary files go with that directory.
Generated code runs with the host process's permissions.

An empty `work_root` defaults to `temp_directory_path()`, which honors
`TMPDIR` on POSIX and is the user's `%TEMP%` on Windows. Each compile owns a
fresh child directory that only its user can enter. On POSIX the JIT removes
it as soon as the module is loaded, so a crash or Ctrl+C leaves nothing
behind; Windows keeps a loaded DLL's file, so its directory goes with the
kernel. `keep_artifacts=true` retains it for inspection, including failures.
On POSIX the JIT refuses a `work_root` that another user owns, or that others
may write without the sticky bit, since they could replace the module before
it loads. A cache hit of a shared library copies it into the work directory
first, so these rules hold for cached modules too.

### Loading modules

clang spends a compile in `-O2`'s passes over the whole file, so the JIT
splits a large C kernel and a CPU program into several files and compiles
them at once. A C kernel splits before its stage functions, a program between
its kernels and before each kernel's stage functions. Each file holds about an
equal share of the source and at least about 2 KB, and there are at most as
many files as the process may use CPUs: `kernel-0.c` to `kernel-<n>.c` or
`program-0.c` to `program-<n>.c`, or `kernel.c` or `program.c` when one file
holds it all. Every file starts with the text before the kernel's first stage
function, and the file with the kernel function also declares every stage.
A kernel splits only when its source is what the renderer writes for its
`plan`, checked by rendering the plan again on a cache miss; any other
source, such as one you edited, compiles as one file, so state it keeps at
file scope stays shared. On the Ryzen 7 7800X3D a two-layer transformer's
training step compiles in 683 ms, against 3,532 ms in one file ([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-clang-compile-time.md)).

On Linux x86-64 the JIT compiles each source to an object (`kernel.o` or
`kernel-<i>.o`, `entry.o`, `program.o` or `program-<i>.o`, one compiler per
source, at once) and loads the objects in memory: no linker and no module file. Its loader maps the objects
writable, applies their relocations, then makes code read and execute only and
constants read only, so no page is ever writable and executable. The objects'
own global definitions bind first, as `-Wl,-Bsymbolic` binds a shared
library's, then the process's symbols, then libm, so math functions run the
same code as from a shared library. Destroying the kernel unmaps it. A miss
skips the link, and a JitKernel's entry compiles beside its kernel; a hit is
as fast as before ([JIT loading](performance.md#jit-loading)).

Elsewhere, and with `JitOptions::shared_library = true`, the JIT compiles the
same objects at once, links them into a shared library (`module.so`,
`module.dylib` or `module.dll`) and loads it with `dlopen` or `LoadLibraryExW`. Set `shared_library` to debug or profile
generated code: gdb, perf and other profilers find a shared library's
symbols, but code loaded in memory has no file for them to read.

The in-memory loader refuses objects it does not handle and the JIT then
builds a shared library instead: thread-local storage, a constructor, a
relocation type other than the ones clang writes for `-fPIC` code, a
symbol the process does not define, or a damaged object. Each refusal counts
in `jit_detail::loader_fallbacks()`, and a [trace](viz.md) records the count
and the latest reason in its run's `loaders`, under `fallbacks`, beside the
loader each backend used last.

### Module cache

`compile_cache_directory` keeps every module the JIT builds, objects or a
shared library, for later builds in any process. It defaults to `default_jit_cache_directory()`:
`$XDG_CACHE_HOME/intellect/jit` when that variable is absolute, else
`~/.cache/intellect/jit`; `~/Library/Caches/intellect/jit` on macOS; and
`%LOCALAPPDATA%\intellect\cache\jit` on Windows. When the variable it needs is
unset the default is empty. An empty directory disables the cache, so every
build runs the compiler.

A build's key is the SHA-256 of the intellect version, the process's
architecture, on x86-64 the CPU (below), the compiler's path as
given or found, its file's canonical path, size and modification time, the
compiler arguments, and every source file's name and text, before any split:
a record holds the objects of however many files the miss compiled, and a hit
loads them without splitting the source again.

The CPU part describes what code compiled with `-march=native` may use. It
holds the CPUID and XCR0 bits that can change the code clang generates from
intellect's C, which holds no intrinsics or assembly: the vendor, family and
model that pick the CPU's tuning, the instruction sets clang emits on its own
(SSE to AVX-512, AVX10 and APX, FMA, BMI and the like), and the vector state
the OS saves, as clang 18 to 22 read them. A record compiled for one CPU, in a
cache directory that several machines share, is then never found by a
process on a CPU that lacks its instructions. Every other bit is left out,
because it does not change the code and can differ between the cores of one
CPU: instructions only an intrinsic or assembly emits (WBNOINVD, which an
Intel Core Ultra 9 285H's low-power cores lack, PTWRITE, AES, SHA, AMX,
XSAVE and others), and data that is not a feature, such as the APIC ID, the
stepping, the cache and topology leaves, the hybrid core type (leaf 0x1A) and
Processor Trace's capabilities, which differ between an Intel Core
i7-12700's performance and efficiency cores. So every core of those CPUs
finds the same records.

clang resolves `native` on whichever core runs it, and the compiler, the
calling thread and the thread pool may run on any core the process can be
moved to. So before its first compile the JIT reads the key on every such CPU
(each one a thread can be pinned to, on Linux and Windows), which takes about
0.5 ms on 16 CPUs. If two cores give different keys, or a CPU cannot be
visited, C compiles for the base instruction set, without `-march=native`,
so no thread can meet an instruction its core lacks. The arguments differ between objects (`-c`) and a shared
library (`-shared`), so each has its own records, and records written before
in-memory loading, which hold shared libraries, still serve only
`shared_library` builds. On a hit the JIT loads the stored objects, or copies
the stored shared library into the build's work directory and loads that
copy, instead of starting the compiler. With `keep_artifacts` the work
directory then holds the sources and the objects or the module, and no
compiler log; `work_root`, `keep_artifacts` and cleanup on unload work as on a miss. A
record of objects that the loader cannot take is compiled again and
replaced. Failed builds are not stored. Neither is a source that contains the word
`include`, `include_next`, `import`, `embed` or `incbin`, because the key cannot
see the files that `#include`, `#include_next`, `#import`, `#embed` or an
assembler `.include` or `.incbin` reads. A word inside a longer identifier,
such as a kernel named `embedding_lookup`, does not count.

Each record stores the module's SHA-256, and a record that does not match it,
such as one truncated by a crash, is removed and rebuilt. Stores are published
by rename, so concurrent processes see a whole record or none. Cache errors,
such as a read-only directory, never fail a build. The first store into a
directory in each process removes the least recently used records until the
rest total at most 512 MiB. Delete the directory to clear the cache.

The key stamps only the compiler file itself. After updating a program it
runs, such as `cc1`, the assembler, the linker or the compiler behind a ccache
wrapper, without changing that file, clear the cache. Anyone who can write the
cache directory can run code in the processes that use it.

A `jit()` function traces, plans and renders again for each new set of input
shapes, and the cache serves that source only if a build before produced the
same text. A new batch size or sequence length nearly always changes the
text, so the first call at that size compiles. For the `jit()` functions and
training steps
[measured](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-24-kernel-reuse-across-shapes.md),
building and loading the module was 94 to 98% of that call. Besides its
buffers, a stage takes only `begin` and `end` at run time, a range over its
flattened iterations, and no other shape. The C renderer writes the extents, the strides and values such
as a mean's `1/N` into the stage text as constants. Once their names are set
aside, most stages keep their text at a new size, but the cache keys the
whole module, so one stage that changes makes the call miss. A training
step always has such a stage, because its gradients sum over the batch, and
so does attention at a new sequence length. A forward pass whose batch is
the outermost extent of every stage, such as an MLP, differs only in names:
program stages carry their output shape, and the renderer numbers its
locals by op id. Sharing that module across batch sizes would save one
compile, 59 ms for the measured MLP, per batch size that a machine has not
compiled before, so the JIT does not do it.

## Gradients and training

`gradients(output, parameters)` (`frontend/autograd.hpp`) differentiates an expression
with one element and returns one expression per parameter, each with that
parameter's shape. Nothing runs: compile a gradient like any other expression.
A parameter the output does not depend on gets zeros. `less` and `equal` have
zero gradient, and `stateless_uniform` sends none to its seed. `maximum` and
`minimum` match PyTorch. The operand they selected gets the gradient and the
other gets +0, even for an infinite upstream gradient. Equal operands get half
each, and where either operand is NaN both get all of it. `relu` sends the
gradient where `x > 0` or `x` is NaN and +0 elsewhere, including at 0, as
PyTorch's `relu` does. Max/min reductions split it evenly between tied
elements. `clamp(x, lo, hi)` has gradient 1 strictly inside `(lo, hi)` and 0
at a bound, outside it and for NaN, which matches PyTorch's `clamp` with
scalar bounds from PyTorch 2.14. So `clamp(x, 0, inf)` has `relu(x)`'s values
but not its gradient: at NaN and +inf, `relu` sends the gradient and `clamp`
sends 0.
`abs` has gradient `sign(x)`, which is 0 at both zeros and at NaN, as in
PyTorch, `tanh` has gradient `1 - tanh(x)^2`, and `erf` has gradient
`2/sqrt(pi) exp(-x^2)`, which is 0 at both infinities, as in PyTorch.
`sin` has gradient `cos(x)` and `cos` has gradient `-sin(x)`. `pow(x, y)` has
PyTorch's gradients. The base gets `y x^(y-1)`, which is 0 wherever `y` is 0,
even for an infinite upstream gradient. The exponent gets `x^y log(x)`, which
is 0 where `x` is 0 and `y >= 0`; an infinite upstream gradient times that 0 is
NaN, as in PyTorch. A negative base gives the exponent a NaN gradient, since
`log(x)` is NaN there.
`where` sends the gradient only to the selected value, with zero gradient for
the condition. `gather` sends each position's gradient to the table row its id
selects, summing repeated ids in ascending id order; invalid ids send nothing,
and the ids get zero gradient (see [gather](operations.md#gather)). That
table gradient is a `scatter_add` into a +0 table, which `gradients()`
can differentiate again. `scatter` and `scatter_add` have the gradients of
PyTorch's `index_copy` and `index_add`, which they generalize to ids of any
shape; there is no elementwise `torch.scatter`. The table gets the upstream
gradient, with the rows that `scatter` overwrote set to +0, and each position's
values get the gradient of the row its id names, or +0 for an invalid id (see
[scatter](operations.md#scatter)). `argmax` and `argmin` are detached and have
no gradient. `cumsum` sends position `j` the sum of the upstream gradient from
`j` to the end of the axis, added in the scan's order toward the start (see
[cumsum](operations.md#argmax-argmin-and-cumsum)). `slice` sends the gradient
back to the elements it read and +0 to the rest, as a `pad`, with a reshape
that spaces the gradient out for a step above 1. `pad` sends its operand the
gradient of the copied elements and nothing to `value`. `concat`, `stack` and
`split` differentiate through the pads, reshapes and slices they build.
A [hand-written operation](cuda.md#hand-written-operations) has only the
gradient you pass to `cuda_op()`. Without one, `gradients()` throws
`std::invalid_argument` naming the operation when a parameter lies below it.

`custom_gradient(output, inputs, rule)` sets how `gradients()` differentiates
`output` and returns `output`. Instead of differentiating the operations between
`output` and `inputs`, `gradients()` calls `rule(inputs, output, upstream)` with
the gradient of `output` and adds the tensors it returns to the inputs: one per
input, of that input's shape, or `nullptr` for an input that gets none. For
another count or shape `gradients()` throws `std::invalid_argument` naming the
node, where it would otherwise broadcast or sum the tensor into place.
`custom_gradient` itself throws when an input does not lie below `output`, or
lies below it only through a `detach`, since its gradient would be dropped. The
rule is passed `output`, so it need not capture it; a rule that captures its own
output keeps it alive for good. `relu`, `clamp`, `cumsum`, `nn::conv2d` and
`cuda_op()` set their gradients this way. The rule is stored in
`Tensor::gradient`; set that field only through `custom_gradient`, which checks
what the rule returns.

```cpp
// log(1 + exp(x)), with the gradient sigmoid(x) in place of
// exp(x) / (exp(x) + 1), which is NaN once exp(x) overflows.
auto softplus = [](const TensorPtr &x) {
  return custom_gradient(log(exp(x) + tensor(1.0f)), {x},
                         [](const std::vector<TensorPtr> &in, const TensorPtr &,
                            const TensorPtr &g) {
                           return std::vector<TensorPtr>{g * nn::sigmoid(in[0])};
                         });
};
```

`detach(x)` is a forward identity that stops gradients at
that node (`stop_gradient`). It retains the live expression, so later input
updates are still read; it does not copy or freeze values. No gradient propagates
through this node to its source; other paths still differentiate normally.
The detached result can itself be requested as a gradient parameter, like a
leaf. Lowering removes the detach node, with no extra kernel or arithmetic.

```cpp
auto w = tensor({2}, {0.5f, 0.5f});
auto x = tensor({2}, {1.0f, 2.0f});
auto loss = sum((w * x) * (w * x));
auto dw = gradients(loss, {w})[0];
Kernel::compile(dw, Device::cpu()).run(); // 2 * w * x^2 = {1, 4}
```

`vjp(output, parameters, cotangent)` is the vector-Jacobian product for an
output of any shape: the gradients of `sum(output * cotangent)` with
`cotangent` as the upstream gradient. It has the values of
`gradients(sum(output * detach(cotangent)), parameters)` without that
expression's extra multiply, and it throws `std::invalid_argument` for a
cotangent whose shape is not the output's, where the product would broadcast.
A cotangent built from the parameters is not differentiated, as if detached.
The results are linear in the cotangent and differentiable with respect to it.

`jvp(output, inputs, tangents)` is the Jacobian-vector product, forward-mode
differentiation: how `output` changes, element by element, when each input moves
along its tangent, which must have that input's shape. It differentiates
`vjp(output, inputs, u)` with respect to the cotangent `u`, as
`torch.autograd.functional.jvp` does, so it needs no rule of its own and keeps
the gradients' values at the edges above: `relu` and `clamp` pass no tangent at
their bounds, `maximum` and `minimum` average the tangents of tied operands and
ignore the other operand's, even an infinite one, and the tangent of a `pow` base
is 0 wherever the exponent is 0. A max or min reduction gives NaN when an
element it did not select has an infinite tangent, as PyTorch's `amax` gradient
does for an infinite upstream gradient. That construction is exact only because every
gradient rule is linear in its upstream gradient. `jvp()` checks how the
operations in each gradient use it and throws `std::invalid_argument` naming the
node that is not linear in it or stops it with `detach`, naming the operation
when a hand-written operation in a gradient has no gradient of its own, and when
the result still holds it. What a `custom_gradient` rule or a hand-written
operation's gradient returns is trusted, as `gradients()` trusts it: each tensor
must be linear in the upstream gradient, or `nullptr` for no gradient.
On a one-hidden-layer MLP, the `jvp` graph with respect to the first weight
has the same three matmuls as the forward-mode expression written by hand and
runs as fast (0.35 ms against 0.37 ms on a Ryzen 7 7800X3D), with 33 nodes
against 23 ([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-24-jvp-cost.md)).

Every rule builds its gradient from operations that have gradients, so a
gradient can be differentiated again: `gradients(sum(gradients(loss, {x})[0] *
v), {x})` is the Hessian of `loss` times `v`. A `custom_gradient` rule, such
as a hand-written operation's, can be differentiated only as far as the
expressions it returns can.

A parameter need not be a leaf. Expanding a weight along a new batch axis and
asking for the gradient of the expanded node gives one gradient per example,
where the weight's own gradient is their sum:

```cpp
auto w = nn::randn({4, 2});
auto x = nn::randn({3, 4}); // three examples
auto wb = expand(reshape(w, {1, 4, 2}), {3, 4, 2});
auto y = reshape(matmul(reshape(x, {3, 1, 4}), wb), {3, 2});
auto per_example = gradients(sum(y * y), {wb})[0]; // {3, 4, 2}
```

`frontend/nn.hpp` builds on it, in `namespace nn`:

- `rand(shape)`, `uniform(shape, low, high)`,
  `normal(shape, mean = 0, std = 1)`, `randn(shape)` (the same draws as
  `normal(shape)`), `kaiming_uniform(shape, a = 0.01)`,
  `kaiming_normal(shape, a = 0.01)`, `xavier_uniform(shape, gain = 1)` and
  `xavier_normal(shape, gain = 1)` create ARRAY tensors. Each takes an
  `nn::Generator &` last, by default `default_generator()`, which
  `manual_seed(seed)` reseeds. A `Generator(seed)` is its own mt19937_64
  stream, reseeded by its `manual_seed(seed)`. `generator.state_dict()` holds
  its seed and the number of draws since, `{"seed": [4], "offset": [4]}`, each
  as four 16-bit limbs, least significant first. `load_state_dict(dict)`
  reseeds and skips that many draws, in time linear in the offset, so the
  generator continues as the saved one would (see
  [optimizer state](#optimizer-state)). Other keys or shapes, or a limb that is
  not an integer from 0 to 65535, throw `std::invalid_argument` and leave the
  generator unchanged. Each call holds the
  generator's lock for all its draws, so threads may share one, but give each
  thread its own generator when the order of their draws must repeat. The
  sequence for a seed is the same on every platform, except that `normal`
  applies Box-Muller in double to the same generator's draws, so a math
  library whose double `log` or `cos` rounds differently can change a value's
  last float32 bit. `normal` rejects a negative or NaN `std`.
  The `kaiming_*` and `xavier_*` initializers are `torch.nn.init`'s, with a
  leaky_relu slope `a` and a `gain`. `a` defaults to 0.01, where
  `torch.nn.init` defaults to 0. They read a rank-2 shape as `[out, in]`,
  the layout of `nn::Linear`'s weight, and a higher rank as a convolution
  weight `[out, in / groups, kernel...]`, whose fans are those channels times
  the kernel's element count, as PyTorch computes them. For `x @ W`, create
  `[out, in]` and multiply by `transpose(W)`. A shape of rank 0 or 1
  throws, as does a zero `fan_in` for `kaiming_*` or zero fans for `xavier_*`.
- `parameter_count(parameters)` adds the element counts of the distinct
  tensors in `parameters`, such as `module.parameters()`.
- `Batches(data, batch, shuffle = true, generator = default_generator())`
  copies rows of whole datasets into fixed-shape batch inputs, as a PyTorch
  `DataLoader` with `drop_last`. `data[i]` holds one example per row of its
  first axis, and `batch[i]` is an ARRAY `[B, ...]` with the same trailing
  shape that a compiled kernel or training step reads. Every dataset has the
  same rows and every batch the same `B`. `next()` fills each batch with the
  next `B` rows; an epoch is `size()` calls, `rows / B` rounded down, and the
  following call starts the next epoch. With `shuffle`, each epoch visits the
  rows in a new order drawn from `generator`, which must outlive the
  `Batches`; without it, rows go in order. `batches.state_dict()` holds the
  current epoch's order and how many of its batches `next()` has filled,
  `{"order": [rows], "position": []}`, and `load_state_dict(dict)` restores
  them. Each epoch shuffles the previous epoch's order, so save it with the
  generator's dict. `state_dict()` throws `std::length_error` past 2^24 rows,
  which float32 cannot count. An order that is not a permutation of the rows,
  a position outside `[0, size()]`, or other keys or shapes throw
  `std::invalid_argument` and leave the `Batches` unchanged.
- `gradcheck(loss, inputs, options = {}, step = 0.003, tolerance = 0.002)`
  compares `gradients(loss, inputs)` with central differences
  `(f(x + step) - f(x - step)) / (2 step)` of the one-element `loss`, compiled
  with `options`, one input element at a time. It throws
  `std::runtime_error` naming the first element where the two differ by more
  than `tolerance * max(1, |numeric|)`. `inputs` must be ARRAY tensors, and
  their values are restored afterwards.
- `sigmoid(x)`, `silu(x)`, `gelu(x)` (PyTorch's default `gelu`, built on
  `erf`), `gelu_tanh(x)` (PyTorch's `gelu` with `approximate="tanh"`) and
  `leaky_relu(x, negative_slope = 0.01)`. Their gradients come from the same
  expressions; see [activations](operations.md#activations) for overflow, NaN
  and infinities.
- `layer_norm(x, normalized_shape, weight = nullptr, bias = nullptr, eps = 1e-5)`
  and `rms_norm(x, normalized_shape, weight = nullptr, eps = nullopt)` are
  `torch.nn.functional.layer_norm` and `rms_norm` over the trailing axes that
  `normalized_shape` names; `x` must end in those dimensions, and `weight` and
  `bias`, when given, must have exactly that shape. See
  [normalization](operations.md#normalization) for constant rows, overflow,
  NaN and infinities.
- `dequantize(q, scales, biases, group)` is MLX's affine dequantization:
  element `j` of the last axis of the codes `q [..., n]`, such as a u4 input,
  times `scales[..., j / group]` plus `biases[..., j / group]`, in float32.
  `scales` and `biases` are `[..., n / group]`, and null `biases` add nothing,
  which makes it NVFP4's and MXFP8's block scaling: e2m1 codes with e4m3
  scales in groups of 16, and e4m3 values with e8m0 scales in groups of 32.
  A group that does not divide `n`, or scales or biases of another shape,
  throw `std::invalid_argument`. Gather `q`, `scales` and `biases` before
  dequantizing to keep a table packed; see
  [quantized weights](operations.md#quantized-weights).
- `dropout(x, p = 0.5, training = true)` is `torch.nn.functional.dropout`. In
  training with `0 < p < 1` it returns `x * mask`, where `mask` is 0 where
  [`stateless_uniform(seed, x's shape)`](operations.md#random-numbers)
  is below `p` and `1 / (1 - p)` elsewhere. The kernel computes the mask, so it
  costs no host work or transfer. Each call makes `seed` a new one-element
  ARRAY that takes a draw from `default_generator()`, and the seed's
  `resample` takes another, so every optimizer step call masks anew (see
  below) and a resident session uploads that one value, while a kernel from
  `Kernel::compile` or a `jit` replay never resamples the seed, so its runs
  repeat one mask. The seed's bits are the draw's index, shifted by a hash of
  the generator's seed, as a positive normal float, so no two calls or steps
  share a mask within 2^31 - 2^24 draws, and the generator's `state_dict()`
  holds the masks to come. The scale is PyTorch's float32 `1 / float(1 - p)`,
  but the masks come from intellect's hash, not PyTorch's generator. As in
  PyTorch, `p = 1` gives `x * 0`, so NaN and infinities
  become NaN, and `p = 0` or `training = false` returns `x` itself. `p` outside
  `[0, 1]` throws `std::invalid_argument`.
- `conv2d(x, weight, bias = nullptr, stride = 1, padding = 0, dilation = 1, groups = 1)`,
  `max_pool2d(x, kernel_size, ...)` and `avg_pool2d(x, kernel_size, ...)` are
  `torch.nn.functional`'s, with zero padding, on `x` `[N, C, H, W]`. A spatial
  argument is an `nn::Size2`, which an `int` or a `{height, width}` pair
  converts to. Without a `stride`, the pools step by `kernel_size`; a call that
  passes `stride` may also pass `padding`, then `dilation` and `ceil_mode` for
  `max_pool2d`, or `ceil_mode` and `count_include_pad` for `avg_pool2d`.
  `max_pool2d` sends each window's gradient to the first of tied maxima, or to
  its last NaN, as PyTorch does. See
  [convolution and pooling](operations.md#convolution-and-pooling) for output
  sizes, rejected arguments, summation order and the `-inf` window that
  differs from PyTorch.
- `softmax(x, axis = -1)`, `log_softmax(x, axis = -1)` and
  `logsumexp(x, axis = -1, keepdims = false)` follow PyTorch on rows of
  infinities, NaN and empty axes (see
  [softmax and logsumexp](operations.md#softmax-and-logsumexp)).
  `log_softmax` shifts by `detach(max(x, {axis}, true))`: forward values are
  bit-identical to the undetached expression, while the stabilizing max-path
  gradient is exactly 0, including at ties. Its backward graph omits the
  max tie mask, tie-count sum and division; ordinary max gradients split
  ties evenly. `softmax` and `logsumexp` detach their shift the same way.
- The losses are `torch.nn.functional`'s. Each takes a `reduction` after its
  tensors: `nn::Reduction::Mean` (the default), `Sum`, or `None`, which returns
  the unreduced values.
  `mse_loss(input, target)`, `l1_loss(input, target)`,
  `huber_loss(input, target, reduction, delta = 1)` and
  `binary_cross_entropy_with_logits(logits, target)` take two tensors of the
  same shape; `delta` must be positive. The class losses take scores `[N,C]`
  with N > 0, and `None` gives one value per row. `cross_entropy(logits,
  probabilities, reduction, label_smoothing = 0)` takes target probabilities
  `[N,C]`, mixed with `label_smoothing / C` as PyTorch does; `label_smoothing`
  must be in `[0, 1]`. As in PyTorch, it multiplies, so a `-inf` logit makes
  its row NaN even where its probability is 0. `nll_loss(log_probs, labels, reduction, ignore_index)` and
  `sparse_categorical_crossentropy(logits, labels, reduction, ignore_index)`,
  which is `nll_loss` of `log_softmax(logits, 1)`, take labels `[N]` holding
  class indices as floats (see
  [integer and boolean values](operations.md#integer-and-boolean-values)).
  A label that is not an integer in `[0, C)` makes its row NaN, where PyTorch
  throws. A label equal to `ignore_index` gives its row -0, and `Mean` divides by
  the rows that are not ignored, so it is NaN when all are. `ignore_index`
  defaults to none, not PyTorch's -100, so a -100 label is NaN unless you pass
  `-100`.
- `SGD(params, lr = 0.001, momentum = 0, weight_decay = 0, nesterov = false)` and
  `Adam(params, lr = 0.001, betas = {0.9, 0.999}, eps = 1e-8)`.
  Parameters must be distinct float32 ARRAY tensors; a narrow one
  throws `std::invalid_argument`. SGD follows `torch.optim.SGD` with
  `dampening=0` and has no dampening parameter, so its positional order differs
  from PyTorch's, which puts `dampening` before `weight_decay`. Momentum and
  weight decay must be finite and nonnegative. Weight decay adds
  `weight_decay * p` to the gradient. Momentum keeps one buffer per parameter,
  `b = momentum * b + d`, and steps by `b`, or by `d + momentum * b` with
  `nesterov`, which requires a momentum above 0. `sgd.momentum_buffer()` returns the buffers, empty without
  momentum. Momentum 0 and weight decay 0 keep plain SGD's graph. Adam's
  `betas` is the pair `{b1, b2}`, one argument as in PyTorch, and both must be
  in `[0, 1)`. `eps` must be finite and nonnegative. `adam.exp_avg()` and
  `adam.exp_avg_sq()` return the moment arrays in parameter order.
- `AdamW(params, lr = 0.001, betas = {0.9, 0.999}, eps = 1e-8, weight_decay = 0.01)`
  is Adam with PyTorch's decoupled weight decay. Each step first multiplies the
  parameter by `1 - lr * weight_decay`, using the step's `lr` for the
  parameter's group, then applies Adam's update to the decayed value. As in
  PyTorch, `weight_decay` 0 skips the factor and steps exactly like Adam. It shares Adam's moments, step count,
  `steps()` and accessors. `weight_decay` must be finite and nonnegative.
  Its arguments are in PyTorch's order, so `AdamW(params, 3e-4, 0.01)`, which
  would pass a weight decay where the betas go, does not compile.
- `RMSprop(params, lr = 0.01, alpha = 0.99, eps = 1e-8, weight_decay = 0, momentum = 0, centered = false)`
  follows `torch.optim.RMSprop`, with the same defaults and order. Weight decay
  adds `weight_decay * p` to the gradient, giving `d`. The square average is
  `v = alpha * v + (1 - alpha) * d * d` and the step is `d / s` with
  `s = sqrt(v) + eps`. `centered` also keeps `a = alpha * a + (1 - alpha) * d`
  and uses `s = sqrt(v - a * a) + eps`. Momentum keeps
  `b = momentum * b + d / s` and steps by `b`. `alpha`, `eps`, `weight_decay`
  and `momentum` must be finite and nonnegative. `rmsprop.square_avg()`,
  `rmsprop.momentum_buffer()` (empty without momentum) and `rmsprop.grad_avg()`
  (empty unless `centered`) return the state in parameter order.
- Each built-in optimizer also takes `torch.optim` param groups in place of
  `params` and `lr`, as in `SGD({g0, g1}, {lr0, lr1}, momentum)`: the
  parameters in `groups[g]` train at `lr[g]`, and every later argument keeps
  its position. There must be one rate per group and at least one group. A
  tensor may appear in only one group. A single rate in braces, as in
  `SGD({{w}, {b}}, {0.1f})`, selects the `params` constructor. `w` and `b`
  then train as one group at rate 0.1, where `std::vector<float>{0.1f}` throws
  for the missing rate. `parameters()` and the state accessors
  list the groups joined in order. `optim.lrs()` holds one rate per group, and
  `optim.lr` is group 0's rate, so with several groups assign `optim.lrs()[g]`.
  Clipping and accumulation cover all groups together, as `clip_grad_norm_`
  over every parameter does.
- `linear_lr(base_lr, step, total_steps, start_factor = 1/3, end_factor = 1)`,
  `cosine_annealing_lr(base_lr, step, t_max, eta_min = 0)` and
  `step_lr(base_lr, step, step_size, gamma = 0.1)` return the learning
  rate after `step` completed updates. They are the closed forms of PyTorch's
  `LinearLR`, `CosineAnnealingLR` and `StepLR`, computed in double. `step_lr`
  is `base_lr * gamma^(step / step_size)` with integer division, so the rate
  drops by `gamma` every `step_size` updates. Assign the result to
  `optim.lr` before each step, or to each `optim.lrs()[g]` from that group's
  own `base_lr`, as PyTorch's schedulers step every group from its initial
  rate. A warmup followed by cosine annealing, like
  `SequentialLR(LinearLR, CosineAnnealingLR, milestones=[warmup])`, is
  `step < warmup ? linear_lr(lr, step, warmup, f) : cosine_annealing_lr(lr, step - warmup, t_max)`.
- `optim.max_grad_norm` clips by global norm before every update, as
  `torch.nn.utils.clip_grad_norm_` does. Each gradient is multiplied by
  `min(1, max_grad_norm / (norm + 1e-6))`, where `norm` is the 2-norm over all
  parameters' gradients, computed once on the step's device. The value is read
  when a step is compiled; the default, infinity, compiles no clipping. Negative
  and NaN values are rejected. As with PyTorch's default
  `error_if_nonfinite=False`, nothing checks the norm: a NaN norm makes every
  gradient NaN, and an infinite one scales finite gradients to zero and
  infinite ones to NaN. The squares are summed in float32, so gradients above
  about 1e19 overflow the norm to infinity.
- `optim.accumulation_steps = k` sums gradients over `k` calls and updates on
  every `k`th call, as calling `backward()` `k` times between
  `optimizer.step(); optimizer.zero_grad()`. Clipping applies to the sum. Calls
  that only accumulate leave parameters, moments and Adam's step count
  unchanged and return their own pre-update loss. The value is read when a step
  is compiled, and every step compiled from one optimizer must use the value of
  the first compile that succeeded. It requires a built-in `SGD`, `Adam`, `AdamW`
  or `RMSprop`.
  `optim.accumulated_gradients()` returns the sums and `optim.microsteps()` the
  calls they cover; a schedule should advance once per update, at
  `microsteps() == 0`. The first sum is `0 + g`, so a `-0` gradient element
  is stored as `+0`, where PyTorch keeps `.grad` as `g`.

`optimizer.compile(loss, options)` returns a `TrainStep`. Calling it runs one
step: it computes the loss, every gradient and every update, writes the new
parameters (and Adam's moments) into the parameters' own storage, and returns
the loss from before the update. Each call reads the current input values, so
you feed a batch by writing into its tensor's `values()` between steps:

```cpp
auto l1 = nn::kaiming_uniform({128, 784});
auto l2 = nn::kaiming_uniform({10, 128});
auto x = zeros({128, 1, 28, 28});
auto y = zeros({128});
auto logits = matmul(relu(matmul(flatten(x, 1), transpose(l1))), transpose(l2));

nn::Adam optim({l1, l2}, 0.001f);
auto step = optim.compile(nn::sparse_categorical_crossentropy(logits, y));
for (int i = 0; i < steps; i++) {
    load_batch(i, x->values(), y->values());
    std::printf("%d %f\n", i, step());
}
```

An input can also refill itself. When an ARRAY tensor's `resample` member is
set (`std::function<void(std::span<float>)>`), every step call runs
`resample(values())` once before it computes anything, so the call's loss,
gradients and updates read one draw and the next call draws again. Calls that
only accumulate draw too, as each PyTorch forward does, and so does every call
of a resident session, which uploads the new values. After a call the array
holds the values that call used. Neither a kernel from `Kernel::compile` nor
a `jit` replay calls `resample`.

On the CPU with the C backend, the default, or LLVM, and on CUDA, the step is a
[`jit()` function](#updating-captured-tensors) that returns the loss and every
update, written back to the optimizer's targets. It compiles as one program, so
the loss, the gradients and the updates share one forward pass.
On the CPU, each call runs the program on the host arrays in place, without
copying them. With the assembly backend, the step is a set of
single-output kernels instead: one for the loss, one per gradient, one for the
clipping scale when clipping is on, and one per updated buffer (Adam has three
per parameter, SGD with momentum two, and accumulation adds one gradient sum per
parameter). Each gradient kernel recomputes the forward pass it needs. On every
path, the step copies new values into the parameters only after it has computed
every update, so each update reads the old state. The learning rates and Adam's bias
corrections are scalar inputs.
Set `optim.lr` or `optim.lrs()[g]` between calls to change the next update
without recompiling, including with `compile_resident`.
Steps from exact `SGD`, `Adam`, `AdamW` and `RMSprop` instances retain their optimizer state and may
outlive the optimizer object, keeping its last learning rates. Custom subclasses
retain their virtual hooks and must outlive their steps; an expired owner is
rejected before execution. A subclass's `before_update()` runs before the step
reads any array. The step checks the shape and storage of every array it reads
or writes before the hook and again after it, so a step rejected for an array
changed before the call does not run the hook. Failed built-in Adam updates
leave parameters, moments and step count unchanged.
`CompileOptions` apply to the whole step, so
`optim.compile(loss, Device::cuda(0))` trains on the GPU. Each call uploads the
parameters and optimizer state, which the previous call rewrote, and the other
arrays the step reads [whose `version` moved](cuda.md#unchanged-inputs) since
their last upload, so an unchanged batch stays on the device. It copies back
the loss and the updated values together. A failed copy leaves every
parameter and state array unchanged. The CUDA program needs persistent device
buffers, so `compile` rejects `cuda.reuse_device_buffers = false`.

To keep state on the device, opt into
`nn::compile_resident(optim, loss, options)`. It is the same function with
[`resident`](#updating-captured-tensors) set, so parameters and Adam moments
stay in the program and are not copied on every call.
Call `download_state()` to export a host checkpoint and `upload_state()` to
restart from edited host values. Destruction discards updates since the last
checkpoint without an implicit readback. The session excludes other steps
using the same optimizer until it is destroyed. See
[resident training](resident-training.md) for lifecycle, supported options
and CUDA graph behavior.

### Modules

`frontend/module.hpp` collects a model's parameters the way `torch.nn.Module`
does, so an optimizer takes `model.parameters()` instead of a hand-written list:

```cpp
nn::Sequential model{std::make_shared<nn::Linear>(784, 128), relu,
                     std::make_shared<nn::Linear>(128, 10)};
auto x = zeros({128, 784});
auto y = zeros({128});
nn::Adam optim(model.parameters(), 0.001f);
auto step = optim.compile(nn::sparse_categorical_crossentropy(model.forward(x), y));
```

- `nn::Linear(in, out, bias = true)` is `torch.nn.Linear`: `weight` is
  `[out, in]`, `bias` is `[out]` (null without bias), and `forward(x)` is
  `x @ weight^T + bias` over the last axis of `x`. Both start uniform in
  `+-1/sqrt(in)`, PyTorch's distribution, drawn with `nn::uniform`, so
  `nn::manual_seed` repeats them but the values differ from PyTorch's.
  `in` 0 gives an empty weight and a zero bias.
- `nn::Conv2d(in, out, kernel_size, stride = 1, padding = 0, dilation = 1, groups = 1, bias = true)`
  is `torch.nn.Conv2d` with zero padding, and `forward(x)` is `nn::conv2d` with
  its arguments. `weight` is `[out, in / groups, kH, kW]` and `bias` is `[out]`
  (null without bias), PyTorch's keys and shapes. Both start uniform in
  `+-1/sqrt(in / groups * kH * kW)`, PyTorch's distribution, drawn with
  `nn::uniform`. `groups` must be positive and divide `in` and `out`, or the
  constructor throws `std::invalid_argument`. The pools have no module: a
  `Sequential` layer can be a lambda such as
  `[](const nn::TensorPtr &x) { return nn::max_pool2d(x, 2); }`, which takes its
  index as PyTorch's `MaxPool2d` does.
- `nn::Embedding(num_embeddings, embedding_dim)` is `torch.nn.Embedding`
  without `padding_idx`, `max_norm`, `scale_grad_by_freq` or sparse gradients.
  `weight` is `[num_embeddings, embedding_dim]` and starts N(0, 1), drawn with
  `nn::normal`. `forward(ids)` takes float ids of any shape, a scalar included,
  and returns `ids.shape + [embedding_dim]`; its gradient sums the rows of
  repeated ids. An id outside `[0, num_embeddings)`, which PyTorch rejects,
  gives a row of NaN, because kernels have no error channel (see
  [gather](operations.md#gather)).
- `nn::LayerNorm(normalized_shape, eps = 1e-5, elementwise_affine = true, bias = true)`
  and `nn::RMSNorm(normalized_shape, eps = nullopt, elementwise_affine = true)`
  are `torch.nn.LayerNorm` and `torch.nn.RMSNorm`, applying `nn::layer_norm`
  and `nn::rms_norm`. `normalized_shape` is an `int` or a `std::vector<int>`,
  such as `nn::LayerNorm({4, 5})`. `weight` starts at ones and LayerNorm's
  `bias` at zeros, both shaped `normalized_shape`. As in PyTorch, without
  `elementwise_affine` there are no parameters, and LayerNorm without `bias`
  has `weight` only. `eps` nullopt is float32's epsilon, PyTorch's default for
  float32 input.
- `nn::Sequential{layers...}` applies its layers in order. A layer is a module
  with a unary `forward`, held by `shared_ptr`, or any other callable from
  `nn::TensorPtr` to `nn::TensorPtr`: a function such as `relu`, `tanh`, `nn::silu` or
  `nn::gelu`, or a lambda, which supplies extra arguments, as in
  `[](const nn::TensorPtr &x) { return nn::leaky_relu(x, 0.2f); }`. Every layer
  takes the next index, so the model above has PyTorch's keys `0.weight`,
  `0.bias`, `2.weight` and `2.bias`. Only modules register parameters: tensors
  a callable captures are not in `parameters()` or `state_dict()`.
- `nn::Dropout(p = 0.5)` is `torch.nn.Dropout`: `forward(x)` is
  `nn::dropout(x, p, is_training())`, so each `forward` in training mode makes
  its own mask and one in evaluation mode returns `x`. It has no parameters but
  takes its index, so `Sequential{Linear, relu, Dropout, Linear}` has the keys
  `0.*` and `3.*`, as in PyTorch.
- `nn::MultiheadAttention(embed_dim, num_heads, dropout = 0, bias = true, batch_first = false)`
  is `torch.nn.MultiheadAttention` with `kdim` and `vdim` equal to `embed_dim`
  (E), and without `add_bias_kv`, `add_zero_attn` or `key_padding_mask`. Its
  keys are PyTorch's. `in_proj_weight` `[3E, E]` holds the query, key and
  value projections in that order and starts xavier-uniform. `in_proj_bias`
  `[3E]` starts at zeros, and so does the bias of the child `out_proj`, a
  `Linear(E, E)`. Without `bias` there are neither biases. `embed_dim` must be
  a positive multiple of `num_heads`, and `dropout` must be in `[0, 1]`, or the
  constructor throws `std::invalid_argument`. PyTorch checks `dropout` only
  when a training-mode forward uses it.

  `forward(query, key, value, attn_mask = nullptr, is_causal = false)` returns
  the attention output alone, as PyTorch does with `need_weights=False`.
  `query` is `[L, E]` unbatched, or `[L, N, E]` batched (`[N, L, E]` with
  `batch_first`). `key` and `value` have one shape, with `S` in place of `L`.
  Each head's scores are `q k^T / sqrt(E / num_heads)`. A float `attn_mask`
  `[L, S]` is added to the scores, and `is_causal` adds `-inf` where a key
  comes after its query, so query `i` sees keys `0` to `i`, as in PyTorch.
  The kernel computes that causal mask from index vectors, so no `[L, S]` mask
  is uploaded.
  PyTorch requires the causal `attn_mask` beside `is_causal` and then ignores
  it. intellect needs no mask and adds one if you pass it. A query whose
  scores are all `-inf` attends to nothing, so its row before `out_proj` is
  zero and its gradient stays finite, as in PyTorch with `need_weights=False`.
  PyTorch's default, `need_weights=True`, gives NaN for that row. With no keys,
  every output row is `out_proj`'s bias. In training mode the attention
  weights pass through `nn::dropout`, so an optimizer step draws a new mask on
  each call. A 3-D `attn_mask`, a boolean mask and the attention weights as an
  output are not supported. `MultiheadAttention` takes three inputs, so it
  cannot be a `Sequential` layer, as in PyTorch.
- Your own module derives from `nn::Module` and registers its parameters and
  children, usually as member initializers:

  ```cpp
  struct Mlp : nn::Module {
    std::shared_ptr<nn::Linear> hidden = register_module("hidden", std::make_shared<nn::Linear>(4, 8));
    nn::TensorPtr scale = register_parameter("scale", tensor({8}, std::vector<float>(8, 1.0f)));
    std::shared_ptr<nn::Linear> out = register_module("out", std::make_shared<nn::Linear>(8, 3));
    nn::TensorPtr forward(const nn::TensorPtr &x) const { return out->forward(relu(hidden->forward(x)) * scale); }
  };
  ```

  Parameters must be ARRAY tensors. Names must be nonempty, contain no `.` and
  be unique among a module's parameters and children; anything else throws
  `std::invalid_argument`. Modules are neither copyable nor movable, and
  children are shared.
- `model.train(mode = true)` and `model.eval()` set training mode (the
  default) or evaluation mode on a module and every descendant, and
  `is_training()` reads it, as in PyTorch. A module reads its mode when
  `forward` builds the graph, so a change applies only to graphs built
  afterwards. Build an evaluation graph after `eval()`.

`named_parameters()` lists a module's own parameters in registration order,
then each child's under `<child>.`, recursively, which is PyTorch's order
(`scale`, then `hidden.weight`, `hidden.bias`, `out.weight`, `out.bias` above).
A tensor registered under two names, as in weight tying, appears once, under
its first name, and so does a module used twice. `parameters()` is the same
list without names. `state_dict()` maps every name, tied ones included, to the
live parameter tensor.

`load_state_dict(dict, strict = true)` copies the values into the existing
parameter storage, so steps compiled earlier and the optimizer see them. It
widens a narrow value exactly into its float32 parameter, as PyTorch's
`copy_` does. A
value whose shape differs from its parameter's always throws
`std::invalid_argument`. With `strict`, so do missing and unexpected keys;
without it they are returned as `nn::IncompatibleKeys{missing_keys,
unexpected_keys}` and every other key is loaded. Everything is checked before
anything is copied, so after a throw every parameter is unchanged. PyTorch
checks as it copies and can leave part of a strict load applied. Every value
is read as it was before the load, so a dict that holds the module's own
tensors under other names, such as two layers swapped, swaps them.

Given the masks intellect drew, PyTorch reproduces the training-mode outputs
and gradients of `nn::Dropout` and of `MultiheadAttention`'s dropout;
[`nn.pytorch_dropout`](testing.md#coverage) checks both.

### Checkpoint files

`frontend/state_dict.hpp` defines `nn::StateDict`, a `std::map` from names to
ARRAY tensors, like the dictionary PyTorch's `state_dict()` returns.
`nn::save(dict, path)` writes it as a
[safetensors](https://huggingface.co/docs/safetensors) file and
`nn::load(path)` reads one into new ARRAY tensors, bit for bit, including NaN,
`-0`, infinities, rank-0 and empty tensors. The files open with
`safetensors.torch.load_file` and the files `safetensors.torch.save_file` writes
open with `nn::load`. `save` writes each tensor in its
[storage type](#creating-tensors): F32, F16, BF16 or F8_E4M3, and U8, U4, E2M1
and E8M0 as U8 bytes, so a u4 or e2m1 tensor `[n, k]` is U8 `[n, k / 2]` in the
file and `save` throws `std::invalid_argument` for an odd `k` or a scalar of
either. `load` reads F32 bit for bit and returns each F16, BF16 and F8_E4M3
tensor as an [f16, bf16 or e4m3 tensor](operations.md#narrow-inputs) holding
the file's bits, in a half or a quarter of the memory, which `save` writes
back as F16, BF16 and F8_E4M3. It widens
BOOL and the integers U8, I8, U16, I16, U32, I32, U64 and I64, which float32
holds exactly, so a file with int64 position ids, label tensors or boolean
masks loads as float32 tensors, and saving it again writes F32.
`nn::load(path, halves, floats, integers)` asks `integers`, an
`nn::IntegerStorage` that takes a tensor's name, which storage type to keep
each U8, U16, U32 and U64 tensor's bytes in. `StorageType::F32` widens it as
before, and a type of 8 or 4 bits, `U8`, `U4`, `E2M1`, `E4M3` or `E8M0`, keeps
the file's bytes, unchanged, as codes, which
multiplies the last dimension by the file's bits per element over the codes',
so MLX's 4-bit weights, U32 `[n, k / 8]`, load as u4 `[n, k]`, and NVFP4's
codes, U8 `[n, k / 2]`, as e2m1 `[n, k]` (see
[quantized weights](operations.md#quantized-weights)). A file does not say
which U8 tensors hold e2m1 codes or e8m0 scales, so `integers` must. Any other answer, and
a scalar whose last dimension it would scale, throws `std::invalid_argument`
naming the tensor. With the same `integers`, `load` reads back the u8, u4,
e2m1 and e8m0 tensors `save` wrote.
`nn::load(path, nn::HalfFloats::Widen)` also widens F16, BF16 and F8_E4M3
exactly (subnormals, `-0`, infinities and NaN payloads included), as `widen()`
does.
`nn::load(path, nn::HalfFloats::Keep, nn::Float32s::RoundToBF16)` instead
rounds each F32 element to the nearest bf16, ties to even, into a bf16 tensor
of half the memory; a NaN stays a NaN with its sign and the top of its payload,
and integer and BOOL tensors still widen to float32. It changes a float32
checkpoint's values: GPT-2's logits move by up to 0.72% of the largest one and
2 of 53 positions of a text change their most likely token
([benchmarks/studies/2026-11-19-gpt2-bf16.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-19-gpt2-bf16.md)).
With `HalfFloats::Widen` it also widens the F16, BF16 and F8_E4M3 entries.

On Linux and macOS `load` maps the file instead of reading it, as llama.cpp
and safetensors' own reader do. A tensor it returns as stored (F32, F16,
BF16 and e4m3 it keeps, and the codes `integers` keeps) reads the file's own
bytes: the OS pages them in when
something first reads them, and may take them back while nothing has written
them. Loading therefore copies none of those tensors, though reading the
header can page in the start of the first ones, and a checkpoint larger than
RAM can load. A write to a loaded tensor changes this
process's copy and never the file. A tensor keeps the file it came from
mapped for as long as it lives, and `save` replaces a file instead of writing
into it, so saving over a loaded checkpoint is safe. Another program that
overwrites the file in place changes the tensors loaded from it, and one that
truncates it kills the process with SIGBUS when a tensor is next read. `load`
still reads into memory the tensors it widens or rounds, an F32, F16 or BF16
tensor whose data is not aligned for its elements (in a file of several types,
one that follows an odd number of 16-bit elements; e4m3 and the other codes
of a byte or less map at any offset), every tensor on Windows, and every tensor
of a file the OS refuses to map, as Linux under strict overcommit does for
one larger than the memory it may commit.

A CUDA, Nerve or WebGPU kernel or program that keeps its copy of an input
between runs asks the OS, once it has uploaded a mapped tensor, to take the
tensor's host pages back, unless the tensor's writable `values()` were ever
handed out, since the file does not hold what was written. A narrow tensor
never hands them out, so its pages always go back. The request covers
the whole pages inside the tensor. Linux drops them at once, though reading a
tensor beside it can page a few back in; macOS reclaims them when it needs
memory. The tensor stays readable: `values()`, `bytes()`, `save` and another
upload page it in from the file again. With SmolLM2-1.7B's 3.19 GiB of bf16
weights on an RTX 5070, a process that decodes on CUDA peaked at 0.74 GiB of
host memory instead of 3.79 GiB, and one with 12 of the 24 layers
[placed there](#one-model-on-two-devices) at 2.49 GiB instead of 3.99 GiB,
those layers' 1.50 GiB less, with tokens per second in the same range. The first call
pays the page-ins that `load` used to: its time rose from 0.29 s to 0.48 s on
CUDA
([benchmarks/studies/2026-11-24-mapped-weights.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-24-mapped-weights.md)).
C, LLVM, CUDA, Nerve and WGSL kernels read narrow inputs, but
`generate()` refuses them for assembly, and training needs float32: an
optimizer refuses a narrow parameter, and optimizer and generator state
refuses a narrow entry. `Module::load_state_dict` widens a narrow
entry into its float32 parameter. An integer outside `[-2^24, 2^24]` or a BOOL byte
other than 0 or 1 is rejected with an error naming the tensor, the element and
the value, because float32 would round it (see
[integer and boolean values](operations.md#integer-and-boolean-values)). Any
other dtype, such as F64, is rejected with an error naming the tensor and its
dtype; convert such tensors with `.float()` before saving. Neither function
holds a second copy of the file in memory: `save` writes each tensor from its
own storage, and `load` maps the file or, where it copies a tensor, reads it
straight into the tensor's storage. `save` writes a temporary file beside
`path` and renames it over `path` once it is complete, so a save that fails
leaves the previous file whole. Except on Windows, it flushes the temporary
file to disk (`fsync`) before the rename, so a crash cannot leave `path`
naming a partly written file. `load` also rejects a name repeated in the header or
in any object inside it, such as two `dtype` keys in one tensor's entry, data
offsets that overlap, leave a hole, disagree with the shape or run past the end
of the file, a header length past the end of the file or past 100,000,000
bytes, safetensors' own limit, and a header of more than 2^20 JSON values
(array items, member values and the header itself), so a hostile header cannot
expand to gigabytes in memory. It ignores
`__metadata__`, a name `save` rejects as reserved. Both functions reject a name
that is not valid UTF-8, which the format requires, and name it with its bytes
escaped; for `load` that includes a name whose `\u` escapes decode to a lone
surrogate.
These are `std::invalid_argument`; a file that cannot be opened, read or
written throws `std::runtime_error`.

### Optimizer state

`optim.state_dict()` and `optim.load_state_dict(dict)` save and restore a
built-in `SGD`, `Adam`, `AdamW` or `RMSprop` with one parameter group; one
with several groups throws `std::logic_error`. The keys are `torch.optim`'s
`state_dict()` for one parameter group, flattened with dots, where `i` is a
parameter's position in the optimizer's list:

| optimizer | `state.<i>.*` | `param_groups.0.*` |
|---|---|---|
| `Adam`, `AdamW` | `step` (rank 0), `exp_avg`, `exp_avg_sq` | `params`, `lr`, `betas` (`[2]`), `eps`, `weight_decay` (0 for `Adam`) |
| `SGD` | `momentum_buffer`, when momentum is nonzero | `params`, `lr`, `momentum`, `dampening` (always 0), `weight_decay`, `nesterov` (0 or 1) |
| `RMSprop` | `step` (rank 0), `square_avg`; `momentum_buffer` when momentum is nonzero; `grad_avg` when centered | `params`, `lr`, `alpha`, `eps`, `weight_decay`, `momentum`, `centered` (0 or 1) |

`params` is PyTorch's list of parameter indices, `[0, 1, ..., n - 1]` as floats.
`step` is a float32, as in PyTorch, so it holds update counts exactly up to
2^24 (16,777,216). A larger count saves rounded to the nearest float32, and
an optimizer that loads it continues from the rounded count. RMSprop's updates
do not read the count; Adam's bias corrections do.

A checkpoint is the model's dict and the optimizer's dict, plus the default
generator's, which holds the dropout masks to come, and a `Batches`' dict when
training shuffles:

```cpp
nn::save(model.state_dict(), "model.safetensors");
nn::save(optim.state_dict(), "optim.safetensors");
nn::save(nn::default_generator().state_dict(), "generator.safetensors");
nn::save(batches.state_dict(), "batches.safetensors");
// Later, with the same model and optimizer settings, after building the
// model and its loss, which draw weights and dropout seeds:
model.load_state_dict(nn::load("model.safetensors"));
optim.load_state_dict(nn::load("optim.safetensors"));
nn::default_generator().load_state_dict(nn::load("generator.safetensors"));
batches.load_state_dict(nn::load("batches.safetensors"));
```

Training resumed from it continues bit for bit like a run that never stopped,
with `Optimizer::compile` or `compile_resident`, and steps compiled before the
load train from the loaded values and draw the loaded generator's masks.
Load the generator after everything that draws from it, as PyTorch restores
its RNG state last: constructing a module draws its weights, and each
`nn::dropout` in a graph built after the load would take a draw for its
first seed and shift every later mask and shuffle. Compiling draws nothing.
`nn.module` checks this for every optimizer, and for a model with `Dropout`
trained on shuffled batches and saved mid-epoch. A checkpoint without the
generator's and the batches' dicts, as saved before they had one, still loads,
because the model's and optimizer's dicts are unchanged. Its masks and
shuffles then continue from the generator's state at the load, so a run seeded
and built as the saved one was repeats the masks and shuffle order of its
first steps.
Where intellect differs from PyTorch:

- `state_dict()` always returns the full state: before the first update the
  step count is 0 and the buffers are zero, where PyTorch has no state entries.
  It returns copies, so later steps do not change a saved dict.
- `load_state_dict()` accepts a dict without `state.*` keys, which PyTorch
  saves before the first step, as fresh state. A dict with some but not all
  state keys throws `std::invalid_argument`, as do a `params` list for a
  different number of parameters (which PyTorch also rejects, with or without
  state), a shape mismatch, step counts that differ between parameters or are
  not nonnegative integers, and missing or unexpected keys.
- It restores `lr`, as PyTorch does. The other hyperparameters are compiled
  into the kernels, so a value different from the optimizer's throws
  `std::invalid_argument` naming the key, where PyTorch overwrites it. It
  checks them before the state keys, so a dict saved with a different
  `momentum` or `centered` names that setting rather than a buffer it lacks.
  Build the optimizer with the saved settings.
- It checks the whole dict before it copies anything into the existing state
  arrays, so after a throw the state is unchanged. A dict may hold the
  optimizer's own arrays, such as `exp_avg()[1]` under `state.0.exp_avg`; each
  key loads the value its array held before the call.
- Both throw `std::logic_error` while gradients are accumulating
  (`microsteps() != 0`). The accumulated sums are not part of the state, as
  PyTorch keeps them in `.grad`; save after the update.
- Custom subclasses of `nn::Optimizer` throw `std::logic_error`.

PyTorch's optimizer `state_dict()` nests its state, so convert it to and from
the flat keys. `nn.pytorch_state` runs this code:

```python
import torch

def flatten_optimizer(optimizer):
    """A torch.optim SGD, Adam, AdamW or RMSprop's state_dict() as intellect's flat keys."""
    state_dict = optimizer.state_dict()
    (group,) = state_dict["param_groups"]
    # Only recent torch records decoupled_weight_decay in the group.
    decoupled = isinstance(optimizer, torch.optim.AdamW) or group.get("decoupled_weight_decay")
    if group.get("maximize") or group.get("amsgrad") or (
            "betas" in group and group["weight_decay"] and not decoupled):
        raise ValueError("intellect has no maximize, amsgrad, or Adam L2 weight decay")
    if "betas" in group:
        names = ["lr", "betas", "eps", "weight_decay"]
    elif "alpha" in group:
        names = ["lr", "alpha", "eps", "weight_decay", "momentum", "centered"]
    else:
        names = ["lr", "momentum", "dampening", "weight_decay", "nesterov"]
    flat = {f"param_groups.0.{name}": torch.tensor(group[name], dtype=torch.float32) for name in names + ["params"]}
    for index, state in state_dict["state"].items():
        for name, value in state.items():
            flat[f"state.{index}.{name}"] = torch.as_tensor(value, dtype=torch.float32).detach().clone()
    return flat


def unflatten_optimizer(flat, optimizer):
    """intellect's flat keys as a state_dict for optimizer.load_state_dict()."""
    template = optimizer.state_dict()
    (group,) = template["param_groups"]
    state = {}
    for key, value in flat.items():
        kind, index, name = key.split(".", 2)
        if kind == "state":
            state.setdefault(int(index), {})[name] = value
        elif name == "betas":
            group[name] = tuple(value.tolist())
        elif name in ("nesterov", "centered"):
            group[name] = bool(value)
        elif name == "params":
            group[name] = [int(index) for index in value.tolist()]
        else:
            group[name] = value.item()
    return {"state": state, "param_groups": [group]}
```

```python
from safetensors.torch import load_file, save_file

save_file(model.state_dict(), "model.safetensors")
save_file(flatten_optimizer(optimizer), "optim.safetensors")
# Or, from files intellect saved:
model.load_state_dict(load_file("model.safetensors"))
optimizer.load_state_dict(unflatten_optimizer(load_file("optim.safetensors"), optimizer))
```

PyTorch's `Adam` with nonzero `weight_decay` adds `weight_decay * p` to the
gradient, which intellect does not implement, so the converter rejects it
rather than let it load into an `AdamW`, whose keys are the same. It takes the
optimizer rather than its `state_dict()` because only recent torch records
`decoupled_weight_decay` in the group; older torch is told apart by class.
`nn.pytorch_state` trains `torch.nn.Sequential(Linear(4, 8), ReLU(),
Linear(8, 3))` with SGD (momentum with weight decay, and Nesterov), Adam,
AdamW and RMSprop (plain, and centered with momentum and weight decay) in
float32. intellect loads PyTorch's files after 3 steps and trains 4
more, and PyTorch loads intellect's files and trains 4 more. Every model
tensor, optimizer tensor and loss matches PyTorch within `rtol=1e-5,
atol=5e-7`, and so does training from a PyTorch optimizer saved before its
first step. As in `nn.pytorch_optimizers`, an optimizer tensor's `atol` is
multiplied by its largest magnitude when that exceeds 1, which RMSprop's
momentum buffers do. The test exits 77 when the configured Python
(`INTELLECT_TORCH_PYTHON`) lacks `safetensors` or `torch` 2.3 or later.

During a resident session, call `download_state()` before saving. An optimizer
`state_dict()` after a resident step without it throws `std::logic_error`; the
model's `state_dict()` cannot tell and returns the host parameters from the
last checkpoint. The optimizer's `load_state_dict()` throws `std::logic_error`
while a session owns its state and leaves the state unchanged: destroy the
session, load, then compile a new one.

## Examples

The [examples](https://github.com/KrispWaffle/intellect/tree/main/examples) directory has complete programs that use the
library. Run one with the [CLI](cli.md#run-programs), which compiles it against
your build; arguments after the file go to the program:

```sh
intellect examples/basics/simple.cpp
intellect examples/training/mnist.cpp DIR
```

`examples/basics/` builds, runs and inspects kernels:

- `simple.cpp` and `basic_jit.cpp` compile and run small kernels.
- `basic.cpp` generates a C kernel and prints which tensor goes in each
  argument.
- `execution.cpp`, `function_jit.cpp`, `cuda.cpp`, `viz.cpp`
  and `schedule.cpp` show [execution](#execution), traced functions, CUDA,
  the [viewer](viz.md) and schedules. `schedule.cpp` prints and runs
  Baseline and Default CUDA plans and compares average end-to-end times; see the
  [schedule example](performance.md#run-and-time-both-schedules).
- `schedule_search.cpp` searches a C kernel's schedules on the CPU and checks
  that the selected plan keeps every output; see
  [schedule search](performance.md#schedule-search).
- `user_kernel.cpp` is a small kernel for the CLI's `emit`, `bench`, `inspect`
  and `profile` commands, which also take `simple.cpp`.

`examples/codegen/` prints generated code:

- `backends.cpp` emits one expression as C, LLVM IR, both assembly ABIs, and CUDA,
  each with and without optimization.
- `ir.cpp` prints the internal graph and linearized IR before and after
  optimization for matmul + broadcast bias + row reduction. Its final section
  prints explicit CPU/CUDA schedules and CUDA launch metadata; it requires no GPU.
- `emit_program.cpp` exports a small program as C with
  [`export_c`](c-export.md), and `emit_program_main.c` is a C `main` that
  loads its weights and calls it:

```sh
intellect export examples/codegen/emit_program.cpp -o build/normalize
cc -std=c99 -I build/normalize examples/codegen/emit_program_main.c build/normalize/normalize.c -lm -o build/normalize/program
(cd build/normalize && ./program)    # -2 -2 10 4 10
```

`examples/training/` trains models:

- `linear_regression.cpp` fits a linear model with `nn::SGD`.
- `spiral.cpp` trains softmax regression (SGD) and an MLP with biases (Adam)
  on a synthetic three-armed spiral and prints each model's accuracy and its
  decision regions as text. It needs no data.
- `emeans.cpp` implements e-means ([arXiv:2611.09501](https://arxiv.org/abs/2611.09501)),
  mini-batch k-means whose cluster sums and counts are exponential moving
  averages, and compares it with Lloyd's k-means on a synthetic Gaussian
  mixture. One `jit()` step with `write_back` runs both. Pass `--points`,
  `--dims`, `--clusters` and `--lloyd-epochs` to change the problem. It fails
  unless e-means reaches Lloyd's final mse within 5 epochs.
- `mnist.cpp` trains a two-layer MLP, an `nn::Sequential` of two `nn::Linear`
  layers, with `nn::Adam`. Pass a directory holding the four uncompressed MNIST
  IDX files for one epoch and the test accuracy (about 93%); it fails below
  90%. Without it the
  example trains 10 steps on one random batch, which is what CTest runs.
- `transformer.cpp` trains a small character-level transformer; it needs no
  dataset.

`examples/webgpu/` runs GPT-2, SmolLM2 and Stable Diffusion; see [WebGPU](webgpu.md).

`examples/inkling/` chats with
[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), a
26B-parameter mixture of experts:

```sh
intellect examples/inkling/inkling_chat.cpp MODEL_DIR --cuda --gpu-layers 4:18 --gpu-head
```

`MODEL_DIR` holds the checkpoint's `config.json`, `tokenizer.json` and
`model-00001-of-00001.safetensors`. `inkling.hpp` is the model: the tokenizer,
and one decode step as a resident `jit()` function that keeps each layer's
keys, values and convolution inputs as state. Its experts stay as the file
stores them, [NVFP4 and MXFP8 codes](operations.md#quantized-weights) that
`nn::load` maps, 20 GB where bf16 would be 53 GB, and each token's step reads
the 8 experts of 128 it routes to
[straight from those codes](performance.md#gathered-rows). `--gpu-layers`
[places](#one-model-on-two-devices) a range of layers and their caches on the
GPU, the looped layers 6 to 17 first since they run three times a token, and
the rest run on the CPU from the mapped file. `--gpu-head` places the final
norm and the unembedding there as well, 0.9 GB that the CPU otherwise reads
for every token. `--cpu` runs everything on the CPU.
`--effort` sets the reasoning effort the chat template names (`none` by
default), and `--context` the positions kept, 2048 by default: a layer with a
sliding window keeps 1,024 of them whatever the context.
`examples/inkling/chat/server.py MODEL_DIR` serves a chat page around the same
program.

On a Ryzen 7 7800X3D with an RTX 5070 (12 GB), context 4096, over the 153
positions after the first of a 26-token prompt and 128 generated tokens:

| On CUDA | Positions per second | Peak GPU memory |
|---|---|---|
| Nothing | 4.4 | none |
| Layers 6 to 17 | 10.4 | 8.5 GB |
| Layers 6 to 17 and the head | 12.6 | 9.4 GB |
| Layers 4 to 17 and the head | 14.3 | 10.6 GB |

The first call also uploads the placed weights, which takes 1 to 4 seconds
from the page cache or the disk. On a 25-token prompt its logits match
transformers 5.24's in float32 within 6e-6 of each position's largest logit
([benchmark](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-25-inkling-logits.md)).
`examples/benchmarks/` holds the benchmark workers and their Python drivers;
see [Benchmarks](benchmarks.md). The workers are the only examples CMake
builds, by default when intellect is the top-level project. Turn them off with
`-DINTELLECT_BUILD_EXAMPLES=OFF`, which also skips the example tests. CTest runs
the `basics/`, `codegen/` and `training/` examples through the CLI, apart from
`basics/user_kernel.cpp`, and it also
compiles and runs `emit_program_main.c` with the `emit_program` export. Of `examples/webgpu/`, `smollm.hpp`
runs in `webgpu.smollm_cache` and `cuda.smollm_cache` on a small random model, and `webgpu.pages` opens
the three chat and image pages in headless Chromium with model loads that fail. `examples/inkling/inkling.hpp`
runs in `example.inkling` on a miniature checkpoint, against transformers' logits for it.

## Source printing shortcut

`Tensor::render(type)` prints the source returned by `generate()`. Setting `NOOPT=TRUE` turns optimization off for
`render` only. `generate()` itself never reads the environment.

## Low-level executors

`JitKernel` runs a kernel on the CPU and `CudaJitKernel` on CUDA. `Kernel` wraps
them. `Kernel::compile` takes their settings as `options.native`, a
`JitOptions`, and `options.cuda`, with graph controls in
`options.graph.emplace()`. Select the CUDA ordinal through `options.device`,
not through the CUDA options group. For an existing `GeneratedKernel`, leave `graph` unset.
`kernel.cuda()` gives a CUDA `Kernel`'s `CudaJitKernel` for advanced
operations.

`JitKernel::compile(expression, generate_options, jit_options)` takes the
`JitOptions` that `options.native` holds, and [CPU execution](#cpu-execution)
describes its calls.

`CudaJitKernel` is a move-only counterpart to `JitKernel`, exposed through
`intellect.hpp` without CUDA headers in its public API. Native `JitKernel`
rejects CUDA source. `CudaJitKernel::compile` accepts a tensor with
`GenerateOptions{Backend::CUDA}`, or an existing CUDA `GeneratedKernel`.
`CudaJitKernel::compile_source` takes CUDA source you wrote yourself, with its
entry name, input and output shapes and launch size
([hand-written kernels](cuda.md#hand-written-kernels)), and
`NerveKernel::compile_source` runs it on [Nerve](nerve.md#run-a-hand-written-kernel).
`cuda_op(op, inputs, output_shape)` puts such a function in a graph as an
operation ([hand-written operations](cuda.md#hand-written-operations)).
`CudaJitOptions` selects `device` (default 0), `reuse_device_buffers`
(default true), `graphs` (unset by default, which replays multi-launch kernels
as CUDA graphs when `reuse_device_buffers` is true and `stage_timing` is
false), `timing` (default false, opt-in GPU event timing for `execution_ms`),
and `stage_timing` (default false). The first nonempty run allocates input,
scratch and output device buffers; the instance retains them until destruction.
Small uploads (up to 16 KiB) and medium downloads (32 KiB to 2 MiB) stage through reusable pinned host memory. This saves repeated
allocation and lets a run skip
[tensor inputs whose `version` did not move](cuda.md#unchanged-inputs), but holds
device memory while the kernel is idle. Set the option to false before
compiling for per-call allocation and release instead; every run then uploads
every input. Both modes download the output on every nonempty run. See the [CUDA guide](cuda.md) for input
lifetime, empty programs, timings, launch metadata and deployment requirements.
CUDA compilation needs an enabled runtime; source generation does not.

## Backends and ABIs

| backend | output | how to build it |
|---|---|---|
| `Backend::C` | C11 function | any C11 compiler (`gcc -std=c11 -c k.c`) |
| `Backend::LLVM` | textual LLVM IR with opaque `ptr` parameters and no target triple | clang/LLVM 15 or newer (`clang -c k.ll`), using the compiler's default target |
| `Backend::ASM` | AT&T-syntax GNU assembly for x86-64 | `gcc -c k.s` / `as` on an x86-64 target |
| `Backend::CUDA` | CUDA source with ordered stage entries | NVRTC through `Kernel` or `CudaJitKernel`, or a caller-managed CUDA compilation and launch path |
| `Backend::WGSL` | one WGSL module with an entry point per stage | Dawn through `Kernel` on `Device::webgpu()`, or a browser through `export_webgpu`; see [WebGPU](webgpu.md#generate-wgsl) |

The assembly backend's calling convention comes from `x86_abi`. The default,
`native_x86_abi`, is Windows when built with `_WIN32` and SystemV otherwise.
`x86_abi` controls both the calling convention and assembler directives.

- `X86ABI::Windows` uses the Win64 convention (rcx/rdx/r8/r9, shadow space)
  and emits COFF-only `.def`/`.seh_*` directives. It assembles only for
  COFF targets (MinGW/Windows). A GNU assembler targeting ELF rejects it.
- `X86ABI::SystemV` uses rdi..r9 with stack arguments after the sixth, and
  emits only `.text`/`.globl`/`.p2align`.

An assembly kernel gives each value of its IR its own stack slot, so its frame
grows with the kernel. A kernel whose frame would pass 512 KiB, half of the
default 1 MiB thread stack on Windows, is rejected; generate it for C or LLVM.

The `asm-sysv` tests link and run SystemV assembly natively on ELF targets such
as Linux, and on COFF (MinGW) through a `__attribute__((sysv_abi))`
declaration. The `asm-windows` tests run Windows-ABI assembly on COFF only. The
assembly contains no `.note.GNU-stack` section, so recent GNU ld warns that it
implies an executable stack. The emitted symbol has no
leading underscore, so Mach-O (macOS) is not supported.

[Documentation home](index.md)
