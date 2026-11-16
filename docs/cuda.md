# CUDA execution

CUDA support has two parts. Source generation always works. Execution is optional
and needs a CUDA toolkit, a driver, and a GPU.

```mermaid
flowchart LR
    E[Tensor expression] --> G["generate()<br/>CUDA source + launch plan"]
    G --> N["NVRTC<br/>(in process)"]
    N --> P[PTX]
    P --> D["CUDA driver<br/>loads module"]
    D --> R["run() on the GPU"]
    subgraph always["No CUDA dependency"]
        G
    end
    subgraph optional["INTELLECT_ENABLE_CUDA=ON"]
        N
        P
        D
        R
    end
```

## Build and deployment

`INTELLECT_ENABLE_CUDA` defaults to `AUTO`: CMake enables the runtime when the
CUDA toolkit, required libraries, and NVIDIA driver runtime are installed. It otherwise configures a
CPU-only build. Set `OFF` to explicitly build without the CUDA SDK. In that build
`generate(expression, {genType::CUDA})` still returns CUDA source and launch
metadata; generation never compiles or executes code.

Use `-DINTELLECT_ENABLE_CUDA=ON` to require CUDA support rather than detect it.
To execute on CUDA, you need:

- A CUDA 12.x or 13.x toolkit with NVRTC and development libraries. CMake finds
  `CUDA::nvrtc` and `CUDA::cuda_driver` through FindCUDAToolkit; pass
  `-DCUDAToolkit_ROOT=/path/to/cuda` for a nonstandard location.
- An NVIDIA driver that supports that toolkit's PTX (see below).
- A host C++20 compiler. nvcc is not used: NVRTC compiles in process and the
  driver loads the PTX.

### Driver and PTX version

The driver must accept the PTX version that NVRTC produces. CUDA's
[minor-version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)
does not cover PTX JIT. For example, CUDA 13.4 builds fine with driver 610.88,
but that driver implements CUDA 13.3 and rejects the PTX with
`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`.

Fix it by upgrading the driver or choosing an older toolkit. Do not mix NVRTC
DLLs from different versions.

### Switching toolkits

Use a fresh build directory and an explicit `CUDAToolkit_ROOT` per toolkit. A
cache containing another version's headers or libraries is not safe to reuse:

| Build directory | `CUDAToolkit_ROOT` |
|---|---|
| `build/cuda128` | `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8` |
| `build/cuda134` | `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.4` |

### Runtime libraries

| Platform | The running process needs |
|---|---|
| Windows | The toolkit's NVRTC and NVRTC builtins DLLs next to the executable or on its DLL search path. `nvcuda.dll` comes from the driver; never substitute a toolkit stub. |
| Linux | The toolkit's NVRTC shared libraries and the installed driver library, discoverable by the dynamic loader. |

For the build tree on Windows, CMake does this for you. It takes both DLLs from
the selected toolkit's `bin/x64` (newer CUDA 13) or `bin` directory, requires
them to sit in the same directory, copies them next to built executables, and
records `INTELLECT_CUDA_RUNTIME_DIR` for test and benchmark processes. No PATH
change is needed. `CUDAToolkit_BIN_DIR` still names the original tools and header
layout. This does not replace packaging your own application.

### Validated configurations

| Check | Toolkits |
|---|---|
| Windows build, MSVC 2022 | CUDA 12.8, 13.3, 13.4 |
| GPU smoke, RTX 5070, driver 610.88 | CUDA 12.8, 13.3 |

To check a toolkit, run `cuda.smoke`, `execution.cuda`, `cuda.residency`,
`cuda.tuning` and `example.cuda_bench` with `INTELLECT_REQUIRE_CUDA_TESTS=ON`.
These cover runtime loading, context behavior and capture inputs; the CUDA
hardware suites cover numerics. A toolkit without a GPU can still run the
NVRTC-only compilation test. CI workflows are manually dispatched.

> **Local research SDK.** The development machine uses an ignored, project-local
> SDK built from pinned NVIDIA runtime 12.8.90 and NVRTC 12.8.93 wheels, with
> generated import libraries and a version sentinel. Provenance and hashes are in
> `.enma/cuda-prereqs/README.md`. It is not a full toolkit install: do not put its
> path in shared CMake configuration.

## Compile once, run repeatedly

```cpp
#include "intellect.hpp"

auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
auto b = tensor({3, 2}, {1, 2, 3, 4, 5, 6});
auto bias = tensor({2}, {10, 20});
auto rows = sum(matmul(a, b) + bias, std::vector<int>{-1});
CudaJitOptions options;
options.device = 0;
// options.reuse_device_buffers defaults to true.
auto kernel = CudaJitKernel::compile(rows, {genType::CUDA}, options);
auto result = kernel.run(); // 80, 143
```

[examples/basics/cuda.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/basics/cuda.cpp)
chains two kernels through device buffers. Run it with
`intellect examples/basics/cuda.cpp`.
[examples/basics/execution.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/basics/execution.cpp)
`--cuda` shows repeated runs, input rebinding and `run_into` on CUDA.

**Availability.** `availability(device)` returns a reason when prerequisites are
missing. A bad device index or program is an error, not a skip. The CLI exits
with 1 on execution errors; the example and benchmark return 77 only for missing
prerequisites.

**Inputs and outputs.** Every run reads the current host inputs but uploads only
those whose bytes changed since their last upload (see
[unchanged inputs](#unchanged-inputs)). Shapes are fixed; a new shape needs a
new compile.

| Call | Behavior |
|---|---|
| `bind_input(argument_index, span)` | Borrows host memory. Keep it alive until reset, rebind or the last run. |
| `bind_input(argument_index, tensor)` | Retains the Tensor's owner. |
| `reset_inputs()` | Restores the original bindings. |
| `run()` | Returns a new output vector. |
| `run_into(span)` | Writes an exactly sized span that must not overlap an input. |

**Ownership.** Kernels are move-only and own their stream, compiled module and
private allocations. Do not run or rebind one kernel concurrently. A context can
be shared explicitly with other kernels and device buffers.

### Device buffer reuse

Set `reuse_device_buffers` before compiling:

| | `true` (default) | `false` |
|---|---|---|
| Allocation | First nonempty run allocates input, scratch and output storage | Allocates and frees on every run |
| Held between runs | Until destruction, even while idle or after `reset_inputs()` | Nothing |
| Inputs uploaded | Those whose bytes changed since their last upload | All of them, every run |
| Memory per kernel | Sum of `bindings[i].byte_size` (with `reuse_scratch=false`), plus context and module overhead; on the host, a copy of every input | Context and module overhead |

Each live kernel keeps its own storage. In both modes, every nonempty run
downloads the output, and scratch stays on the device between stages.

### Unchanged inputs

With `reuse_device_buffers`, a kernel keeps a host copy of the bytes each input
last uploaded. Each run compares every input with its copy and uploads only the
ones that differ. Bytes decide, not tensor identity or `values()` calls, so a run
sees every change: through `values()`, a span kept from an earlier call, a
borrowed span, or `bind_input`. Rebinding to other storage with the same bytes
uploads nothing.

Comparing reads the input and its copy, so an unchanged input costs a pass over
host memory instead of a transfer, and a changed one costs its transfer plus a
copy. For GPT-2 on an RTX 5070, comparing its 498 MB of weights took 19 ms per
call where uploading them took 28 ms, so a call went from about 35 ms to 25 ms;
the first call took about 50 ms longer to make the copies. CUDA `jit()` functions
follow the same rule. A function with
[`write_back`](api.md#updating-captured-tensors) downloads each new value into
its host tensor, and the next call uploads it again without comparing, because
every call rewrites it. `Optimizer::compile` steps work this way. A `resident` function, like a
[resident training step](resident-training.md), keeps those tensors on the
device and never compares or uploads them during calls.

## Device-resident execution

Host runs check every input and download the output on every call.
Device-resident runs let you upload once, chain kernels on device buffers, and
download once:

```mermaid
flowchart LR
    subgraph host["Each run() / run_into()"]
        direction LR
        h1[Upload changed inputs] --> h2[Launch stages] --> h3[Download output]
    end
    subgraph resident["run_device()"]
        direction LR
        r0["input.upload()"] --> r1["first.run_device()"]
        r1 --> r2["second.run_device()"]
        r2 -. repeat .-> r1
        r2 --> r3["output.download()"]
    end
```

Kernels that exchange buffers must share a context:

- `CudaContext::create(device)` returns a copyable ownership handle. Pass it as
  `CudaJitOptions::context`; it overrides `options.device`.
- Without one, each compile creates its own owner. Two contexts created on the
  same device are not interchangeable.
- `kernel.context()` returns the kernel's owner.

This complete example uploads once, chains two kernels twice, then downloads:

```cpp
#include "intellect.hpp"
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    auto context = CudaContext::create();
    CudaJitOptions options;
    options.context = context;
    options.reuse_scratch = true;
    auto x = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    auto shape_input = tensor({2, 3}, {0, 0, 0, 0, 0, 0});
    auto first = CudaJitKernel::compile(x * tensor(2.0f), {genType::CUDA}, options);
    auto second = CudaJitKernel::compile(sum(shape_input, {1}), {genType::CUDA}, options);
    const auto argument = [](const CudaJitKernel &kernel, const auto &input) {
        for (const auto &b : kernel.generated().bindings)
            if (b.role == BufferRole::Input && b.input == input) return b.argument_index;
        throw std::runtime_error("missing input");
    };
    auto input = context.allocate({2, 3});
    auto middle = context.allocate({2, 3});
    auto output = context.allocate({2});
    input.upload(std::vector<float>{1, 2, 3, 4, 5, 6});
    CudaDeviceInput first_inputs[] = {{argument(first, x), &input}};
    CudaDeviceInput second_inputs[] = {{argument(second, shape_input), &middle}};
    for (int i = 0; i < 2; ++i) {
        first.run_device(first_inputs, middle);
        second.run_device(second_inputs, output);
    }
    std::vector<float> values(2);
    output.download(values);
    if (values != std::vector<float>{12, 30}) throw std::runtime_error("incorrect result");
    std::cout << values[0] << ' ' << values[1] << '\n';
}
```

### Device buffers

`CudaDeviceBuffer` is a move-only, contiguous, shape-specialized float32
allocation, described by `shape()`, `dtype()`, `numel()` and `byte_size()`.

- **Readiness.** A nonempty buffer starts uninitialized. A successful `upload` or
  completed `run_device` initializes it; check with `initialized()`. Zero-element
  buffers are initialized with no allocation or transfer. Rank zero means one
  element.
- **Moves.** Moves transfer ownership and readiness. Using a moved-from buffer or
  context throws `std::logic_error`; self-move is a no-op.
- **Lifetime.** Buffers and kernels retain the context state, so a buffer can
  outlive its producing kernel and the original context handle.

### Binding device inputs

- Pass exactly one `CudaDeviceInput` per Input binding, including unread ones.
  Identify each by `BufferBinding::argument_index`, not by graph input order.
  List order does not matter.
- Each buffer must match the binding's shape, dtype, element count, capacity and
  context owner. Nonempty inputs must be initialized.
- Inputs may alias each other. The output cannot alias an input or private
  scratch.

Aliasing follows the generated signatures: inputs are `const float *__restrict__`
and never written during a launch; scratch and output are plain `float *`, so
scratch slot reuse stays unrestricted. Callers launching source directly must also
keep inputs disjoint from writable storage.

There are no views, imported pointers, external streams or device-backed Tensors.
Shape specialization still uses a host tensor, like `shape_input` above.

### Synchronization

- `upload` and `download` take exactly sized host spans and complete before
  returning. `run_device` synchronizes all its launches before returning.
- Operations on one context serialize. Do not race operations, moves or
  destruction on the same object. Moving an object to another thread between
  operations is fine, and every operation preserves the caller's CUDA context stack.
- `run_device` never reads host Tensor storage or changes `bind_input`
  replacements. Host changes reach resident inputs only through the next
  `upload`. A later `run` or `run_into` still sees the current host values.

### Errors

| Failure | Effect |
|---|---|
| Validation, before submission | Output contents and readiness are unchanged. |
| After submission | The nonempty output is uninitialized; upload to it or overwrite it successfully before reading it. |
| Fatal execution or context error | Poisons the shared context and propagates. Never retried silently. |
| Recoverable argument, compile or allocation error | Unrelated owners stay valid. |

## Scratch sharing versus allocation retention

Two independent options. Neither changes schedules or arithmetic.

| Option | Default | Effect |
|---|---|---|
| `reuse_device_buffers` | `true` | Keeps private allocations across calls: inputs, scratch and output for host calls; only private scratch for resident calls. Host calls also keep a host copy of each input and [skip unchanged ones](#unchanged-inputs). Caller-owned buffers are unaffected. |
| `reuse_scratch` | `false` | Lets scratch bindings within one kernel share physical slots when their lifetimes don't overlap. Inputs and the output never share; kernels never share pools. |

Sharing is only applied after verification:

- The runtime regenerates the submitted CUDA source and every launch field from a
  validated deep plan snapshot and requires an exact match. It keeps private,
  immutable access facts rather than mutable graph nodes.
- Two scratch bindings share a slot only if the earlier one's last read comes
  strictly before the later one's producer. A launch that reads one scratch while
  producing another never aliases them.
- Empty scratch bindings keep their argument positions but are not allocated.

If verification is not possible, for example a valid plan with modified source,
or metadata-only source without a plan, slots stay distinct, `verified_access`
is false, and the source still compiles unchanged. This is an optimization
fallback, not a sandbox; invalid metadata is still an error. Planless `Scalar`
programs without transformations that set their blocks keep their
compatibility path. A stage with `Local` axes or a padded axis, a matmul or
reduction tile among them, takes its blocks and threads from its plan, which
it therefore requires.

`kernel.scratch_info()` reports:

| Field | Meaning |
|---|---|
| `logical_bytes` | Bytes across all scratch bindings. |
| `physical_bytes` | Bytes across planned physical scratch slots. |
| `allocations` | Planned physical slot count, not an allocation-call counter or what is currently retained. |
| `verified_access` | Whether the access check passed. |

All fields exclude inputs, output and dynamic shared memory. Without sharing or
tuning, nothing is verified and slots stay distinct. Tuning can verify access
without enabling sharing. A verified empty program may report true with zero
bytes and slots.

## CUDA graph replay

Off by default. Set `CudaJitOptions::graphs = true`, or `options.cuda.graphs =
true` for `Kernel::compile`, to replay a kernel's launches as one CUDA graph
instead of one `cuLaunchKernel` per stage:

```cpp
CompileOptions options{Device::cuda(0)};
options.cuda.graphs = true;
auto kernel = Kernel::compile(nn::log_softmax(x), options);
kernel.run();                   // captures the stage launches, then replays them
kernel.run();                   // replays without capturing
kernel.cuda().graphs().replays; // 2
```

A graph is only valid for the device pointers it captured, so each run checks them:

```mermaid
flowchart TD
    A["run()"] --> B{Graph exists?}
    B -- no --> C[Capture launches<br/>and instantiate]
    B -- yes --> D{Same device pointers<br/>as last capture?}
    D -- yes --> R["Replay with cuGraphLaunch"]
    D -- no --> E[Capture again]
    E --> F{cuGraphExecUpdate<br/>succeeds?}
    F -- yes --> R
    F -- no --> G[Reinstantiate]
    G --> R
    C --> R
```

- **Results are bit-identical.** The graph holds the same kernels, order, grids and
  arguments as direct launches. Uploads, downloads and synchronization stay
  outside it.
- **Pointers stay stable** for host runs with `reuse_device_buffers=true` and for
  `run_device` with the same buffers. Per-call allocation or alternating resident
  outputs recapture on most runs: still correct, but little benefit.
- **Counters.** `kernel.graphs()` reports `captures` (including the first),
  `updates` (captures applied in place) and `replays`. All stay zero with graphs off.
- **Interactions.** Tuning trials always launch directly; the tuned or cached
  selection is what gets captured. A failed capture leaves no graph, so the next
  run tries again. `timings().execution_ms` measures only the replay.

Graphs remove per-launch CPU overhead, not the stages themselves or the host
transfers of `run`/`run_into`. They help most for small multi-stage programs on
resident buffers.
[examples/basics/function_jit.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/basics/function_jit.cpp)
compares both on a 10-stage layer norm and log-softmax.

## Per-stage timing

`timings().execution_ms` covers a run's whole launch sequence. Set
`CudaJitOptions::stage_timing = true`, or `options.cuda.stage_timing = true` for
`Kernel::compile`, to also record an event after each launch:

```cpp
CompileOptions options{Device::cuda(0)};
options.cuda.stage_timing = true;
auto kernel = Kernel::compile(nn::log_softmax(x), options);
kernel.run();
kernel.cuda().timings().stage_ms; // one GPU time per launch, in launch order
```

- `stage_ms[i]` is plan stage `i`, and the entries sum to `execution_ms`.
- Each entry runs from the previous event to the end of its launch. If the host
  issues launches more slowly than the GPU runs them, the idle wait is charged to
  the next stage.
- The events add a little per-launch overhead, so measure whole-call time with
  stage timing off, as
  [examples/benchmarks/kernel_analysis.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/benchmarks/kernel_analysis.cpp)
  does.
- Stage timing needs direct launches: `Kernel::compile` rejects it together with
  `graphs`. Tuning trials record no stage times, and runs without launches leave
  `stage_ms` empty.

## Optional autotuning

Off by default. Set `CudaJitOptions::tune.enabled = true` to compare the strict
scalar and tiled schedules for eligible matmul stages on the first run (tile16,
or the [blocks](performance.md#blocks-and-shared-tiles) the requested plan
gives a stage). The
requested plan is the fallback. Tuning is not a `GenerateOptions` setting and does
not change fusion, stage partitioning, fixed reduction schedules, shape
specialization, numerical policy, or `Baseline` and `Default` behavior.
[Schedule search](performance.md#schedule-search) is the general tool: it runs
before compilation, searches the loop transformations of matmuls and
reductions a move at a time, tiles of 1 to 8 lanes among them, as well as
scatters and row groups, and keeps its selections on disk.

`kernel.tuning()` returns `CudaTuneInfo`. Its state is decided at compile time
and, while `Pending`, by the first admitted run:

```mermaid
stateDiagram-v2
    direction LR
    [*] --> Disabled: tuning off
    [*] --> Skipped: ineligible or over an admission bound
    [*] --> CacheHit: compatible cached decision
    [*] --> Pending: cache miss
    [*] --> Fallback: cached selection failed
    Pending --> Measured: both candidates validated and timed
    Pending --> Fallback: could not finish safely
```

| State | Meaning |
|---|---|
| `Disabled` | Tuning was not enabled. No cache lookup or trials. |
| `Pending` | Cache miss; the requested fallback is compiled. The first admitted run may compare candidates. Rejected arguments leave it pending. |
| `Skipped` | Not eligible, or over an optional admission bound. Ordinary execution works. |
| `Measured` | Both candidates passed validation and were measured within budget. Either may win. |
| `CacheHit` | A compatible cached decision selected the module, with no new trials. |
| `Fallback` | The attempt could not finish safely, for example budget exhaustion, a busy device, a recoverable candidate failure or a validation mismatch. The requested schedule stays. |

A finished attempt is final for that kernel; later calls do not retry.

### Budget and commit

`CudaTuneOptions::budget` defaults to 250 ms and accepts 0 to 5000.

- It covers optional first-run work only: not idle time after compile, mandatory
  input admission and upload, or the final requested execution.
- It is cooperative, not a hard timeout. A synchronous compile, allocation or GPU
  operation can finish late; the runtime then stops optional work, cleans up and
  uses the fallback.
- A zero budget allows a valid cache hit but no new comparison.

The commit point is a no-throw swap to the selected executable. Before it, trial
buffers and the losing module are released and the budget and context health are
checked; expiring before the swap keeps the fallback. After it, retiring the old
module is mandatory cleanup outside the budget. `elapsed_ms` stops at the commit
point. A decision is cached only after retirement and health checks succeed.

### Example

This standalone program tunes one irregular matmul plus bias and checks it against
a strict host reference. Compile it with `/fp:strict` on MSVC or
`-fno-fast-math -ffp-contract=off` on GCC/Clang:

```cpp
#include "intellect.hpp"
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

int main() {
    auto available = CudaJitKernel::availability();
    if (!available.available) {
        std::cout << available.reason << '\n';
        return 77;
    }
    constexpr int m = 33, k = 65, n = 49;
    std::vector<float> av(m * k), bv(k * n), bias(n);
    for (size_t i = 0; i < av.size(); ++i) av[i] = (int(i % 17) - 8) / 16.0f;
    for (size_t i = 0; i < bv.size(); ++i) bv[i] = (int(i % 13) - 6) / 8.0f;
    for (int i = 0; i < n; ++i) bias[i] = (i % 7 - 3) / 4.0f;
    auto a = std::make_shared<Tensor>(std::vector<int>{m, k}, av);
    auto b = std::make_shared<Tensor>(std::vector<int>{k, n}, bv);
    auto offset = std::make_shared<Tensor>(std::vector<int>{n}, bias);
    GenerateOptions generation{genType::CUDA};
    generation.schedule = ScheduleMode::Default;
    CudaJitOptions options;
    options.tune.enabled = true;
    options.tune.budget = std::chrono::milliseconds{5000};
    auto kernel = CudaJitKernel::compile(matmul(a, b) + offset, generation, options);
    auto result = kernel.run();
    for (int row = 0; row < m; ++row)
        for (int col = 0; col < n; ++col) {
            float acc = 0.0f;
            for (int inner = 0; inner < k; ++inner) {
                float product = av[row * k + inner] * bv[inner * n + col];
                acc = acc + product;
            }
            float expected = acc + bias[col];
            float actual = result.at(row * n + col);
            if (!(std::isnan(actual) && std::isnan(expected)) &&
                std::bit_cast<uint32_t>(actual) != std::bit_cast<uint32_t>(expected))
                throw std::runtime_error("strict reference mismatch");
        }
    const auto &selected = kernel.generated(); // Fetch after the first run.
    const auto &scratch = kernel.scratch_info();
    const auto &info = kernel.tuning();
    std::cout << pretty_print_plan(selected.plan)
              << "scratch bytes=" << scratch.physical_bytes
              << " extra compiles=" << info.extra_compiles
              << " validation runs=" << info.validation_runs
              << " optional ms to commit=" << info.elapsed_ms << '\n';
}
```

The budget of 5000 ms gives a first comparison time to finish; it does not change
the API default.

The fuller
[cuda_tuning example](https://github.com/KrispWaffle/intellect/blob/main/examples/basics/cuda_tuning.cpp)
prints the state and reason before and after execution, the selected plan,
compile and validation counts, sample medians, time to commit and whether the
budget overran, plus ordinary compile and whole-call timings. It checks a 65x129
by 129x81 matmul plus bias (including NaNs) against an ascending-K float32
reference, changes borrowed inputs between calls, then compiles an equivalent
graph to show `CacheHit` when the first decision was kept. It reports fallback
honestly and requires neither a winner nor a cache hit.

```sh
intellect examples/basics/cuda_tuning.cpp --require
```

The only option is `--require`. It exits after four checked calls and returns 77 when
CUDA is unavailable (1 with `--require`) and 2 for invalid arguments. CTest runs it
with the same required-or-skip policy as the other CUDA examples, and with the
GPU to itself because tuning measures kernel time. It is a diagnostic, not a
benchmark or latency guarantee.

### Tuning guarantees

- **Fetch metadata after the first run.** It can replace the executable,
  invalidating references from `generated()` and `scratch_info()`, including
  strings, plans and launches. Later graph mutation cannot change the selection.
  Without tuning, metadata behaves as before.
- **Trials are isolated.** They use private guarded input copies and separate
  reference and candidate outputs and scratch, never the caller's output. Sharing,
  when requested, is validated separately if it changes the allocation mapping.
- **Validation is bitwise.** Outputs must have identical non-NaN bits; any NaN
  matches any NaN. Inputs must be preserved down to NaN payload bits. Only
  validated configurations are timed.
- **The final call is ordinary.** It uploads current host inputs, or uses the
  resident buffers supplied. Tuning caches no input values and does not reset
  host replacements.
- **Failures.** Recoverable failures fall back only after cleanup and a healthy
  context check. If cleanup fails, the call reports the error and later tuning on
  that context falls back until the resources are released. Fatal errors
  propagate and poison every owner of the context. Trials do not invalidate a
  ready resident output.

See the [performance guide](performance.md#bounded-opt-in-tuning) for cache
identity, measurement order and resource bounds.

## Stages and numerical behavior

### Launches and bindings

A kernel named `stem` has entries `stem_stage_0`, `stem_stage_1`, and so on.

- `launches` lists them in order with grid, block, output count, destination and
  read buffers, stage schedule and dynamic shared bytes.
- `plan` is the `KernelPlan` they came from.
- Every entry takes every binding in the original order: inputs, scratch, then
  output. Source-only callers must allocate those buffers and follow the launch
  order. Empty stages do not launch.

Generation validates stage dependencies against the IR. The runtime checks
declared launch bounds, roles, producer order and device limits, but does not
parse CUDA source to prove that the declarations match. A caller-supplied
`GeneratedKernel` is trusted code, as with the native JIT, not a sandbox.

A validated program with no outputs and no launches skips NVRTC, context
creation and device resources at compile. `run_into` still validates the output
span and active inputs, then returns with zero timings. Nonempty outputs always
need a launch plan.

### Schedules

`GenerateOptions::schedule` selects how stages are built:

| Mode | CUDA stages | Same bits as `Baseline` |
|---|---|---|
| `Baseline` | All scalar: one output per thread, with reduction and matmul inner loops in row-major order. A reduction evaluates an eligible elementwise input in its loop ([reduction prologues](performance.md#reduction-prologues)). A scatter, including a gather's table gradient, with rows of 8 or more elements (or narrower rows with enough ids) runs warps over table row chunks ([CUDA scatters](performance.md#cuda-scatters)), with the same bits. | — |
| `Default` (default) | Fuses [matmul epilogues](performance.md#matmul-epilogues) such as `relu(matmul + bias)` into the matmul's stage, fuses same-shape elementwise chains after reductions ([reduction epilogues](performance.md#reduction-epilogues)), and runs per-row reductions over the last axis together with their consumers in one block per row ([row groups](performance.md#cuda-row-groups)). Each stage then takes the CUDA transformations of [the default recipe](performance.md#the-default-recipe): a strict shared-memory [tile](performance.md#strict-tiled-matmul) for a matmul of 2^24 or more products and for an ordinary 2D matmul of at least 32 output rows and columns that reads a transposed operand in place, an [output block](performance.md#cuda-output-blocks) of several outputs per thread for a large sum of products over other axes than the trailing ones, such as a convolution, a [tree](#tree-reductions) for most reductions of 32 or more terms, and 32-thread blocks for a sum or mean of few outputs that keeps the scalar path ([launch selection](performance.md#cuda-reduction-launch-selection)). | Except sums and means: a tree and a row group add their terms in another order. Min, max, matmuls, elementwise operations, random draws, gathers and scatters keep `Baseline`'s bits, and repeated calls agree bit for bit. |

Reduction epilogues run row operations such as `sqrt(mean + eps)` and `log(sum)`
once per row before broadcasting. A row group (`ScheduleKind::CudaTreeRow`)
runs layer normalization or softmax in one launch: each row's block folds its
sums, means, minima and maxima across its threads as a
[tree reduction](#tree-reductions) does, so its min/max match `Baseline` bit
for bit and its sums and means round differently. Tiles accumulate each output
in ascending K, so they match scalar results bit for
bit. Explicit tile plans also accept batched and broadcast matmuls with rank
>= 2 operands, positive K and a nonempty output of at least 2 rows and 2
columns; `Default` selects them for matmuls of at least 2^24 products with
16 or more output rows and columns
([the tile size threshold](performance.md#the-tile-size-threshold)). A tile reads a transposed or reshaped
operand in place from its source buffer, which the stage's `read_buffers`
name; a tile of a transposed right operand keeps the thread's column
innermost in shared memory so that neighboring threads read neighboring
elements.

A `Default` sum or mean that is not a tree, because it has fewer than 32 terms
or runs over other than trailing axes with more than 1,024 outputs, keeps the
scalar code and order. With at most 4,096 outputs, an output count that 32
divides and a materialized input it runs in 32-thread blocks, the
transformation `Local(0, 32)`; otherwise in 256-thread blocks. The rule and
its measurements are under
[launch selection](performance.md#cuda-reduction-launch-selection).

Under `Default`, while no partial sum overflows, the sum of a tree or a row
group differs from `Baseline`'s sequential sum by at most `2 n u sum|x|` for n
terms, with u = 2^-24. That is
small against the terms' magnitudes but can be many ulps of the result when
terms cancel or n is large; see the
[mode contract](performance.md#graph-optimization-versus-schedules). Use
`Baseline` where the sequential order's bits matter.

### Explicit reduction plans

`reduction_tile(stage)` from `compiler/schedule.hpp` writes a reduction's
tile as loop transformations: blocks of 64 neighboring outputs, a thread
each, that copy chunks of 32 terms into shared memory and add them in index
order, so the stage does not reassociate. `Default` selects it for the long
runs of short reductions that
[launch selection](performance.md#cuda-reduction-launch-selection) names;
elsewhere it is explicit:

| Accepts | Blocks | Threads per block | Shared memory |
|---|---|---|---|
| Unfused reductions of any kind with a nonempty output and domain and a materialized input, over adjacent axes with trailing dimension product 1: suffix reductions, or axes followed only by size-1 dimensions. | `ceil(output_numel / 64)` | 64 | 8,192 bytes, 64 outputs by 32 terms |

Where 64 does not divide the output count, the stage pads it: the threads
past the last output run as the others and store nothing. Every thread
reaches every barrier.

To use it, set the stage's schedule and call `generate_cuda(plan, name)` from
`backends/cuda/render.hpp`, which regenerates source and launches together. There
is no `GenerateOptions` knob. Leave unsupported shapes `Scalar`: an illegal
explicit plan is rejected, never silently replaced. The runtime requires the plan
and checks its geometry. See the
[performance guide](performance.md#explicit-cuda-reduction-schedules) for a
complete example, legality rules and measurements.

Empty-domain sum/mean keep their scalar lowering. There is no tensor-core path.
CUDA follows the CPU contract: contiguous, shape-specialized float32, with no
dynamic shapes or other dtypes.

### Numerical rules

- Arithmetic uses explicit round-to-nearest operations and preserves float
  constant bits. NVRTC runs with `--fmad=false --ftz=false --prec-div=true`, so
  the compiler neither reassociates nor relaxes math; a sum's order is the
  one its schedule writes.
- Sum starts at positive zero; mean divides by the float32 reduction count.
- Constant division, including mean's final division, uses `__fmul_rn` only
  for a signed power-of-two divisor whose exact reciprocal is a normal float32
  value. This preserves the division's rounding, including subnormal results.
  Powers with magnitudes from `2^-127` through `2^126` qualify; other constants
  retain `__fdiv_rn`, including `3`, `10`, zero, infinities and NaNs.
- Empty sum is positive zero, empty mean is NaN, and empty min/max is an error.
- Min/max propagate NaNs and pick the right operand on signed-zero ties.
- Buffer reuse and the `Baseline` schedule never change arithmetic
  or ordering. Only tree sum/mean stages and `CudaTreeRow` row-group sums, from
  `Default` or an explicit plan, reassociate.

Tests compare non-NaN results bit for bit and accept any NaN against NaN. A
`Default` plan that reorders a sum is checked with its tree sums put back on
the scalar schedule, or by tolerance when a row group reorders it.
Constant-division tests use raw-bit equality against runtime division on the
same GPU, with optimization on and off under both schedule modes.

## Blocks and shared memory from transformations

A stage whose schedule has `Local` transformations launches the blocks its
nest describes: one block per iteration of its `Loop` axes, of one thread per
iteration of its `Local` axes, up to 1024. A `Share` transformation on such a
matmul stage copies each chunk's operand tiles into dynamic shared memory,
at most 48 KiB a block, between `__syncthreads()` barriers.
`shared_tile(stage, lanes)` writes the 16x16 tile and the register tiles this
way, and `Default` picks them for every matmul it tiles. On an unfused
reduction over trailing axes, `Share` copies each chunk of every output's
terms the same way, which `reduction_tile(stage)` writes
([explicit reduction plans](#explicit-reduction-plans)). A `Pad`
transformation rounds an axis up to whole blocks, lanes or tiles: a tile of
an output it does not divide launches a block per tile of the padded output,
whose threads past the output store nothing and read row or column 0 of
their operands instead of memory past them. [Performance](performance.md#padded-axes) has the model and
the measurements against handwritten kernels of the same tiles. The runtime
requires the plan and checks the launch against the stage's nest.

## Tree reductions

A reduction whose schedule has
[`Group` transformations](performance.md#groups) reduces each output with one
thread per partial, its lanes: 32, or 64 to 1024 as a second group of 2 to 32
warps. `tree_reduction_schedule(threads, blocks)` writes the groups. Any
nonempty reduction layout is legal, including nonadjacent axes.

```mermaid
flowchart LR
    T[Terms of one output] --> L["Lanes stride through terms<br/>(coalesced for suffix reductions)"]
    L --> W["Fold within a warp<br/>__shfl_down_sync"]
    W --> S["Fold across warps<br/>static shared memory"]
    S --> O[Lane 0 runs epilogue<br/>and stores]
    S -.->|split across blocks| P["Store block partial in<br/>__device__ memory"]
    P --> F["Last block folds<br/>partials in block order"]
    F --> O
```

| Lanes per output | Groups | Outputs per block | Threads per block |
|---|---|---|---|
| 32 (one warp) | `group(1,32)` | 8 | 256 |
| 64 to 1024 | `group(1,32)+group(1,W)`, W warps | 1 | 32 W |

The shared-memory step only runs when an output spans more than one warp. The
epilogue (the mean's division and any fused elementwise chain) runs only after
all shuffles, barriers and split-block partials have completed.

**Split reductions.** A third group, `group(1,B)`, splits a wide output's terms
across B blocks, a power of two up to 32. The last block to finish, found with
`__threadfence` and `atomicAdd`, folds the partials and rearms the completion
count. Splits need an output that owns its block (64 lanes or more) and at most
65536 partial slots (`output_numel * B`). Calls on one kernel are serialized,
so counts never interleave.

**Rounding.** The fold order is fixed by the groups, innermost first: within
each warp, then across the block's warps, then across blocks. So results are
deterministic from call to call. Sums start each lane at positive zero and add with `__fadd_rn`,
which rounds differently from sequential order.

**Min/max stay exact.** Each lane also tracks the step index of its selection. A
partial replaces another when it is NaN and the other is not, or when neither is
NaN and it is better or ties at a later index; NaN against NaN keeps the earlier
index. This reproduces the sequential result exactly, including NaN propagation
and signed-zero ties.

`Default` selects a tree by the first CUDA reduction rule of
[the default recipe](performance.md#the-default-recipe), for sums, means,
minima and maxima alike, so its sums and means reassociate:

| Condition | Schedule |
|---|---|
| fewer than 32 terms | scalar |
| not a suffix layout and more than 1024 outputs | scalar; per-output threads already load coalesced |
| otherwise | tree; lanes double from 32 while that keeps at most 64K threads and at least 8 terms per lane |
| not a suffix layout and 256 or more outputs | the tree keeps 32 lanes, whose 8 outputs to a block read neighboring addresses |
| 1024 lanes reached | blocks double up to 32 under the same rule |

A sum or mean the first two rows leave scalar may run in
[32-thread blocks](performance.md#cuda-reduction-launch-selection).

The runtime requires the plan and checks its geometry: with P outputs per
block, `ceil(output_numel / P) * B` blocks of `P * lanes` threads, with no
dynamic shared memory.

## Timings and finite benchmark

Build `example_cuda_bench` and run `examples/cuda_bench` from the build directory.
It runs 40 workloads (elementwise, broadcast, reduction, composed and matmul,
including strict 256³ to 1024³, batched and broadcast matmuls, and 7 reduction
cases), each with three warmups and fifteen samples, then exits. No native JIT is
needed.

| Option | Values |
|---|---|
| `--mode` | `allocate` (`reuse_device_buffers=false`), `reuse` (API default), or `both` (default) |
| `--schedule` | `baseline` (default); `all` = `baseline,default,tile16`; `reductions` = `default,scalar-reduction`; or a comma-separated list |

These benchmark policies do not change automatic scheduling. Multiple schedules
run in rotating paired order. Independent host references are computed first, and
every result is checked outside the timed call: bit for bit, or within the
rounding bound of the reordered sum for a variant whose plan reorders one.

CSV columns are in milliseconds:

| Column | Measures |
|---|---|
| NVRTC, module load | One compile cost each. |
| Allocation | Median; excludes cleanup. Reused allocations are paid before sampling. |
| Upload | Median; comparing inputs with their last upload, then synchronous pageable-host copies of the changed ones. Warmed reuse samples copy nothing. |
| Download | Median; synchronous pageable-host copy. |
| Execution | GPU events around stage launches only. |
| Wall | Median whole `run_into`, including validation, synchronization and cleanup; need not equal the sum of the components. |

Components other than execution use monotonic host timers. Do not compare GPU
event time alone to CPU end-to-end time.

Run GPU benchmarks serially with no other GPU work, and record GPU, driver,
toolkit, build configuration and sample counts.
`examples/benchmarks/capture_cuda_bench.py` records these and refuses stale builds. The
benchmark compares this library's modes and schedules, not peak throughput. The
[performance guide](performance.md#representative-cuda-benchmark) covers
schedules, artifacts, captures and results.

`example_cuda_residency_bench` separately compares host and device calls with
identical plans, values and a shared context. Its resident call time excludes
separately reported upload setup and correctness transfers. See the
[resident benchmark](performance.md#resident-cuda-benchmark) and
[measured comparisons](performance.md#measured-resident-and-scratch-comparisons).
Its standalone capture does not use the manifest validator, and its zero resident
transfer timings do not prove copies are absent; runtime tests count actual driver
transfers.

## Earlier allocation measurement

This predates stage schedules: an earlier four-case benchmark using the scalar
schedule, where "baseline" is today's `--mode allocate`. The current benchmark
runs a larger suite and no longer reproduces these rows.

Measured 2026-10-17 22:28:19 UTC on an RTX 3060 Ti (8 GiB, compute 8.6), driver
617.42, NVRTC 12.8.93, MSVC 19.51 Release, three warmups and fifteen calls per
case and mode, with all bitwise checks passing. The run held the `intellect-build`
mutex to exclude other GPU work and reused the existing driver cache. Hashes are
in `.enma/cuda-examples/benchmark-final.json`; the CSV is
`.enma/cuda-examples/benchmark-isolated.csv`.

Medians in milliseconds:

| Case | Mode | Allocation | Upload | GPU execution | Download | Whole call |
|---|---|---:|---:|---:|---:|---:|
| elementwise-256 | baseline | 0.034900 | 0.157900 | 0.009216 | 0.017800 | 0.313400 |
| elementwise-256 | reuse | 0.000000 | 0.017300 | 0.008192 | 0.008800 | 0.047000 |
| elementwise-1048576 | baseline | 0.122800 | 1.338100 | 0.034816 | 0.499200 | 2.442400 |
| elementwise-1048576 | reuse | 0.000100 | 1.150400 | 0.034816 | 0.553700 | 1.869000 |
| row-sum-1024x1024 | baseline | 0.058400 | 0.539100 | 0.163488 | 0.011300 | 0.955100 |
| row-sum-1024x1024 | reuse | 0.000000 | 0.412200 | 0.162816 | 0.011500 | 0.601800 |
| matmul-128x128x128 | baseline | 0.051700 | 0.192100 | 0.022208 | 0.025800 | 0.412000 |
| matmul-128x128x128 | reuse | 0.000000 | 0.033500 | 0.015104 | 0.017600 | 0.074100 |

Baseline/reuse whole-call ratios were 6.67, 1.31, 1.59 and 5.56: single-machine
observations, not general speedups. Baseline always ran first, so run order does
not isolate every clock or cache effect.

Single compile costs:

| Case | NVRTC baseline/reuse | Module load baseline/reuse |
|---|---:|---:|
| elementwise-256 | 23.341200 / 16.423000 | 0.424800 / 0.348300 |
| elementwise-1048576 | 16.667700 / 17.150400 | 0.442600 / 0.425900 |
| row-sum-1024x1024 | 26.961900 / 28.778500 | 0.400200 / 0.511500 |
| matmul-128x128x128 | 29.275400 / 29.125000 | 0.443100 / 0.390500 |

Compile happens before reuse can matter, so these pairs show no reuse benefit.

Transfers dominate the large pointwise case. Host launch, copy and allocation
overhead dominate small pointwise and matmul calls. The row reduction has a larger
sequential GPU share but still spends more time in transfers and host overhead.
These results motivated reuse as the default; they do not justify changing
reduction order or enabling FMA or relaxed math.

[Documentation home](index.md)
