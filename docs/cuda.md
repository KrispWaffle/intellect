# CUDA execution

## Build and deployment

CUDA is optional. `INTELLECT_ENABLE_CUDA=OFF` is the default and has no CUDA
SDK dependency. `generate(expression, {genType::CUDA})` still returns CUDA source
and launch metadata in that build. Generation never compiles or executes code.

To execute, configure with `-DINTELLECT_ENABLE_CUDA=ON` and install a CUDA toolkit
with NVRTC and development libraries, plus an NVIDIA driver compatible with it.
CMake finds `CUDA::nvrtc` and `CUDA::cuda_driver` through FindCUDAToolkit; use
`-DCUDAToolkit_ROOT=/path/to/cuda` for a nonstandard installation. The host needs
only a C++20 compiler, not nvcc. NVRTC compiles source in process and the driver
loads PTX for the selected device.

CUDA 12.x and 13.x use the same runtime API here; the internal context creation
adapter supplies CUDA 13's optional parameters without changing context ownership.
Windows build validation covers official CUDA 12.8, 13.3, and 13.4 toolkits with
MSVC 2022. GPU smoke checks cover 12.8 and 13.3 on an RTX 5070 with driver 610.88.
Use a fresh build directory and an explicit `CUDAToolkit_ROOT` when switching
toolkits; do not reuse a cache containing another version's headers or libraries.
For example, configure separate `build/cuda128` and `build/cuda134` directories
with roots `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8` and
`C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.4` respectively.

Because execution uses NVRTC-generated PTX, the driver must support that PTX
version; CUDA's general minor-version compatibility does not guarantee PTX JIT
compatibility. For example, CUDA 13.4 builds with driver 610.88 installed but
its PTX is rejected by that driver's CUDA 13.3 implementation with
`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`. Use a driver supporting the selected
toolkit's PTX or select an older compatible toolkit; do not mix NVRTC DLLs from
different versions. See NVIDIA's [minor-version compatibility limits](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).

On Windows, deploy the matching NVRTC and NVRTC builtins DLLs next to the
executable, or make them discoverable in that process's DLL search path. The
NVIDIA driver provides `nvcuda.dll`; do not substitute a toolkit stub. On Linux,
make the toolkit NVRTC shared libraries and installed driver library discoverable
by the dynamic loader. CMake's test deployment does not replace application
packaging. A toolkit without a GPU can run the NVRTC-only compilation test.

CMake resolves Windows runtime DLLs within the selected toolkit's `bin/x64`
(newer CUDA 13) or `bin` directory and requires both NVRTC and its builtins in
the same directory. It copies these DLLs next to built executables and records
`INTELLECT_CUDA_RUNTIME_DIR` for test and benchmark processes. `CUDAToolkit_BIN_DIR`
continues to identify the original toolkit tools/header layout. No global PATH
change or external CMake adapter is needed. Run `cuda.smoke`, `execution.cuda`,
`cuda.residency`, `cuda.tuning`, and `example.cuda_bench` with
`INTELLECT_REQUIRE_CUDA_TESTS=ON` against each selected toolkit to check runtime
loading, context behavior, and capture inputs; the CUDA hardware suites provide
broader numerical coverage. CI workflows remain manually dispatched.

The research setup for this change uses an ignored, project-local SDK assembled
from pinned official NVIDIA runtime 12.8.90 and NVRTC 12.8.93 wheels. It is not a
standard full toolkit installation. Those wheels omitted import libraries and
version metadata; the local setup generated import libraries from the DLL exports
and a version sentinel. Its provenance and hashes live in
`.enma/cuda-prereqs/README.md`. Do not copy that private build path into portable
CMake configuration or treat the wheel layout as an installed CUDA toolkit.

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

`examples/cuda.cpp` checks this composition, repeated execution, borrowed-span
rebinding, host mutation, reset, Tensor rebinding and `run_into`. It also chains
two kernels through caller-owned device buffers with one upload and one final
download. Build target
`example_cuda` and run `examples/cuda` in the build directory, adding the
configuration directory and `.exe` for Visual Studio.

`availability(device)` reports unavailable prerequisites with a reason. A bad
device index or program is an error, not a reason to skip a test. The CLI reports
execution errors as exit code 1. The example and benchmark return 77 only when
availability reports missing prerequisites.

`bind_input(argument_index, span)` borrows the host memory. Keep it alive until
reset/rebind or the last execution. The Tensor overload retains its owner. Every
run uploads current host inputs, even if pointers are unchanged. `reset_inputs()`
restores the original bindings. Shapes and sizes must match; shape changes require
recompilation. `run_into` accepts an exactly sized output span that cannot overlap
an input. One object must not run or rebind concurrently. Kernels are move-only
and own their stream, compiled module and private allocations. A context ownership
state can be shared explicitly with other kernels and device buffers.

`reuse_device_buffers` defaults to true. The first nonempty host run allocates
device storage for input, scratch and output bindings. Each instance retains its
private allocations until destruction, including while idle or after
`reset_inputs()`. With default `reuse_scratch=false`, requested buffer bytes are
the sum of `bindings[i].byte_size`, in addition to context and module overhead.
Keeping several kernels alive retains each kernel's private storage separately.

Set `options.reuse_device_buffers = false` before compiling to allocate and free
device buffers on each run instead. That explicit baseline releases buffer memory
between calls at the cost of repeated allocation. Both modes still upload current
host inputs and download output on every nonempty run. Scratch data stays on
device between stages within a run. Neither mode caches host input values.

## Device-resident execution

`CudaContext::create(device)` returns a copyable ownership handle. Set
`CudaJitOptions::context` when compiling kernels that exchange device buffers.
The explicit context selects the device even if `options.device` differs. Without
it, each compile creates a fresh owner using `options.device`. Two independently
created contexts on the same device are not interchangeable. `kernel.context()`
returns a handle to that kernel's owner.

This complete example uploads once, chains two separately compiled kernels twice,
then downloads the final result:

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

`CudaDeviceBuffer` is move-only and owns a contiguous, shape-specialized float32
allocation. `shape()`, `dtype()`, `numel()` and `byte_size()` describe it.
A nonempty allocation starts uninitialized. A successful `upload` or completed
`run_device` initializes it; `initialized()` reports that state. Zero-element
buffers are initialized without allocation or transfer. A rank-zero shape has one
element. Moves transfer ownership and readiness; other operations on a moved-from
buffer or context throw `std::logic_error`. Self-move is a no-op. Copies of a
context, buffers and kernels retain the same context state, so a buffer outlives
its producing kernel and the original context handle.

Every Input binding needs exactly one `CudaDeviceInput`, including currently
unread bindings. Use `BufferBinding::argument_index`, not an assumed graph input
order. Input list order does not matter. Buffers must match shape, dtype, element
count, capacity and context-owner identity. Nonempty inputs must be initialized.
Inputs may alias each other; the output cannot alias an input or private scratch.
Generated CUDA entries declare input bindings as `const float *__restrict__`.
This permits input/input sharing because those elements are never modified during
a launch. Direct source callers must also keep inputs disjoint from writable storage,
as required by the kernel ABI. Scratch and output parameters remain `float *`,
including scratch read by later stages, so scratch slot reuse stays unrestricted.
There are no views, imported pointers, external streams or device-backed Tensors.
The second graph above still uses an ordinary host ARRAY for shape specialization.

`upload` and `download` require exactly sized host spans. Upload completes before
returning; download completes the host destination. `run_device` synchronizes all
its launches before returning. Synchronous operations sharing one context serialize.
Do not race operations, moves or destruction on the same object. Sequential moves
to another host thread are supported, and every operation preserves the caller's
entire CUDA context stack.

`run_device` never reads host Tensor storage or changes `bind_input` replacements.
Changing host data after an upload does not change resident inputs until the next
explicit upload. A later host `run` or `run_into` still uploads the current active
host values and observes the same replacements as before the resident call.
Validation failures leave output contents and readiness unchanged. Once submission
starts, the nonempty output is uninitialized until success. After a submitted
failure, upload or successfully overwrite it before downloading or consuming it.
Fatal execution/context errors poison the shared context and propagate; they do
not trigger a silent retry. Recoverable argument, compilation and allocation
failures do not invalidate unrelated owners.

## Scratch sharing versus allocation retention

These controls are independent and do not alter schedules or arithmetic:

- `reuse_device_buffers=true` retains private allocations across calls. For host
  calls that includes inputs and output; for resident calls it retains only
  private scratch. Caller-owned device buffers have their own lifetime regardless
  of this option. Set false for the per-call private allocation baseline.
- `reuse_scratch=false` is the default. Set true to request lifetime sharing
  between logical scratch bindings in one kernel. Inputs and the output never
  share a scratch slot, nor do different kernels share private scratch pools.

Sharing requires an exact regeneration check of the submitted CUDA source and
all launch fields against a validated deep plan snapshot. The runtime keeps
private immutable access facts, not mutable public graph nodes. Slots can share
only when an earlier scratch's last read is strictly before the later producer.
A launch that reads one scratch while producing another cannot alias them. Empty
scratch bindings keep their argument positions but need no allocation.

`kernel.scratch_info()` reports `logical_bytes`, `physical_bytes`, `allocations`
and `verified_access`. `allocations` is the planned physical scratch slot count,
not an allocation-call counter or the amount currently retained. All fields
exclude inputs, output and dynamic shared memory. When neither sharing nor tuning
is requested, verification is false and scratch slots stay distinct. Tuning can
verify access without enabling sharing; `reuse_scratch=false` still keeps distinct
slots. A valid plan with modified
source, or accepted metadata-only source without a plan, also keeps distinct
slots and reports false. The submitted source still compiles unchanged. This is
an optimization fallback, not a sandbox. Invalid metadata remains an error.
Planless Scalar and CudaMatmul programs retain their supported compatibility path;
`CudaReduction` still requires a complete plan. A verified empty program may report
true with zero bytes and slots.

## CUDA graph replay

Graphs are disabled by default. Set `CudaJitOptions::graphs = true`, or
`options.cuda.graphs = true` for `Kernel::compile`, to replay a kernel's launches
as one CUDA graph instead of one `cuLaunchKernel` per stage:

```cpp
CompileOptions options{Device::cuda(0)};
options.cuda.graphs = true;
auto kernel = Kernel::compile(nn::log_softmax(x), options);
kernel.run();                   // captures the stage launches, then replays them
kernel.run();                   // replays without capturing
kernel.cuda().graphs().replays; // 2
```

The first nonempty run captures the launch sequence on the kernel's stream and
instantiates it. Later runs replay that graph with one `cuGraphLaunch`. The
captured kernels, launch order, grid and arguments are the same as direct
launches, so results are bit-identical. Uploads, downloads and synchronization
happen outside the graph, as before.

A graph is valid only for the device pointers it captured. Each run compares its
argument pointers with the last capture. When they differ, it captures again and
updates the executable graph in place with `cuGraphExecUpdate`, and reinstantiates
only if the driver refuses the update. Pointers stay put for host runs with
`reuse_device_buffers=true` (the default) and for `run_device` calls with the same
buffers. Per-call allocation or alternating resident outputs recapture on most
runs. They still run correctly, but get little or no benefit.

`kernel.graphs()` reports `captures` (including the first), `updates` (captures
applied in place) and `replays` (graph launches). With graphs off, all three stay
zero. Tuning trials always launch directly. A tuned or cached selection is the
program that gets captured. A failed capture ends the capture and leaves no graph
behind, so the next run captures again. `timings().execution_ms` measures the
replay only: capture happens before the start event.

Graphs remove per-launch CPU overhead. They do not remove the stages themselves
or the host transfers of `run`/`run_into`. The benefit is largest for small
multi-stage programs on resident buffers.
[examples/function_jit.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/function_jit.cpp) compares the two on a
10-stage layer norm and log-softmax.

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

Launch `i` belongs to plan stage `i`, and the entries sum to `execution_ms`.
Each entry spans the previous event to the end of that launch, so when the host
issues launches more slowly than the GPU runs them, the idle wait is charged to
the next stage. The extra events add a little overhead per launch; measure
whole-call time with a build that leaves stage timing off.
[examples/kernel_analysis.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/kernel_analysis.cpp) does that.
Stage timing needs direct launches, so `Kernel::compile` rejects it together with
`graphs`. Tuning trials never record stage times. Runs without launches leave
`stage_ms` empty.

## Optional autotuning

Tuning is disabled by default. Set `CudaJitOptions::tune.enabled = true` to compare
strict scalar and tile16 schedules for eligible matmul stages. The requested plan
is the fallback. Tuning does not change fusion, stage partitioning, fixed reduction
schedules, shape specialization or numerical policy. It is not a `GenerateOptions`
setting and does not change `Baseline` or `Default` policy.

`CudaTuneOptions::budget` defaults to 250 milliseconds and accepts 0 through 5000.
The example below uses 5000 to give a first comparison more time to finish. This
does not change the API default. The budget covers active optional first-run work,
not idle time between compile and run, mandatory input admission/upload, or the
final requested execution. It is cooperative, not a hard timeout. A synchronous
compile, allocation or GPU operation can finish after the budget; the runtime
then stops additional optional work, cleans up and uses the requested fallback.
Zero budget permits a valid cache hit but no new comparison on a miss.

The no-throw swap to the selected executable is the commit point. Trial buffers
and the losing candidate module are released, and the final budget and context
health checks run, before that swap. Expiry before it keeps the requested
fallback. After a successful swap, retiring the obsolete fallback module is
mandatory cleanup outside the optional budget. A successful `elapsed_ms` stops at
the commit point; the whole first call also includes that retirement and the final
requested execution. A decision is cached only after retirement and health checks
succeed.

`kernel.tuning()` returns `CudaTuneInfo`:

| State | Meaning |
|---|---|
| `Disabled` | Tuning was not enabled. No cache lookup or trials. |
| `Pending` | A cache miss compiled the requested fallback. The first admitted execution may compare candidates. Rejected ordinary arguments leave this state unchanged. |
| `Skipped` | The request is not eligible or exceeds an optional admission bound. Ordinary execution remains available. |
| `Measured` | Both candidates passed validation and completed measurement within the budget. Either scalar or tile16 may win. |
| `CacheHit` | A compatible cached decision selected the ordinary compiled module, without new trials. |
| `Fallback` | The attempt could not finish safely, for example because of budget exhaustion, a busy device, a recoverable candidate failure or a validation mismatch. The requested schedule remains selected. |

A completed attempt is terminal for that object. Repeated calls do not retry it.
The finite [cuda_tuning example](https://github.com/KrispWaffle/intellect/blob/main/examples/cuda_tuning.cpp) prints the actual
state and reason before and after execution, selected plan, extra compile count,
validation count, sample medians/counts, optional time to commit and budget-overrun
flag. It separately reports ordinary compile/NVRTC/module-load and whole-call timings.
It checks a 65x129 by 129x81 matmul plus broadcast bias against an independent
ascending-K float32 reference, including NaNs. It changes borrowed host input
values between repeated calls, then compiles a fresh equivalent graph with other
values and another kernel name. If the first comparison completes and its decision
is retained, that fresh compile can demonstrate `CacheHit`. The example reports
fallback honestly; it does not require a GPU performance winner or a cache hit.

Build and run it on the development Windows layout:

```sh
cmake --build build/cuda-msvc --config Release --target example_cuda_tuning --parallel 4
build/cuda-msvc/examples/Release/cuda_tuning.exe --require
```

Other multi-configuration builds also add `Release/`. Single-configuration builds
omit it; non-Windows builds omit `.exe`. The executable accepts only optional
`--require`, exits after four checked calls, and returns 77 for unavailable CUDA,
or 1 with `--require`. Invalid arguments return 2. Its CTest registration uses the
same required-or-skip policy and `intellect_gpu` lock as the other CUDA examples.
This is a diagnostic example, not a benchmark or a hard-latency guarantee.

This standalone program enables tuning and checks one irregular matmul plus bias.
Compile its host reference with `/fp:strict` on MSVC or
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

An opt-in first execution can replace the selected executable. References from
`generated()` and `scratch_info()`, including interior strings, plans and launches,
can become invalid. Fetch reporting references after that first call. The selected
public metadata does not authorize later graph mutation to change the executable.
Disabled tuning retains the existing metadata behavior.

Trial validation uses private guarded input copies, reference/candidate outputs
and scratch, never the caller's output as trial workspace. The scalar reference
uses distinct scratch. Sharing, when requested, is validated separately if it
changes allocation mapping. Output comparisons require identical non-NaN bits;
any NaN matches any NaN. Input preservation includes exact NaN payload bits.
Only validated configurations are timed. The final requested call still uploads
current host inputs, or uses the explicitly supplied resident buffers. Tuning does
not cache input values or reset host replacements.

Recoverable optional failures may select fallback only after successful cleanup
and a healthy context check. If that cleanup itself fails, the call reports the
error; later tuning on the same context uses fallback until the retained
resources are released. Fatal execution/context errors propagate and poison
all owners sharing that context. They never become successful fallback calls.
Private trials do not invalidate a ready resident output; normal readiness rules
apply when the final execution is submitted. See the
[performance guide](performance.md#bounded-opt-in-tuning) for cache identity,
measurement order and fixed resource bounds. No new performance measurements are
reported in this section.

## Stages and numerical behavior

`GeneratedKernel::kernel_name` is the stem. CUDA entries are named
`stem_stage_0`, `stem_stage_1`, and so on. `launches` gives their ordered grid,
block, output count, destination and read buffers, plus the stage schedule,
matmul operand buffers and dynamic shared-memory bytes. `plan` holds
the `KernelPlan` they came from. All entries receive every
binding in the original order: inputs, scratch, then output. Source-only callers
must allocate those buffers and honor the launch order. Empty stages do not
launch. Generation validates the exact stage dependencies against IR. The runtime
checks declared launch metadata bounds, roles, producer order and device limits;
it does not parse CUDA source to prove that the declarations match its accesses.
A caller-supplied `GeneratedKernel` is trusted code and metadata, like native JIT
input, not a sandbox.

For a validated zero-output program with no launches, `compile` checks bindings
and device availability but skips NVRTC, context creation and device resources.
`run_into` still validates the output span and active inputs, then returns without
allocation, transfer or launch. Its timing fields remain zero. This does not let
nonempty outputs omit a launch plan.

Scalar stages compute one output per GPU thread, with reduction and matmul
inner loops sequential in row-major order. `GenerateOptions::schedule` defaults
to `ScheduleMode::Baseline`, where every stage is scalar. `ScheduleMode::Default`
fuses a direct matmul bias add and selects a strict 16x16x16 shared-memory tile
for large ordinary 2D matmuls. It also fuses same-shape elementwise chains after
reductions, so row operations such as `sqrt(mean + eps)` and `log(sum)` run
once per row before broadcasting. See [reduction epilogues](performance.md#reduction-epilogues).
Explicit tile16 plans also support batched and
broadcast matmul with rank >= 2 operands, positive K and a nonempty output;
only automatic `Default` batch selection remains deferred. Each tiled output
still accumulates in ascending K, so results match the scalar schedule bit for
bit. On CUDA, `Default` also gives min/max reductions of 32 or more terms a
[tree reduction](#tree-reductions) that keeps the sequential result bit for bit.
`ScheduleMode::Fast` is `Default` plus tree sum/mean reductions, which
reassociate additions and so round differently from the scalar order.

Explicit `ScheduleKind::CudaReduction` plans add two strict reduction variants.
Both set `output_block = 32` and zero matmul tile fields:

- `reduction_chunk = 0` accepts any nonempty unfused reduction with a positive
  reduction count, including nonadjacent axes. It emits the same scalar code
  with a 32-thread block and no shared memory, instead of `Scalar`'s 256 threads.
- `reduction_chunk = 32` requires adjacent axes with trailing dimension product
  1, including suffix reductions and axes followed only by size-1 dimensions.
  It uses 256 physical threads and 4224 dynamic shared bytes for a padded
  `float tile[32][33]`. Up to 32 owners consume loaded terms sequentially in
  ascending order, skipping padding. Both variants use `ceil(output_numel/32)`
  blocks; neither uses a tree reduction or reassociates updates.

Leave unsupported shapes `Scalar`; an explicitly illegal plan rejects rather
than falling back. There is no new `GenerateOptions` knob. Mutate the plan and
call `generate_cuda(plan, name)` from `backends/cuda/render.hpp` to regenerate source and
launches together. The runtime requires the plan for `CudaReduction` and checks
its geometry. See the [performance guide](performance.md#explicit-cuda-reduction-schedules)
for a complete example, legality and measurements. Empty-domain sum/mean keep
their scalar lowering. There is no tensor-core path. CUDA supports the same
contiguous, shape-specialized float32 contract as CPU code, not dynamic shapes
or new dtypes. Optional tuning compares only these existing strict matmul schedules.

CUDA arithmetic uses explicit round-to-nearest operations and preserves float
constant bits. NVRTC uses `--fmad=false --ftz=false --prec-div=true`, without
reassociation or relaxed math. Sum starts at positive zero. Mean divides by
the float32 reduction count. Empty sum is positive zero, empty mean is NaN, and
empty min/max is an error. Min/max propagate NaNs and select the right operand
on signed-zero ties. Tests compare non-NaN results bit-for-bit and accept any NaN
against NaN. Buffer reuse never changes arithmetic or ordering, and neither does
any `Baseline` or `Default` schedule. Only tree sum/mean stages, which `Fast` or
an explicit plan selects, reassociate.

## Tree reductions

`ScheduleKind::CudaTreeReduction` gives each output `reduction_chunk` lanes, a
power of two from 32 to 1024. Lanes stride through the reduction's terms, so a
suffix reduction's loads are consecutive across a warp. Each output then folds
its lanes' partials with `__shfl_down_sync`, through static shared memory once
it spans more than one warp. One-warp outputs pack `output_block = 8` to a
256-thread block; wider outputs own a block of `reduction_chunk` threads
(`output_block = 1`). Any nonempty reduction layout is legal, including
nonadjacent axes. Only lane 0 runs the epilogue (the mean's division) and the
store.

A wide output can also split its terms across `reduction_blocks` blocks, a power
of two up to 32. Each block stores its partial in module-scope `__device__`
memory, and the last block to finish, found with `__threadfence` and
`atomicAdd`, folds them in block order and rearms the completion count. Splits
need `output_block = 1` and at most 65536 partial slots
(`output_numel * reduction_blocks`). Calls on one kernel are serialized, so
counts never interleave. Other schedules keep `reduction_blocks = 0`.

The fold order is fixed by the schedule, so results are deterministic call to
call. Sums start every lane at positive zero and add with `__fadd_rn`, which
rounds differently from the sequential order. Min/max lanes also track the step
index of their current selection. A partial replaces another when it is NaN and
the other is not, or when neither is NaN and it is better or ties at a later
index; NaN against NaN keeps the earlier index. That reproduces the sequential
recurrence exactly, including NaN propagation and signed-zero ties.

Automatic selection, in `Default` for min/max and in `Fast` for every kind:

| Condition | Schedule |
|---|---|
| fewer than 32 terms | scalar |
| not a suffix layout and more than 1024 outputs | scalar; per-output threads already load coalesced |
| otherwise | tree; lanes double from 32 while that keeps at most 64K threads and at least 8 terms per lane |
| 1024 lanes reached | blocks double up to 32 under the same rule |

The runtime requires the plan for tree reductions and checks their geometry:
`ceil(output_numel / output_block) * reduction_blocks` blocks of
`output_block * reduction_chunk` threads and no dynamic shared memory.
Only the final result lane performs mean's division and any fused epilogue,
after all shuffles, barriers and split-block partials have completed.

## Timings and finite benchmark

Build `example_cuda_bench`, then run `examples/cuda_bench` in the build directory.
It exits after 40 representative workloads: elementwise, broadcast, reduction,
composed and matmul cases, including strict 256³ to 1024³, batched and broadcast
matmuls and 7 added reduction cases. Each case, mode and schedule runs three
warmups and fifteen samples.
Two axes are independent. `--mode allocate` explicitly sets
`reuse_device_buffers=false` and `--mode reuse` uses the API default of true;
`both`, the default, runs each. `--schedule` defaults to `baseline`; `all` still
means only `baseline,default,tile16`. Use `--schedule reductions` to compare
`default,scalar32-reduction,staged32-reduction`, or pass a comma-separated list
of policy names. These benchmark policies do not change automatic scheduling.
Several schedules are measured in rotating paired order. Independent host
references compute expected results
before measurement, and every result is checked bit-for-bit outside the timed
call. No native JIT is needed. The [performance guide](performance.md#representative-cuda-benchmark)
describes schedules, artifacts, captures and measured results.

CSV output reports milliseconds. NVRTC and module load are single compile costs;
allocation, upload, execution and download are medians of per-run
`CudaJitKernel::timings()` values after warmup. Execution uses GPU events around
stage launches only. Other components use monotonic host timers. Wall time is
the median whole `run_into` duration, including validation, synchronization and
cleanup, so it need not equal the sum of component medians. Allocation excludes
cleanup and reused allocations are paid before measured samples. Upload and
download include synchronous pageable-host copies. Do not compare event time
alone to CPU end-to-end time.

Run GPU benchmarks serially, without concurrent GPU tests or workloads. Record
GPU, driver, toolkit, build configuration and sample counts with results.
`examples/capture_cuda_bench.py` records these and refuses stale builds. The
benchmark compares this library's modes and schedules, not peak throughput.
Further optimization must follow the measured bottleneck without weakening
strict math.

`example_cuda_residency_bench` is a separate finite benchmark for explicit
residency and scratch sharing. It compares host and device calls with identical
plans, values and a shared context. Resident public-call time excludes separately
reported upload setup and correctness transfers. See
[resident benchmark](performance.md#resident-cuda-benchmark) for commands, artifacts
and timing scope, plus the
[measured comparisons](performance.md#measured-resident-and-scratch-comparisons).
The standalone capture does not use the existing manifest validator. Its zero
resident transfer timings are not proof of absent copies; separate runtime tests
count actual driver transfers.

## Earlier allocation measurement

This section predates stage schedules. It used the earlier four-case benchmark
(elementwise counts 256 and 1048576, 1024 by 1024 row sum and 128 by 128
matmul) with the scalar schedule. Its "baseline" is the explicit per-call
allocation mode, now `--mode allocate`. The current executable runs the larger
suite above, so the command below no longer reproduces these four rows.

On 2026-10-17 at 22:28:19 UTC, the development RTX 3060 Ti (8 GiB, compute 8.6),
driver 617.42, NVRTC 12.8.93 and MSVC 19.51 Release completed all bitwise checks.
The run used three warmups and fifteen measured calls per case/mode after the
caller-context stack fix, empty-plan fix and default-reuse change. The build and
measurement held the same `intellect-build` mutex as build/test lanes to exclude
their GPU work. The verified Release executable was newer than
`examples/cuda_bench.cpp`, `src/cuda_jit.cpp` and `src/cuda_jit.hpp`.

The local build command was:

```sh
cmake --build build/cuda-msvc --config Release --target example_cuda_bench --parallel 4
```

The measurement wrapper invoked the following executable with a process-local
cache path. It also checked source timestamps and saved source/binary hashes in
`.enma/cuda-examples/benchmark-final.json`. The CSV is
`.enma/cuda-examples/benchmark-isolated.csv`.

```powershell
$env:CUDA_CACHE_PATH = Join-Path $PWD '.enma/cuda-examples/driver-cache'
New-Item -ItemType Directory -Force $env:CUDA_CACHE_PATH | Out-Null
& '.\build\cuda-msvc\examples\Release\cuda_bench.exe' --require
```

`--require` makes unavailable CUDA prerequisites a failure rather than a skip.
This run reused the existing driver-cache directory. Medians are in milliseconds:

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

Baseline/reuse whole-call ratios were 6.67, 1.31, 1.59 and 5.56 respectively.
These are single-machine observations, not hardware-independent speedup factors.
Baseline always ran before reuse, so run order does not isolate every clock/cache
effect. This run replaces earlier measurements that predated the final runtime;
exploratory runs with a different mutex also had unverified isolation.

Single compile costs for this isolated run were:

| Case | NVRTC baseline/reuse | Module load baseline/reuse |
|---|---:|---:|
| elementwise-256 | 23.341200 / 16.423000 | 0.424800 / 0.348300 |
| elementwise-1048576 | 16.667700 / 17.150400 | 0.442600 / 0.425900 |
| row-sum-1024x1024 | 26.961900 / 28.778500 | 0.400200 / 0.511500 |
| matmul-128x128x128 | 29.275400 / 29.125000 | 0.443100 / 0.390500 |

Compile costs occur before allocation reuse can matter. Module loads used the
existing driver cache, and baseline ran first for every case. Neither compile-cost
pair isolates an allocation-reuse benefit.

For the large pointwise case, transfer time dominates GPU arithmetic. For small
pointwise and matmul calls, host launch/copy/allocation overhead dominates the
GPU-event time. Row reduction has a larger sequential GPU component but still
spends more time in transfers and host overhead. Reuse is now the default for
repeated calls, with the retained-memory tradeoff described above. The explicit
false baseline remains available. Transfer and launch overhead are candidates
for further measurement; these results do not justify changing reduction order
or enabling FMA/relaxed math.

[Documentation home](index.md)
