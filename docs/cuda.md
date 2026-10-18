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

On Windows, deploy the matching NVRTC and NVRTC builtins DLLs next to the
executable, or make them discoverable in that process's DLL search path. The
NVIDIA driver provides `nvcuda.dll`; do not substitute a toolkit stub. On Linux,
make the toolkit NVRTC shared libraries and installed driver library discoverable
by the dynamic loader. CMake's test deployment does not replace application
packaging. A toolkit without a GPU can run the NVRTC-only compilation test.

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
exclude inputs, output and dynamic shared memory. When sharing is not requested,
verification is false and scratch slots stay distinct. A valid plan with modified
source, or accepted metadata-only source without a plan, also keeps distinct
slots and reports false. The submitted source still compiles unchanged. This is
an optimization fallback, not a sandbox. Invalid metadata remains an error.
Planless Scalar and CudaMatmul programs retain their supported compatibility path;
`CudaReduction` still requires a complete plan. A verified empty program may report
true with zero bytes and slots.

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
for large ordinary 2D matmuls. Explicit tile16 plans also support batched and
broadcast matmul with rank >= 2 operands, positive K and a nonempty output;
only automatic `Default` batch selection remains deferred. Each tiled output
still accumulates in ascending K, so results match the scalar schedule bit for
bit. Neither automatic policy changed in step 5.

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
call `generate_cuda(plan, name)` from `render/cuda.hpp` to regenerate source and
launches together. The runtime requires the plan for `CudaReduction` and checks
its geometry. See the [performance guide](performance.md#explicit-cuda-reduction-schedules)
for a complete example, legality and measurements. Empty-domain sum/mean keep
their scalar lowering. There is no tensor-core path. CUDA supports the same
contiguous, shape-specialized float32 contract as CPU code, not dynamic shapes
or new dtypes. Bounded optional autotuning is still pending.

CUDA arithmetic uses explicit round-to-nearest operations and preserves float
constant bits. NVRTC uses `--fmad=false --ftz=false --prec-div=true`, without
reassociation or relaxed math. Sum starts at positive zero. Mean divides by
the float32 reduction count. Empty sum is positive zero, empty mean is NaN, and
empty min/max is an error. Min/max propagate NaNs and select the right operand
on signed-zero ties. Tests compare non-NaN results bit-for-bit and accept any NaN
against NaN. Neither buffer reuse nor the schedule changes arithmetic or ordering.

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

[Back to the README](../README.md)
