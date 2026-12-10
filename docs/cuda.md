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
`generate(expression, {Backend::CUDA})` still returns CUDA source and launch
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

`CudaJitKernel::availability()` reports this case as unavailable, and the
CUDA tests then exit with 77, with a reason that names both versions. When
`cuDriverGetVersion` reports an older CUDA than `nvrtcVersion`, it compiles and
loads one empty kernel and reports unavailable only if the load returns
`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`. The versions alone cannot decide:
NVRTC 12.6 writes the PTX ISA of CUDA 12.5, so a 12.5 driver loads it.
A driver as new as NVRTC costs no probe.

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

To check a toolkit, run `cuda.smoke`, `execution.cuda`, `cuda.residency`
and `example.cuda_bench` with `INTELLECT_REQUIRE_CUDA_TESTS=ON`.
These cover runtime loading, context behavior and capture inputs; the CUDA
hardware suites cover numerics. A toolkit without a GPU can still run the
NVRTC-only compilation test. CI workflows are manually dispatched.

> **Local research SDK.** The development machine uses an ignored, project-local
> SDK built from pinned NVIDIA runtime 12.8.90 and NVRTC 12.8.93 wheels, with
> generated import libraries and a version sentinel. It is not a full toolkit
> install: do not put its path in shared CMake configuration.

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
auto kernel = CudaJitKernel::compile(rows, {Backend::CUDA}, options);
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

**Inputs and outputs.** With `reuse_device_buffers`, a run uploads a bound
tensor on its first use, after `bind_input` or `reset_inputs` changes it, and
when its `version` moved since its last upload; it uploads a borrowed span on
every run. Without it, every run uploads every input (see
[unchanged inputs](#unchanged-inputs)). Small uploads (up to 16 KiB each, 256 KiB total ring) and medium downloads
(32 KiB to 2 MiB) stage through reusable pinned host memory (`cuMemAllocHost`)
owned by the kernel or program, so small uploads stay asynchronous without
caller-lifetime waits and medium downloads avoid an extra pageable copy in the
driver. Small downloads (up to 32 KiB) drain pending work and use synchronous
`cuMemcpyDtoH` to avoid cross-engine stream wait latency; larger transfers
stream directly on upload and reuse a staging buffer on program download (or
copy directly on kernel download).
If a stream fails to drain, pinned staging is abandoned to the owning context's
destruction rather than freed while in flight. Shapes are fixed; a new shape
needs a new compile.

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

**Compile timeout.** `CudaJitOptions::compile_timeout`, or
`CompileOptions::cuda.compile_timeout`, stops an NVRTC compile that runs
longer and throws `std::runtime_error` naming the timeout. It is unset by
default, which means no limit, and needs NVRTC 12.8 or later. NVRTC checks the
time at points through its compile, so it stops late: with NVRTC 12.8 on a
Ryzen 7 7800X3D, a 200 ms limit stopped a 2,000-line kernel, which was still compiling after
590 s without one, after 1.5 s, and a 5 s limit after 10.3 s. The driver's
compile of the PTX to the GPU's code, when the module loads, has no such
check and no limit. The [schedule search](performance.md#search-checks-and-timing)
gives each CUDA trial its own `compile_timeout`.

### Device buffer reuse

Set `reuse_device_buffers` before compiling:

| | `true` (default) | `false` |
|---|---|---|
| Allocation | First nonempty run allocates input, scratch and output storage | Allocates and frees on every run |
| Held between runs | Until destruction, even while idle or after `reset_inputs()` | Nothing |
| Inputs uploaded | Tensors whose `version` moved since their last upload, and every span | All of them, every run |
| Memory per kernel | Inputs and output, `scratch_info().physical_bytes` of scratch, plus context and module overhead | Context and module overhead |

Each live kernel keeps its own storage. In both modes, every nonempty run
downloads the output, and scratch stays on the device between stages.

### Unchanged inputs

With `reuse_device_buffers`, a kernel uploads a bound tensor only when its
`version` moved since its last upload, or when `bind_input` or `reset_inputs`
changed what the input is bound to. Its writable `values()` moves the version,
and so does every other way intellect writes a tensor, such as an optimizer's
update. Once a run has uploaded a tensor, writing through a span that an
earlier `values()` call returned is not seen: call `values()` again before
such a write. A span bound with `bind_input`
has no version, so every run uploads it. An unchanged tensor costs no transfer,
no host copy and no comparison, as on Nerve and WebGPU. Kernels used to compare
each input with a host copy instead: a run over 1 GiB of float32 weights on an
RTX 5070 took 38.9 ms, of which the comparison took 35.9, and now takes the
3.0 ms of its kernels, with 1 GiB less host memory
([measurement](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-19-cuda-kernel-inputs.md)).

CUDA `jit()` functions, which also run `Optimizer::compile` steps and
[resident training](resident-training.md), follow the same rule for each
captured tensor, as Nerve and WebGPU programs do. The byte comparison this
rule replaced took most of a decoded token: without it, SmolLM2-1.7B with
float32 weights went from 243 to 13.6 ms per token on an RTX 5070, the time of
its kernels, and its peak host memory from 13.2 to 6.8 GiB
([measurement](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-18-captured-weights.md)).
A function uploads the inputs passed to a call on every call. Capture a large
tensor that stays the same between calls instead of passing it: passed, 268 MB
costs an 11 ms upload per call on an RTX 5070, and captured, nothing
([measurement](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-19-cuda-kernel-inputs.md)).
A function with
[`write_back`](api.md#updating-captured-tensors) downloads each new value into
its host tensor, and the next call uploads it again without checking its
version, because every call rewrites it. A `resident` function keeps those
tensors on the device and never uploads them during calls.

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
    auto x = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    auto shape_input = tensor({2, 3}, {0, 0, 0, 0, 0, 0});
    auto first = CudaJitKernel::compile(x * tensor(2.0f), {Backend::CUDA}, options);
    auto second = CudaJitKernel::compile(sum(shape_input, {1}), {Backend::CUDA}, options);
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
(`const unsigned short *__restrict__` for f16 and bf16, `const unsigned char
*__restrict__` for u8, u4, e2m1, e4m3 and e8m0) and never written during
a launch; scratch and output are plain `float *`, so scratch slot reuse stays
unrestricted. Callers launching source directly must also keep inputs disjoint
from writable storage.

There are no views, imported pointers, external streams or device-backed Tensors.
Shape specialization still uses a host tensor, like `shape_input` above, unless
the kernel is [hand-written](#hand-written-kernels).

Device buffers hold float32, so a kernel with a narrow input refuses
`run_device` with `std::invalid_argument` naming the input's storage; run it on
its host tensor, or `widen()` the tensor before compiling. Narrow device buffers
would hold nothing a run does not keep already: every kernel writes float32, and
a narrow tensor never changes, so with `reuse_device_buffers`, the
default, a run uploads it once and then [skips it](#unchanged-inputs).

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

## Hand-written kernels

`CudaJitKernel::compile_source` compiles CUDA source you wrote yourself and runs it
on the same path as a generated kernel: NVRTC with the
[PTX cache](benchmarks.md#ptx-cache), device buffers, timings, CUDA graphs
and the errors above. Describe the kernel with a `CudaSourceKernel`:

```cpp
#include "intellect.hpp"

const char *source = R"(
extern "C" __global__ void scaled_add(const float *x, const float *y, float *out) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 8) out[i] = 2.0f * x[i] + y[i];
})";
auto context = CudaContext::create();
CudaJitOptions options;
options.context = context;
auto kernel = CudaJitKernel::compile_source(
    {.source = source, .entry = "scaled_add", .inputs = {{8}, {8}}, .output = {8},
     .grid = 2, .block = 4},
    options);
auto x = context.allocate({8}), y = context.allocate({8}), out = context.allocate({8});
x.upload(std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8});
y.upload(std::vector<float>{10, 20, 30, 40, 50, 60, 70, 80});
CudaDeviceInput inputs[] = {{0, &x}, {1, &y}};
kernel.run_device(inputs, out); // 12 24 36 ... 96
```

[examples/basics/cuda_source.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/basics/cuda_source.cpp)
is the complete program. Run it with `intellect examples/basics/cuda_source.cpp`.
`NerveKernel::compile_source` runs the same description on
[Nerve](nerve.md#run-a-hand-written-kernel).

- **Entry.** `entry` names an `extern "C" __global__` function declared at
  global scope in `source`. It takes one `float *` or `const float *` per
  input, in the order of `inputs`, then the output's `float *`. Every buffer is
  contiguous float32. intellect appends a `static_assert` to the source that
  checks the parameters, so `generated().source` is `source` followed by that
  check. Input `i` is argument index `i` in `CudaDeviceInput` and `bind_input`,
  and the output is the last argument.
- **Launch.** Every run launches `entry<<<grid, block, shared_bytes>>>` once,
  with a one-dimensional grid and block. `shared_bytes` is dynamic shared
  memory. intellect does not compare `grid * block` with the output size, so
  the kernel must bound its own indices.
- **Source.** NVRTC compiles it with the flags generated kernels use:
  `--std=c++11 --fmad=false --ftz=false --prec-div=true` for the device's
  compute target. Write constants into the source; the kernel takes no other
  arguments.
- **Host runs.** Inputs have no host Tensor. `run()` and `run_into()` throw
  `std::invalid_argument` until you `bind_input` every input, and again after
  `reset_inputs()`.
- **Not checked.** intellect does not parse the source, so it cannot prove what
  the kernel reads or writes. `scratch_info().verified_access` is false,
  and `reuse_scratch` changes nothing. Fill the
  output with NaN before a run you check, as the example does, so a skipped
  element fails the check.

`compile_source` throws `std::invalid_argument` before any CUDA work, even in a
build without CUDA, when the description has:

- an empty `source` or one holding a NUL character, or an `entry` that is not
  a valid kernel name or that `source` never names as a whole word outside
  comments and string literals;
- an input or output dimension below 1, or more than `INT_MAX` elements;
- a `grid` outside 1 to 2147483647, a `block` outside 1 to 1024, or more than
  49152 `shared_bytes`.

An NVRTC error throws `std::runtime_error` with NVRTC's log. That includes an
`entry` that does not take exactly one float pointer per input plus the
output: the log reads `static assertion failed with "scaled_add must take 3
float pointers: one per input, then the output"`. After NVRTC compiles the
source, `compile_source` throws `std::invalid_argument` when the module defines
no `extern "C"` function named `entry` (a C++ name is mangled), and when the
launch exceeds the device's or the compiled function's limits, for example a
block larger than `__launch_bounds__` allows. None of these poison the context.

That parameter check is the `static_assert` that `compile_source` appends. A
`GeneratedKernel` you assemble yourself, with no plan and source of your own,
has no such check: `CudaJitKernel::compile` trusts its launches to match the
entry's parameters. An entry that takes only `float *out` for two inputs and
an output compiles and runs, and its writes to `out` land in the first input.
`NerveKernel::compile` reads the compiled entry's parameters and refuses the
mismatch. Pass hand-written source through `compile_source` instead.

## Hand-written operations

`cuda_op(op, inputs, output_shape)` puts a CUDA function you wrote yourself
into a graph. Its inputs are other tensors' values and its output feeds
ordinary operations, so it runs wherever a CUDA graph does: `Kernel::compile`,
[`jit()`](api.md#function-jit) programs, training steps, CUDA graph replay and
[Nerve](nerve.md#run-a-kernel). `intellect emit` and `inspect` show its stage.
A `CudaOp` describes the function:

```cpp
#include "intellect.hpp"

const char *source = R"(
__device__ void scaled_add(const float *x, const float *y, float *out) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 8) out[i] = __fadd_rn(__fmul_rn(2.0f, x[i]), y[i]);
})";
auto x = tensor({8}, {1, 2, 3, 4, 5, 6, 7, 8});
auto y = tensor({8}, {10, 20, 30, 40, 50, 60, 70, 80});
auto z = cuda_op({.source = source, .entry = "scaled_add", .grid = 2, .block = 4},
                 {exp(x), y}, {8});
auto kernel = Kernel::compile(z + tensor(1.0f), Device::cuda());
```

[examples/basics/cuda_op.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/basics/cuda_op.cpp)
is the complete program. Run it with `intellect examples/basics/cuda_op.cpp`.

- **Function.** `entry` names a `__device__` function in `source`, not a
  `__global__` kernel. It takes one `const float *` per input, in the order of
  `inputs`, then the `float *` output, which it writes in full. Each buffer is
  contiguous float32 in row-major order. The generated stage converts the
  function's address to exactly that type, so any other signature, a default
  argument included, is an NVRTC error (`std::runtime_error` with its log).
- **Launch.** Each evaluation launches the function once, in a stage of its
  own: `grid` blocks of `block` threads with `shared_bytes` of dynamic shared
  memory (`extern __shared__`). intellect never fuses it with another
  operation. The function bounds its own indices.
- **Source.** The module holds each distinct source once, inside a namespace of
  its own, so two operations may give their functions one name and a source
  cannot `#include` headers. Sources still share one preprocessor and one
  `extern "C"` name space: `#undef` the macros a source defines, and give its
  functions C++ linkage. A program, such as a `jit()` function's or a training
  step's, compiles each stage that holds a hand-written operation into a module
  of its own and the other stages into one. A generated `__global__` stage calls the function
  with the operation's own buffers and no others. A comment above that stage
  and its `__launch_bounds__` spell out the grid, block and shared bytes, so the
  [PTX cache](benchmarks.md#ptx-cache) and the
  [schedule search's](performance.md#cached-selections) cache keys cover them.
  NVRTC compiles it with the flags of the hand-written kernels above.
- **Inputs.** Each input holds at least one element. A computed input is stored
  before the operation runs. A constant such as `tensor(2.0f)` has no buffer;
  pass a one-element tensor instead. An f16 or bf16 input must be `widen()`ed
  first. `generate()` refuses both after optimization, naming the operation and
  the input, so it also catches constants that fold together and an f16 input
  behind a `reshape` to its own shape.
- **Backends.** Only CUDA and Nerve run it. `generate()` for C, LLVM, assembly
  or WGSL, and a program on the CPU or WebGPU, throws
  `std::invalid_argument("cuda_op <entry> needs the CUDA backend; <backend>
  cannot run hand-written CUDA source")`. The C, LLVM and x86 renderers given a
  program linearized for CUDA refuse its stage too, with
  `std::invalid_argument("<renderer>: stage <k> runs hand-written CUDA source")`.
- **What intellect assumes.** It cannot see what the function reads or writes,
  so it trusts the description and keeps every optimization that depends on it
  safe:
    - [Scratch sharing](#scratch-sharing-versus-allocation-retention) stays on.
      The operation's output never shares memory with a buffer it reads,
      because that buffer's last read is the operation itself.
    - The [schedule search](performance.md#schedule-search) has no move for its
      stage, and a plan that gives it another schedule is invalid.
- **Gradients.** `cuda_op(op, inputs, output_shape, gradient)` takes the
  operation's gradient as a function of its inputs, its output and the
  gradient of its output, returning one tensor per input, each of that input's
  shape, or `nullptr` for an input that gets none. It may build them from
  ordinary operations or from further hand-written ones, and must not capture
  the output, which it is passed. Without a gradient, `gradients()` throws
  `std::invalid_argument("gradients: cuda_op <entry> has no gradient; pass one
  to cuda_op() to differentiate through it")` when a parameter lies below the
  operation, and is unaffected otherwise. A gradient that returns another count
  or a tensor of another shape throws `std::invalid_argument`.

```cpp
auto w = tensor({8}, std::vector<float>(8, 0.5f));
auto z = cuda_op({.source = source, .entry = "scaled_add", .grid = 2, .block = 4},
                 {w, y}, {8},
                 [](const TensorList &in, const TensorPtr &, const TensorPtr &g) -> TensorList {
                   return {g * tensor(2.0f), g};
                 });
nn::SGD sgd({w}, 0.01f);
auto step = sgd.compile(sum(z * z), Device::cuda());
```

`cuda_op()` throws `std::invalid_argument` before any CUDA work, even in a build
without CUDA, for a launch description that `compile_source` would reject, with
the message starting `cuda_op: `, and for a null input, an input with no
elements or an output dimension below 1. An output of more than `INT_MAX`
elements throws `std::overflow_error`.

## Scratch sharing versus allocation retention

Two independent options. Neither changes schedules or arithmetic.

| Option | Default | Effect |
|---|---|---|
| `reuse_device_buffers` | `true` | Keeps private allocations across calls: inputs, scratch and output for host calls; only private scratch for resident calls. Host calls also [skip unchanged inputs](#unchanged-inputs). Caller-owned buffers are unaffected. |
| `reuse_scratch` | `true` | Lets scratch bindings within one kernel share physical slots when their lifetimes don't overlap. Inputs and the output never share; kernels never share pools. |

On an RTX 3060 Ti and an RTX 5070 alike, sharing cuts the example
transformer's 43-launch logits kernel from 1.76 to 0.31 MiB of scratch at width
128 and from 13.5 to 1.25 MiB at width 256 with 4 layers. The smaller kernel
runs about 9% faster on the RTX 3060 Ti and as fast as before on the RTX 5070
([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-cuda-scratch-reuse.md)).
A program's stages, such as a `jit()` function's or a training step's, are
one-stage kernels with no scratch, so programs never verify or share.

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

All fields exclude inputs, output and dynamic shared memory. Without sharing,
nothing is verified and slots stay distinct. A verified empty program may report true with zero
bytes and slots.

## CUDA graph replay

Enabled automatically for multi-launch kernels and programs when
`CudaJitOptions::graphs` (or `options.cuda.graphs` for `Kernel::compile` and
`jit()`) is unset, `reuse_device_buffers` is `true`, and `stage_timing` is
`false`:

```cpp
CompileOptions options{Device::cuda(0)};
auto kernel = Kernel::compile(nn::log_softmax(x), options);
kernel.run();                   // captures the stage launches, then replays them
kernel.run();                   // replays without capturing
kernel.cuda().graphs().replays; // 2
```

`graphs` is a `std::optional<bool>`:

| `graphs` | Behavior |
|---|---|
| Unset (default) | Captures and replays when the kernel or program has more than one launch, `reuse_device_buffers` is `true`, and `stage_timing` is `false`. Single-launch kernels, `reuse_device_buffers = false`, `stage_timing = true`, and `run_batched_into` stay on direct launches without error. |
| `true` | Forces graph capture and replay even for one launch or `reuse_device_buffers = false`. Rejected together with `stage_timing = true` or `run_batched_into`. |
| `false` | Always uses direct `cuLaunchKernel` launches. |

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
  `updates` (captures applied in place) and `replays`. All stay zero when graphs
  are inactive.
- **Failures and timing.** A failed capture leaves no graph, so the next run
  tries again. When GPU timing is enabled, `timings().execution_ms` measures
  only the replay.

Graphs remove per-launch CPU overhead, not the stages themselves or the host
transfers of `run`/`run_into`. They help most for small multi-stage programs on
resident buffers.
[examples/basics/function_jit.cpp](https://github.com/KrispWaffle/intellect/blob/main/examples/basics/function_jit.cpp)
compares both on a 10-stage layer norm and log-softmax.

## GPU timing

CUDA timing events (`cuEventRecord`, `cuEventSynchronize`, and
`cuEventElapsedTime`) are skipped by default so steady-state runs pay no event
overhead and `timings().execution_ms` stays `0`. Untimed `ProgramExecutor`
runs submit launches asynchronously on their stream and synchronize on download
or explicit `sync()`. `CudaJitKernel::run_device()` still synchronizes its
stream before returning.

GPU event timing activates when any of these is enabled:

- `CudaJitOptions::timing = true` (or `options.cuda.timing = true`), which
  populates `timings().execution_ms` for the whole launch sequence.
- `CudaJitOptions::stage_timing = true` (or `options.cuda.stage_timing = true`),
  which also records an event after each launch into `timings().stage_ms`.
- Visualization tracing (`viz::enabled()`) or `intellect profile`.

## Per-stage timing

Set `CudaJitOptions::stage_timing = true`, or `options.cuda.stage_timing = true`
for `Kernel::compile`, to record an event after each launch:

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
- Stage timing needs direct launches. When `graphs` is unset, `stage_timing`
  falls back cleanly to direct launches; `Kernel::compile` and `jit()` reject
  `stage_timing = true` together with explicit `graphs = true`. Runs without
  launches leave `stage_ms` empty.
- A timed Program's stages appear as `stage` rows in
  [`intellect profile`](cli.md#profiling-normal-execution), each the sum of its
  launches' entries. A standalone kernel's launch times stay in `stage_ms`.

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
A `GeneratedKernel` without a `plan` may name its entries freely, leave input
Tensors null, and launch a stage with the default schedule at any nonzero grid
and block. [Hand-written kernels](#hand-written-kernels) are built this way.

A validated program with no outputs and no launches skips NVRTC, context
creation and device resources at compile. `run_into` still validates the output
span and active inputs, then returns with zero timings. Nonempty outputs always
need a launch plan.

### Schedules

`GenerateOptions::schedule` selects how stages are built:

| Mode | CUDA stages | Same bits as `Baseline` |
|---|---|---|
| `Baseline` | All scalar: one output per thread, with reduction and matmul inner loops in row-major order. A reduction evaluates an eligible elementwise input in its loop ([reduction prologues](performance.md#reduction-prologues)). A scatter, including a gather's table gradient, on a tall table of narrow rows along any axis runs a thread per column of a group of rows that walks the id positions ([CUDA walks](performance.md#cuda-walks)); another with rows of 8 or more elements (or narrower rows with enough ids) runs warps over table row chunks ([CUDA scatters](performance.md#cuda-scatters)). Both keep the same bits. | — |
| `Default` (default) | Fuses [matmul epilogues](performance.md#matmul-epilogues) such as `relu(matmul + bias)` into the matmul's stage, fuses same-shape elementwise chains after reductions ([reduction epilogues](performance.md#reduction-epilogues)), and runs per-row reductions over the last axis together with their consumers in one block per row ([row groups](performance.md#cuda-row-groups)). Each stage then takes the CUDA transformations of [the default recipe](performance.md#the-default-recipe): a strict shared-memory [tile](performance.md#strict-tiled-matmul) for a matmul its size rules pick, the [reduction tile](#explicit-reduction-plans), a [tree](#tree-reductions) or 32-thread blocks for a reduction by [launch selection](performance.md#cuda-reduction-launch-selection), and an [output block](performance.md#cuda-output-blocks) of several outputs per thread for a large sum of products over other axes than the trailing ones, such as a convolution. | Except sums and means: a tree and a row group add their terms in another order. Min, max, matmuls, elementwise operations, random draws, gathers and scatters keep `Baseline`'s bits, and repeated calls agree bit for bit. |

Reduction epilogues run row operations such as `sqrt(mean + eps)` and `log(sum)`
once per row before broadcasting. A row group (`ScheduleKind::CudaTreeRow`)
runs layer normalization or softmax in one launch: each row's block folds its
sums, means, minima and maxima across its threads as a
[tree reduction](#tree-reductions) does, so its min/max match `Baseline` bit
for bit and its sums and means round differently. Tiles accumulate each output
in ascending K, so they match scalar results bit for
bit. Explicit tile plans also accept batched and broadcast matmuls with rank
>= 2 operands, positive K and a nonempty output of at least 2 rows and 2
columns; `Default` selects them by the
[recipe's matmul rules](performance.md#the-default-recipe). A tile reads a transposed or reshaped
operand in place from its source buffer, which the stage's `read_buffers`
name; a tile of a transposed right operand keeps the thread's column
innermost in shared memory so that neighboring threads read neighboring
elements.

A `Default` sum or mean that is neither a tree nor in the reduction tile
keeps the scalar code and order, in 32-thread blocks, the transformation
`Local(0, 32)`, or in 256-thread blocks.
[Launch selection](performance.md#cuda-reduction-launch-selection) has the
rule and its measurements.

Under `Default`, while no partial sum overflows, the sum of a tree or a row
group differs from `Baseline`'s sequential sum by at most `2 n u sum|x|` for n
terms, with u = 2^-24. That is
small against the terms' magnitudes but can be many ulps of the result when
terms cancel or n is large; see the
[mode contract](performance.md#graph-optimization-versus-schedules). Use
`Baseline` where the sequential order's bits matter. To find a faster plan
than a mode's on the GPU at hand, run the
[schedule search](performance.md#schedule-search): `search_schedule` for one
kernel, or [`BEAM=N`](performance.md#searching-every-compile) to search every
compile.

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
dynamic shapes or other dtypes, apart from narrow inputs.

### Narrow inputs

An [f16 or bf16 input](operations.md#narrow-inputs) is a
`const unsigned short *__restrict__` parameter, and a u8, u4, e2m1, e4m3 or
e8m0 input a `const unsigned char *__restrict__` one, and every read of it
widens the element exactly to float32: an IR load, a shared tile fill (so
shared memory holds float32), a [row group](performance.md#cuda-row-groups)
and a scatter. The source defines `intellect_bf16`, `intellect_f16`,
`intellect_e2m1`, `intellect_e4m3` or `intellect_e8m0` for this only when an
input needs it, so a float32 kernel's source, and its NVRTC cache entry, do not
change. bf16 widens with a shift. f16 widens with integer operations and one
`__fmul_rn` by 2^112, as generated C does, not PTX `cvt.f32.f16`: on an
RTX 5070 that instruction returned `0x7fffffff` for all 2,046 f16 NaN
patterns, dropping their sign and payload. A u8 element converts from its
byte, and a u4 element from its byte shifted and masked. e2m1, e4m3 and e8m0
widen as generated C does, from the byte, or for e2m1 the byte shifted and
masked.

A run uploads the input's bytes. Such a tensor is immutable and its
`version` stays 0, so with `reuse_device_buffers` it
[uploads once](#unchanged-inputs) per binding. `bind_input` takes a Tensor of the same
storage type, not a float span, and `run_device` refuses the kernel. In a
program, such as a `jit()` function's, the input's value takes its bytes, 2 an
element for f16 and bf16; a float32 download of it is refused, and a function that returns it
gets a copy stage that widens it. The
[schedule search](performance.md#schedule-search) runs such a kernel's plans on
its host inputs.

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
  Multiplying by another constant's rounded reciprocal is not done: among the
  timed stages of the examples and the benchmark suite, the one class it
  changes (SmolLM2's 960-wide RMS norm) ran at most 2.4% faster on an RTX 5070
  or an RTX 3060 Ti, and GPT-2 decoding and the suite's attention under 1%
  ([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-26-fp-leftovers.md)).
- Division by a computed value is `__fdiv_rn`. A multiply by `__frcp_rn` of
  the divisor is not always the quotient: for `a = b = 2^-149` the reciprocal
  overflows and `a * (1 / b)` is infinite where `a / b` is 1. Rendering every
  division by a computed value as `__fdividef` and every constant division as
  a multiply made
  SmolLM2 decoding only 1.3% (RTX 5070) and 1.3% to 2.0% (RTX 3060 Ti) faster
  ([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-26-fp-leftovers.md)).
- Empty sum is positive zero, empty mean is NaN, and empty min/max is an error.
- Min/max propagate NaNs and pick the right operand on signed-zero ties. Plain
  `fmaxf`/`fminf`, which drop a NaN, made single stages of the examples and
  the benchmark suite more than 5% faster on both GPUs, some to under half
  their time, but the stages they change are a few percent of a step: in the
  stage-timed programs they saved at most 0.08% of each program's recorded
  stage time on an RTX 5070 and 0.45% on an RTX 3060 Ti, so min/max keep their
  NaN and tie rules
  ([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-26-fp-leftovers.md)).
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
their operands instead of memory past them. [Performance](performance.md#padded-axes) has the model. The runtime
requires the plan and checks the launch against the stage's nest.

## Tree reductions

A reduction whose schedule has
[`Group` transformations](performance.md#groups) reduces each output with one
thread per partial, its lanes: 32, or 64 to 1024 as a second group of 2 to 32
warps. `tree_reduction_schedule(threads, blocks)` writes the groups. A
reduction of 2 or more terms is legal in any layout, including nonadjacent
axes. A reduction of one term takes no tree.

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

`Default` selects a tree for sums, means, minima and maxima alike by the
CUDA reduction rules of [the default recipe](performance.md#the-default-recipe),
so its sums and means reassociate.
[Launch selection](performance.md#cuda-reduction-launch-selection) has the
rule, the lanes and blocks it picks, and their measurements.

The runtime requires the plan and checks its geometry: with P outputs per
block, `ceil(output_numel / P) * B` blocks of `P * lanes` threads, with no
dynamic shared memory.

## Timings and finite benchmark

[`example_cuda_bench`](benchmarks.md#cuda-schedules-and-buffer-reuse) times
this guide's modes and schedules, with NVRTC, module load, allocation, upload,
GPU-event execution, download and whole-call times in separate columns.
[`example_cuda_residency_bench`](benchmarks.md#resident-cuda-benchmark)
compares host and device calls with identical plans, values and a shared
context. Its zero resident transfer timings do not prove copies are absent;
runtime tests count actual driver transfers. Run GPU benchmarks serially with
no other GPU work.

[Documentation home](index.md)
