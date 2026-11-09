# intellect

intellect is a small tensor compiler in C++20. It supports elementwise math,
broadcasting, matrix multiplication, reductions, argmax, argmin and cumsum,
activations, softmax and logsumexp, 2D convolution and pooling, reshapes,
transposes, slices, padding, concatenation, gathers (embedding lookups),
scatters and random numbers drawn inside the kernel, with reverse-mode
gradients, modules, optimizers and PyTorch-compatible checkpoints for training.
Run expressions as native code or optional CUDA, or generate C, LLVM IR, x86-64
assembly, or CUDA source.

Inputs are contiguous float32 arrays with shapes fixed when you build the expression.
Dynamic shapes, arbitrary strides, and multi-output kernels are not supported.

**[Documentation](https://intellect-docs-eight.vercel.app/)** · [Quickstart](docs/getting-started.md) ·
[Preview and edit the docs](docs/documentation.md)

The documentation site uses Zensical, with search, topic navigation, and a table
of contents on each page. The Markdown sources remain readable here on GitHub.

## Run a C++ program

Build the CLI once, then use it to compile and run your programs:

```sh
cmake --preset release -DBUILD_TESTING=OFF
cmake --build --preset release --target intellect --parallel
./build/release/intellect examples/simple.cpp
# Output: 11 22 33
```

With Visual Studio, the executable is `build/release/Release/intellect.exe`.
Add its directory to PATH to use `intellect program.cpp` from any directory.
C++ file execution needs the C++ compiler the build was configured with. The CLI
compiles against the headers, libraries, and generated `intellect.toml` of its
build directory, or of an installed copy made with `cmake --install`. Unchanged
programs reuse their cached executable.

Use `intellect profile program.cpp --viz` to inspect actual execution, and
`intellect list devices` to discover execution choices. A saved viewer can be
inspected later with `intellect list trace capture.html` without running the
program again. See the [CLI guide](docs/cli.md).

## Embed in your project

You need CMake 3.21+ and a C++20 compiler. To run kernels with the native JIT,
you also need GCC or Clang, even if you build your application with MSVC.
CMake searches PATH and standard Windows LLVM installations automatically.
Generating source alone does not need a runtime compiler or LLVM libraries.

Place this repository at `external/intellect` in your project. Add this to
your `CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.21)
project(my_app LANGUAGES CXX)

set(BUILD_TESTING OFF CACHE BOOL "Build tests")
set(INTELLECT_BUILD_EXAMPLES OFF CACHE BOOL "Build intellect examples")
add_subdirectory(external/intellect)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE intellect::intellect)
```

Linking `intellect::intellect` sets the include path and enables C++20. The options
above disable tests and examples. `BUILD_TESTING` applies to the whole project.

## Run your first kernel

This example compiles and runs a tensor expression on the CPU. Save it as
`main.cpp` next to the `CMakeLists.txt` above:

```cpp
#include "intellect.hpp"
#include <iostream>

int main() {
    auto x = tensor({3}, {1.0f, 2.0f, 3.0f});
    auto w = tensor({3}, {2.0f, 2.0f, 2.0f});
    auto bias = tensor({3}, {1.0f, 1.0f, 1.0f});

    auto kernel = Kernel::compile(x * w + bias, Device::cpu());
    for (float value : kernel.run()) {
        std::cout << value << ' ';
    }
    std::cout << '\n';
}
```

Build and run from your project directory:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
./build/my_app
# Output: 3 5 7
```

For Visual Studio builds, run `./build/Release/my_app.exe` instead.
For other Windows builds, use `./build/my_app.exe`.

C kernels, the CPU default, split large stages across the CPUs the process may
use. Results match a single-threaded run bit for bit, apart from NaN payload
bits. LLVM and assembly kernels run on the calling thread. Call
`set_cpu_threads(n)` to change the count; see [CPU threads](docs/api.md#cpu-threads).

`compile()` compiles the expression once. Each `run()` call reuses that code
and returns a new output vector, reading the current input values. Changing
shapes requires recompiling. Besides `tensor(shape, values)`, `zeros`, `ones`,
`full`, `arange` and `eye` build inputs; see
[creating tensors](docs/api.md#creating-tensors). To set the compiler path:

```cpp
CompileOptions options{Device::cpu()};
options.native.compiler = "/path/to/gcc"; // A single executable path.
auto kernel = Kernel::compile(x * w + bias, options);
```

The JIT creates temporary files under `.intellect-jit` in the current directory
and cleans them up when the kernel is destroyed. Set `options.native.work_root`
to use another writable directory. See the [execution reference](docs/api.md#execution)
for input rebinding, output reuse, and compiler options.

## Run a matmul on the GPU

The same API runs larger expressions on CUDA. This one multiplies two matrices,
adds a broadcast bias, and asks for the optimized schedule:

```cpp
#include "intellect.hpp"
#include <iostream>

int main() {
    auto x = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    auto w = tensor({3, 2}, {1, 0, 0, 1, 1, 1});
    auto bias = tensor({2}, {0.5f, -0.5f});

    CompileOptions options{Device::cuda(0)};
    options.graph = GraphCompileOptions{};
    options.graph->schedule = ScheduleMode::Default;

    auto kernel = Kernel::compile(matmul(x, w) + bias, options);
    for (float value : kernel.run())
        std::cout << value << ' ';
    std::cout << '\n'; // 4.5 4.5 10.5 10.5
}
```

This needs a CUDA-enabled build (automatically detected, or required with
`-DINTELLECT_ENABLE_CUDA=ON`); see
[Optional CUDA execution](#optional-cuda-execution). `Device::cuda(0)` requests
CUDA explicitly: there is no automatic GPU selection or silent fallback. Pass
`Device::cpu()` instead to run the same expression natively.

`ScheduleMode::Default` computes same-shape reduction epilogues once per output
and selects [CPU matmul blocks](docs/performance.md#cpu-matmul-selection) using
separate C and LLVM shape rules. Qualifying CPU blocks take priority over bias
fusion and leave the add separate. Smaller or ineligible matmuls retain eligible
bias fusion. On CUDA, `Default` fuses eligible bias adds, tiles large 2D matmuls
and those of at least 32x32 outputs that read a transposed operand in place, runs
[row groups](docs/performance.md#cuda-row-groups) such as layer normalization
and softmax in one launch, gives min/max reductions parallel tree kernels, uses
32-thread blocks for strict sums and means with few outputs on any axis, and sums
a nonempty one-output strict sum or mean such as a loss in one block whose other
threads load or compute the terms while thread 0 adds them in order.
Results are bit-identical to the default `ScheduleMode::Baseline`.
`ScheduleMode::Fast` adds CUDA tree sums and means, row groups included, which
reassociate additions: results are deterministic but round differently from
`Baseline`. [schedule.cpp](examples/schedule.cpp) times both on
a 4096x4096 matmul.

For explicit LLVM or assembly execution, use `CompileOptions` with
`options.backend = Backend::LLVM` or `Backend::ASM`. Native compiler settings go
in `options.native`. C, `ScheduleMode::Baseline`, strict float32 behavior, and
disabled CUDA tuning remain the defaults. Source-only `generate()` is separate
and needs no runtime compiler, CUDA toolkit, or GPU.

[examples/execution.cpp](examples/execution.cpp) compiles once, rebinds inputs,
and reuses output storage on either device. Build target `example_execution`,
then run `examples/execution` from the build directory; without options it uses
CUDA when available and the CPU otherwise. Add `--backend llvm`,
`--backend asm`, or `--cuda --device 0`; LLVM needs clang. Use
`--compiler FILE --work-root DIR` for native compiler/artifact settings, and
`--require` with `--cuda` to make missing CUDA prerequisites an error rather than
an optional skip. See the [execution reference](docs/api.md#execution).

## Train a model

`gradients()` differentiates an expression, and `frontend/nn.hpp` adds seeded
generators, initializers, losses, optimizers, a shuffling batch iterator
(`nn::Batches`) and `nn::gradcheck` on top. `frontend/module.hpp` adds modules such as
`nn::Linear`, `nn::Conv2d`, `nn::Embedding`, `nn::LayerNorm`, `nn::RMSNorm`, `nn::Dropout`,
`nn::MultiheadAttention` and `nn::Sequential`, which collect their parameters
like `torch.nn.Module` and switch dropout off with `eval()`. Dropout draws its
masks inside the compiled kernels, so a training step refills one seed value
instead of a mask. This trains a two-layer MLP like the one in
[mnist.cpp](examples/mnist.cpp), on one random batch:

```cpp
#include "intellect.hpp"
#include <cstdio>

int main() {
    nn::Sequential model{std::make_shared<nn::Linear>(784, 128), relu,
                         std::make_shared<nn::Linear>(128, 10)};
    auto x = nn::rand({4, 1, 28, 28});
    auto y = tensor({4}, {2, 4, 3, 7});
    auto logits = model.forward(flatten(x, 1));

    nn::Adam optim(model.parameters(), 0.001f);
    auto step = optim.compile(nn::sparse_categorical_crossentropy(logits, y));
    for (int i = 0; i < 10; i++)
        std::printf("%d %f\n", i, step()); // the loss falls from about 2.5
    nn::save(model.state_dict(), "mlp.safetensors");
}
```

`compile()` builds every kernel once. Each `step()` reads the current inputs,
updates the model's parameters in place and returns the loss from before the
update. To train on new data, write the next batch into `x->values()` and
`y->values()`. `nn::save` writes a safetensors file that
`torch.nn.Sequential(Linear(784, 128), ReLU(), Linear(128, 10))` loads with
`load_state_dict(safetensors.torch.load_file(...))`, and optimizer state saves
the same way (see [modules and checkpoints](docs/api.md#modules)).
See [gradients and training](docs/api.md#gradients-and-training) for the rules
and costs, and [operations](docs/operations.md#math-and-comparisons) for `exp`,
`log`, `tanh`, `erf`, `pow`, `sin`, `cos`, `abs`, `clamp` and the shape
operations. The assembly backend cannot run `exp`, `log`, `tanh`, `erf`, `pow`,
`sin` or `cos`, or the softmax and activation functions built on them, so train
with C, LLVM or CUDA.

Use `detach(x)` or `x->detach()` to keep forward values while stopping gradients
through that expression. `nn::log_softmax` detaches its stabilizing max, keeping
the forward result bit-identical while making the max-path gradient exactly 0
and removing its tie-mask reduction and division from backward computation.
`nn::softmax` and `nn::logsumexp` shift the same way and match PyTorch on rows
of infinities and NaN; see [softmax and logsumexp](docs/operations.md#softmax-and-logsumexp).
`nn::sigmoid` cannot overflow for finite inputs. `nn::sigmoid`, `nn::silu`,
`nn::gelu`, `nn::gelu_tanh` and `nn::leaky_relu` follow PyTorch on infinities
and NaN, and the `silu`, `gelu` and `gelu_tanh` gradients turn NaN at extreme
finite inputs; see [activations](docs/operations.md#activations).
`nn::conv2d`, `nn::max_pool2d` and `nn::avg_pool2d` take NCHW input and follow
PyTorch's arguments, output sizes and max-pool tie rule; see
[convolution and pooling](docs/operations.md#convolution-and-pooling).

## JIT a function

`jit()` traces a function once per input-shape signature and replays the
compiled plan on later calls, like `jax.jit` or tinygrad's `TinyJit`:

```cpp
auto w = nn::kaiming_uniform({16, 4});
FunctionOptions options{Device::cuda(0)};
options.compile.cuda.graphs = true; // replay each call's launches as one CUDA graph
auto forward = jit([&](const TensorList &in) -> TensorList {
    return {nn::log_softmax(matmul(in.at(0), w))};
}, options);

auto probs = forward({nn::rand({8, 16})}); // traces and compiles
probs = forward({nn::rand({8, 16})});      // replays: no tracing or compiling
forward({nn::rand({32, 16})});             // a new shape compiles another plan
```

Parameters the function closes over, like `w`, are read on every call.
Values the function computes on the host are frozen at trace time. On CUDA,
each signature runs as one program, so work shared by several outputs runs
once per call. See
[function JIT](docs/api.md#function-jit) and [CUDA graph replay](docs/cuda.md#cuda-graph-replay).

## Generate source

`generate()` returns source code without invoking a compiler. Using the tensors
from your first kernel:

```cpp
GenerateOptions options;
options.backend = genType::C; // Also genType::LLVM, genType::ASM or genType::CUDA.
options.kernel_name = "forward_pass";

auto generated = generate(x * w + bias, options);
std::cout << generated.source;
```

`generated.bindings` lists the function's arguments in call order: inputs,
any scratch buffers, then output. If you call the generated function yourself,
allocate scratch and output buffers using those bindings. See the
[buffer allocation rules](docs/api.md#source-generation) and
[complete C program example](examples/emit_program.cpp).

## Visualize compilation

Run any program with `VIZ=1` to see how its kernels were built, like tinygrad's
viewer. At exit it serves a page on `http://127.0.0.1:8000/` and opens your
browser. The page steps through each kernel's tensor graph, lowered IR, every
optimization rewrite, stage plan, linearized program and generated source, with
a profiler timeline of compiles and runs:

```sh
VIZ=1 ./build/debug/examples/spiral
# viz: serving 26 kernels and 24080 events at http://127.0.0.1:8000/ (Ctrl+C to stop)

intellect examples/program_kernel.cpp --viz
```

Click **Download** to save the viewer and trace for later, or press Ctrl+C to
stop the server. Set `VIZ_PATH=out.html` to write the page to a file
instead. `viz::enable()`, `viz::Scope`, `viz::serve()` and `viz::save()` do the
same from code. See [visualizing compilation](docs/viz.md).

## Try the included examples

The CLI runs any example from its source file:

```sh
intellect list devices
intellect run matmul
intellect examples/basic.cpp
intellect examples/user_kernel.cpp
intellect emit examples/program_kernel.cpp
intellect bench --samples 30 examples/program_kernel.cpp
intellect inspect examples/program_kernel.cpp
intellect emit --kernel 1 examples/program_kernel.cpp
intellect profile examples/program_kernel.cpp
intellect profile examples/program_kernel.cpp --viz
intellect doctor
intellect --emit cuda emit examples/user_kernel.cpp
```

Use the executable in your build directory, or add it to PATH. C++ file
execution uses the build-generated `intellect.toml`. The benchmark workers are
separate programs under `build/<preset>/examples`; see [Benchmarks](docs/benchmarks.md).
The [CLI guide](docs/cli.md#run-programs) describes kernel files,
argument forwarding, caching, and current limits.
`inspect` lists compiled kernels for selection with `--kernel`. `profile` times
normal calls without replaying them, including resident training; with `--viz`
it opens the viewer's profiler timeline, with a Hotspots view ranking kernels
by time. Reports name the source line that compiled each kernel, such as
`train.cpp:12`. `doctor`
checks the recorded local setup without compiling a probe.
Inspection, profiling, and kernel benchmarks show readable tables in a terminal
and CSV when piped. Use `--format table` or `--format csv` before the target to choose.
The [experiment report](docs/experiments/todo22.md) records design choices,
verification, measurements, and remaining work.

Run these commands from this repository's root:

```sh
cmake --preset debug -DBUILD_TESTING=OFF
cmake --build --preset debug --parallel
./build/debug/intellect run --work-root build/jit-work matmul
# Output: 22 28 49 64
```

With Visual Studio, use `./build/debug/Debug/intellect.exe`.
With other Windows generators, add `.exe`. Use `intellect emit matmul` to print
generated C instead. The examples also build by default and require a C compiler.
Examples that are not about CUDA run on the GPU when CUDA is available and on
the CPU otherwise, so they need no edits for your machine.

- [simple.cpp](examples/simple.cpp): add two tensors and print `11 22 33`. On
  the CPU, requires a GCC-compatible compiler on PATH or configured in CMake.
- [basic.cpp](examples/basic.cpp): generate C and inspect argument bindings.
- [basic_jit.cpp](examples/basic_jit.cpp): compile elementwise multiplication
  once, then run it twice. Prints `10 40 90` on each run.
- [jit.cpp](examples/jit.cpp): combine matmul, broadcast bias, and row reduction;
  reuse the kernel and replace its inputs.
- [backends.cpp](examples/backends.cpp): emit C, LLVM IR, assembly, and CUDA.
- [linear_regression.cpp](examples/linear_regression.cpp): train a linear
  regression model with `nn::SGD` and check that it recovers the true weights.
- [spiral.cpp](examples/spiral.cpp): classify a three-armed spiral. Softmax
  regression with SGD stalls near 50% while an MLP with Adam reaches 99%; both
  decision regions are drawn in the terminal. Needs no data.
- [mnist.cpp](examples/mnist.cpp): train an MLP on MNIST with Adam. Pass a
  directory with the uncompressed IDX files to train one epoch and report test
  accuracy (about 95%, around 20 seconds on a laptop). With no arguments it
  trains on a random batch.
- [ir.cpp](examples/ir.cpp): print the internal graph and linearized IR before
  and after optimization for matmul, broadcast bias, and row reduction.
- [viz.cpp](examples/viz.cpp): record rewrites, a tiled CUDA schedule, assembly
  and a few training steps, then serve the viewer (or write it with `viz out.html`).
- [transformer.cpp](examples/transformer.cpp): train a small character-level
  transformer, built from `nn::Embedding`, `nn::LayerNorm`,
  `nn::MultiheadAttention` and `nn::Linear`, on built-in text and generate from
  it. Pass `--cpu` or `--cuda` to choose the device, or `--help` for model
  options.
- [gpt2.cpp](examples/webgpu/gpt2.cpp): load pretrained GPT-2 from
  `model.safetensors`, `vocab.json` and `merges.txt` (download them from
  [openai-community/gpt2](https://huggingface.co/openai-community/gpt2)) and
  show the most likely next tokens for each prompt, for example
  `intellect examples/webgpu/gpt2.cpp path/to/gpt2 --webgpu "The capital of France is"`.
  Pass `--cpu`, `--cuda` or `--webgpu` to choose the device. Without a prompt
  it reads one per line from stdin until an empty line.
- [gpt2_chat.cpp](examples/webgpu/gpt2_chat.cpp): chat with the same model in the
  terminal. Each reply is sampled and streamed one token at a time; GPT-2 is a
  completion model, so it is autocomplete dressed as a chat. It uses WebGPU
  when Dawn loads (see [WebGPU](docs/webgpu.md)), otherwise CUDA or the CPU.
- [stable_diffusion.cpp](examples/webgpu/stable_diffusion.cpp): generate a 512x512
  image with Stable Diffusion 1.5,
  `intellect examples/webgpu/stable_diffusion.cpp path/to/sd-v1-5 "a horse in space" -o horse.png`.
  Three compiled kernels (text encoder, one denoising step, VAE decoder) run
  in float32. `intellect export` writes the same kernels with a page where you
  type a prompt in the browser; see [Stable Diffusion](docs/webgpu.md#stable-diffusion).
- [emit_program.cpp](examples/emit_program.cpp): write a standalone C program.
- [schedule.cpp](examples/schedule.cpp): print Baseline and Default plans, run
  both on CUDA, verify results, and compare average times. See the
  [build and run commands](docs/performance.md#run-and-time-both-schedules).

To build and run the tests:

```sh
cmake --preset debug -DBUILD_TESTING=ON
cmake --build --preset debug --parallel
ctest --preset debug --parallel 4
```

Tests need Python 3.9+ and GCC or clang. Clang 15+ enables LLVM execution tests.

## Optional CUDA execution

CUDA source generation works in every build, without a toolkit or GPU:

```sh
build/debug/intellect --emit cuda --example matmul --name forward_pass
```

CUDA support is detected automatically. Use `-DINTELLECT_ENABLE_CUDA=ON` to
require NVRTC and the CUDA Driver API, or `OFF` to disable them.
Then `intellect --emit cuda --run --device 0` compiles and executes on the GPU.
No `nvcc` or native JIT compiler is used. By default, each `CudaJitKernel` retains
its device buffers between calls, but uploads current host inputs on every run.
Set `CudaJitOptions::reuse_device_buffers=false` for per-call allocation instead.
See the [CUDA guide](docs/cuda.md) for the memory tradeoff, build requirements,
rebinding, strict float32 behavior and benchmark commands.
The default `ScheduleMode::Baseline` assigns one thread per output and keeps
reduction and matmul inner loops sequential. `ScheduleMode::Default` fuses a
direct matmul bias add and uses a strict tiled matmul for large 2D
inputs and for 2D inputs of at least 32x32 outputs that it reads transposed in
place, with bit-identical
results. Large outputs use a 64x64 tile in which each thread keeps 4x4 outputs
in registers; smaller ones use a 16x16 tile. It also fuses same-shape reduction epilogues such as
`sqrt(mean + eps)` and `log(sum)` before broadcasting across a row.
On CUDA, a row group evaluates last-axis reductions and the elementwise work
around them in one block per row, summing in index order on one thread and
folding min/max across the block with the exact tree combine. Strict sums and means choose 32- or 256-thread blocks by reduction
length, output count and axis layout. The measured launch and producer-fusion
policies are described in [launch selection](docs/performance.md#cuda-reduction-launch-selection).
It runs min/max reductions as
warp-shuffle trees that keep the sequential result bit for bit. The opt-in
`ScheduleMode::Fast` adds tree sums and means, also inside row groups, splitting
large full reductions across blocks; these reassociate additions. Explicit plans can also request strict
4/8-output CPU blocks in C or LLVM and smaller-block, 32x32 shared-tile or
one-block staged CUDA reductions. `Baseline` stays unchanged, and the shared tile
remains explicit.
See the [performance guide](docs/performance.md) for plan mutation, legality and
finite CPU/CUDA schedule benchmarks. CUDA also supports explicit synchronous
[device-resident execution](docs/cuda.md#device-resident-execution), opt-in
[verified scratch sharing](docs/cuda.md#scratch-sharing-versus-allocation-retention)
and [optional autotuning](docs/cuda.md#optional-autotuning) of strict scalar and
tile16 schedules for eligible matmul stages.

## Optional WebGPU execution

WGSL source generation works in every build. To run WGSL, install Dawn with
`python scripts/fetch_dawn.py` (Linux x64, macOS on Apple silicon or Windows
x64) and set `INTELLECT_DAWN` to the library it prints; then `Device::webgpu()`
runs a `Kernel` on the GPU, with no CUDA toolkit or CPU fallback. `export_webgpu()` and
`intellect export` write a kernel, its weights and a JavaScript runtime that
run in a browser with WebGPU. See the [WebGPU guide](docs/webgpu.md).

## Documentation

- [Operations and numerical behavior](docs/operations.md): broadcasting, matmul,
  gather and scatter, reduction axes, argmax and cumsum, math, activations,
  softmax, convolution and pooling, shape operations, random numbers, empty
  tensors, and float32 rules.
- [API reference](docs/api.md): buffer bindings, JIT ownership, gradients and
  training, backends, and ABIs.
- [Build and test](docs/building.md): toolchains and CMake options.
- [Tests](docs/testing.md): suite layout, labels, coverage, and adding a test.
- [Command line](docs/cli.md): running C++ files, source output, and execution.
- [Visualizing compilation](docs/viz.md): the `VIZ=1` viewer and profiler.
- [CUDA execution](docs/cuda.md): optional runtime, stage launches and buffer reuse.
- [WebGPU execution](docs/webgpu.md): Dawn setup, WGSL generation, browser export and numerical differences.
- [Benchmarks](docs/benchmarks.md): optional CPU/CUDA PyTorch comparisons, JIT and ahead-of-time measurements.
- [Performance schedules](docs/performance.md): stage plans, tiled CUDA matmul,
  bias fusion, explicit CPU/reduction schedules and finite latency benchmarks.
