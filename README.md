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
./build/release/intellect examples/basics/simple.cpp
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
`first_kernel.cpp`:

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

Run it with the [CLI](#run-a-c-program):

```sh
intellect first_kernel.cpp
# Output: 3 5 7
```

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

The JIT creates temporary files in a private directory under the system's
temporary directory and removes them once the module is loaded, or on Windows
when the kernel is destroyed. Set `options.native.work_root` to use another
directory. Built modules are cached in your user cache
directory, such as `~/.cache/intellect/jit` on Linux, so building the same code
again, in this process or a later one, copies the module instead of running
the compiler. Set `options.native.compile_cache_directory` to move the cache or
clear it to always compile. See the [execution reference](docs/api.md#execution)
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
`-DINTELLECT_ENABLE_CUDA=ON`); see the
[CUDA guide](docs/cuda.md). `Device::cuda(0)` requests
CUDA explicitly: there is no automatic GPU selection or silent fallback. Pass
`Device::cpu()` instead to run the same expression natively.

`ScheduleMode::Default` computes same-shape reduction epilogues once per output
and gives each stage the loop transformations of
[the default recipe](docs/performance.md#the-default-recipe), such as the
lanes of a [CPU matmul block](docs/performance.md#cpu-matmul-selection). On every backend it evaluates
[matmul epilogues](docs/performance.md#matmul-epilogues) such as
`relu(matmul + bias)` in the matmul's stage, including CPU blocks and CUDA
tiles. On CUDA, `Default` also tiles large 2D and batched matmuls
and 2D ones of at least 32x32 outputs that read a transposed operand in place, runs
[row groups](docs/performance.md#cuda-row-groups) such as layer normalization
and softmax in one launch, reduces 32 or more terms with parallel
[tree kernels](docs/cuda.md#tree-reductions), and runs shorter sums and means
with few outputs in 32-thread blocks.
On C and LLVM, `Default` also splits sums and means of 32 or more terms over
trailing axes into 8 to 32 partial sums ([CPU split sums](docs/performance.md#cpu-split-sums)), and computes
neighboring outputs of other sums of a broadcast product together in
[output lanes](docs/performance.md#cpu-output-lanes).
The trees, row groups and split sums add a sum's terms in another order, so
under `Default` sums and means may round differently from
`ScheduleMode::Baseline` on every backend but assembly. Min, max, matmuls and
every other operation keep `Baseline`'s bits, and repeated calls agree bit for
bit. `Baseline` is the mode that keeps the sequential order everywhere; see
the [mode contract](docs/performance.md#graph-optimization-versus-schedules).
[schedule.cpp](examples/basics/schedule.cpp) times both on
a 4096x4096 matmul.

For explicit LLVM or assembly execution, use `CompileOptions` with
`options.backend = Backend::LLVM` or `Backend::ASM`. Native compiler settings go
in `options.native`. C, `ScheduleMode::Default`, strict float32 behavior, and
disabled CUDA tuning remain the defaults. Source-only `generate()` is separate
and needs no runtime compiler, CUDA toolkit, or GPU.

[examples/basics/execution.cpp](examples/basics/execution.cpp) compiles once, rebinds inputs,
and reuses output storage on either device. Run
`intellect examples/basics/execution.cpp`; without options it uses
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
[mnist.cpp](examples/training/mnist.cpp), on one random batch:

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

Use `detach(x)` to keep forward values while stopping gradients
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

Parameters the function closes over, like `w`, are read on every call, and
`options.write_back` lets the function update them, as a training step does.
Values the function computes on the host are frozen at trace time. On CUDA,
and with C on the CPU, each signature runs as one program, so work shared by
several outputs runs once per call. See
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
[complete C program example](examples/codegen/emit_program.cpp).

## Visualize compilation

Run any program with `VIZ=1` to see how its kernels were built, like tinygrad's
viewer. At exit it serves a page on `http://127.0.0.1:8000/` and opens your
browser. The page steps through each kernel's tensor graph, lowered IR, every
optimization rewrite, stage plan, linearized program and generated source, with
a profiler timeline of compiles and runs:

```sh
VIZ=1 intellect examples/training/spiral.cpp
# viz: serving 26 kernels and 24080 events at http://127.0.0.1:8000/ (Ctrl+C to stop)

intellect examples/basics/program_kernel.cpp --viz
```

Click **Download** to save the viewer and trace for later, or press Ctrl+C to
stop the server. Set `VIZ_PATH=out.html` to write the page to a file
instead. On a remote server, run `intellect relay` on a machine you can reach
and set `VIZ_RELAY` to its address: each run then prints a code to open its
viewer in your own browser, live while the program runs. The relay keeps
its runs on disk, and its page renames, pins and deletes them. Training steps
record their loss, which the viewer's **Metrics** tab plots; `viz::metric()`
adds your own. `viz::enable()`, `viz::Scope`, `viz::serve()` and `viz::save()` do the
same from code. See [visualizing compilation](docs/viz.md).

## Try the included examples

Run the examples with the CLI, from their source files. They are grouped by
topic:

- `examples/basics/`: building, running, inspecting and visualizing kernels,
  on the CPU and with CUDA.
- `examples/codegen/`: printing generated source and IR, and writing a
  standalone C program.
- `examples/training/`: models trained with gradients and `nn`, from linear
  regression to MNIST and a small transformer.
- `examples/webgpu/`: GPT-2 and Stable Diffusion, natively or exported to the
  browser; see [WebGPU](docs/webgpu.md).
- `examples/benchmarks/`: benchmark workers and their Python drivers.

```sh
intellect list devices
intellect run matmul
intellect examples/basics/basic.cpp
intellect examples/basics/user_kernel.cpp
intellect emit examples/basics/program_kernel.cpp
intellect bench --samples 30 examples/basics/program_kernel.cpp
intellect inspect examples/basics/program_kernel.cpp
intellect emit --kernel 1 examples/basics/program_kernel.cpp
intellect profile examples/basics/program_kernel.cpp
intellect profile examples/basics/program_kernel.cpp --viz
intellect doctor
intellect --emit cuda emit examples/basics/user_kernel.cpp
```

Use the executable in your build directory, or add it to PATH. C++ file
execution uses the build-generated `intellect.toml`. Arguments after the file
go to the program, as in `intellect examples/training/mnist.cpp DIR`. The
benchmark workers are the only examples CMake builds, as separate programs under
`build/<preset>/examples`; see [Benchmarks](docs/benchmarks.md).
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
generated C instead. The benchmark workers also build by default and require a C compiler.
Examples that are not about CUDA run on the GPU when CUDA is available and on
the CPU otherwise, so they need no edits for your machine.

To build and run the tests:

```sh
cmake --preset debug -DBUILD_TESTING=ON
cmake --build --preset debug --parallel
ctest --preset debug --parallel 4
```

Tests need Python 3.9+ and GCC or clang. Clang 15+ enables LLVM execution tests.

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
  epilogue fusion, explicit CPU/reduction schedules and finite latency benchmarks.
