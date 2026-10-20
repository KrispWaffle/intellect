# intellect

intellect is a small tensor compiler in C++20. It supports elementwise operations,
broadcasting, matrix multiplication, and reductions. Run expressions as native
code or optional CUDA, or generate C, LLVM IR, x86-64 assembly, or CUDA source.

Inputs are contiguous float32 arrays with shapes fixed when you build the expression.
Dynamic shapes, arbitrary strides, and multi-output kernels are not supported.

## Add to your project

You need CMake 3.21+ and a C++20 compiler. To run kernels with the native JIT,
you also need GCC or clang on PATH, even if you build your application with MSVC.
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

## Execute on a device

Use `Kernel` for CPU and optional CUDA execution through the same API:

```cpp
#include "intellect.hpp"
#include <iostream>

int main() {
    auto x = tensor({3}, {1.0f, 2.0f, 3.0f});
    auto w = tensor({3}, {2.0f, 2.0f, 2.0f});
    auto bias = tensor({3}, {1.0f, 1.0f, 1.0f});
    auto kernel = Kernel::compile(x * w + bias, Device::cpu());
    for (float value : kernel.run())
        std::cout << value << ' ';
    std::cout << '\n'; // 3 5 7
}
```

Omitting the second argument also selects CPU with the C backend. Use
`Device::cuda(0)` to request CUDA explicitly; there is no automatic GPU selection
or silent fallback. Compilation happens once. Each host `run()` or `run_into()`
observes the current input values, including on CUDA. Shapes require recompilation.

For explicit LLVM or assembly execution, use `CompileOptions` with
`options.backend = Backend::LLVM` or `Backend::ASM`. Native compiler settings go
in `options.native`. C, `ScheduleMode::Baseline`, strict float32 behavior, and
disabled CUDA tuning remain the defaults. Source-only `generate()` is separate
and needs no runtime compiler, CUDA toolkit, or GPU.

[examples/execution.cpp](examples/execution.cpp) compiles once, rebinds inputs,
and reuses output storage on either device. Build target `example_execution`,
then run `examples/execution` from the build directory. Add `--backend llvm`,
`--backend asm`, or `--cuda --device 0`; LLVM needs clang. Use
`--compiler FILE --work-root DIR` for native compiler/artifact settings, and
`--require` with `--cuda` to make missing CUDA prerequisites an error rather than
an optional skip. See the [execution reference](docs/api.md#execution).

## Run your first kernel

The following native-only example uses the retained `JitKernel` compatibility API.
New applications can use `Kernel` above with the same CMake setup and run commands.

Save this as `main.cpp` next to your `CMakeLists.txt`:

```cpp
#include "intellect.hpp"
#include <iostream>

int main() {
    auto x = tensor({3}, {1.0f, 2.0f, 3.0f});
    auto w = tensor({3}, {2.0f, 2.0f, 2.0f});
    auto bias = tensor({3}, {1.0f, 1.0f, 1.0f});

    auto kernel = JitKernel::compile(x * w + bias);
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

`compile()` compiles the expression once. Each `run()` call reuses that code
and returns a new output vector. To set the compiler path:

```cpp
JitOptions jit;
jit.compiler = "/path/to/gcc"; // A single executable path.
auto kernel = JitKernel::compile(x * w + bias, {}, jit);
```

The JIT creates temporary files under `.intellect-jit` in the current directory
and cleans them up when the kernel is destroyed. Set `jit.work_root` to use
another writable directory. See the [JIT reference](docs/api.md#native-jit-execution)
for input rebinding, output reuse, and compiler options.

## Generate source

`generate()` returns source code without invoking a compiler. Using the tensors
from the example above:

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

## Try the included examples

Run these commands from this repository's root:

```sh
cmake --preset debug -DBUILD_TESTING=OFF
cmake --build --preset debug --parallel
./build/debug/intellect --example matmul --run --work-root build/jit-work
# Output: 22 28 49 64
```

With Visual Studio, use `./build/debug/Debug/intellect.exe`.
With other Windows generators, add `.exe`. Omit `--run` to print generated C
instead. The examples also build by default and require a C compiler.

- [simple.cpp](examples/simple.cpp): add two tensors and print `11 22 33` using
  the CPU JIT. Requires a GCC-compatible compiler on PATH or configured in CMake.
- [basic.cpp](examples/basic.cpp): generate C and inspect argument bindings.
- [basic_jit.cpp](examples/basic_jit.cpp): compile elementwise multiplication
  once, then run it twice. Prints `10 40 90` on each run; needs a GCC-compatible compiler.
- [jit.cpp](examples/jit.cpp): combine matmul, broadcast bias, and row reduction;
  reuse the kernel and replace its inputs.
- [backends.cpp](examples/backends.cpp): emit C, LLVM IR, assembly, and CUDA.
- [ir.cpp](examples/ir.cpp): print the internal graph and linearized IR before
  and after optimization for matmul, broadcast bias, and row reduction.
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

Enable `-DINTELLECT_ENABLE_CUDA=ON` to run with NVRTC and the CUDA Driver API.
Then `intellect --emit cuda --run --device 0` compiles and executes on the GPU.
No `nvcc` or native JIT compiler is used. By default, each `CudaJitKernel` retains
its device buffers between calls, but uploads current host inputs on every run.
Set `CudaJitOptions::reuse_device_buffers=false` for per-call allocation instead.
See the [CUDA guide](docs/cuda.md) for the memory tradeoff, build requirements,
rebinding, strict float32 behavior and benchmark commands.
The default `ScheduleMode::Baseline` assigns one thread per output and keeps
reduction and matmul inner loops sequential. `ScheduleMode::Default` fuses a
direct matmul bias add and uses a strict 16x16x16 tiled matmul for large 2D
inputs, with bit-identical results. Explicit plans can also request strict
4/8-output CPU blocks in C or LLVM and smaller-block or shared-staged CUDA
reductions. These do not change `Baseline` or automatic `Default` selection.
See the [performance guide](docs/performance.md) for plan mutation, legality and
finite CPU/CUDA schedule benchmarks. Device-resident execution and autotuning
are still pending.

## Documentation

- [Operations and numerical behavior](docs/operations.md): broadcasting, matmul,
  reduction axes, empty tensors, and float32 rules.
- [API reference](docs/api.md): buffer bindings, JIT ownership, backends, and ABIs.
- [Build and test](docs/building.md): toolchains, CMake options, and test coverage.
- [Command line](docs/cli.md): built-in examples, source output, and execution.
- [CUDA execution](docs/cuda.md): optional runtime, stage launches and buffer reuse.
- [Matmul benchmarks](docs/benchmarks.md): JIT and ahead-of-time comparisons.
- [Performance schedules](docs/performance.md): stage plans, tiled CUDA matmul,
  bias fusion, explicit CPU/reduction schedules and finite latency benchmarks.
