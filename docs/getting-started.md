# Quickstart

This guide adds intellect to a C++ application and runs a tensor expression on
the CPU. The result is a compiled kernel that you can reuse with new input values.

## Prerequisites

- CMake 3.21 or newer.
- A C++20 compiler to build your application and intellect.
- GCC or clang available to the running application, for compiling generated C.
  This is also required when you build the application with MSVC.

Generating source alone does not need a runtime compiler, LLVM libraries, a
CUDA toolkit, or a GPU. Python is needed for the repository's tests and the
documentation site, but not for this application.

## 1. Add intellect to your project

Place the intellect repository at `external/intellect` inside your application:

```text
my_app/
├── CMakeLists.txt
├── main.cpp
└── external/
    └── intellect/
```

For example, from your application's directory:

```sh
git clone https://github.com/KrispWaffle/intellect.git external/intellect
```

Create `CMakeLists.txt` next to `main.cpp`:

```cmake
cmake_minimum_required(VERSION 3.21)
project(my_app LANGUAGES CXX)

set(BUILD_TESTING OFF CACHE BOOL "Build tests")
set(INTELLECT_BUILD_EXAMPLES OFF CACHE BOOL "Build intellect examples")
add_subdirectory(external/intellect)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE intellect::intellect)
```

Linking `intellect::intellect` provides the include path and C++20 requirement.
The options disable tests and examples for this minimal application;
`BUILD_TESTING` applies to the whole CMake project.

## 2. Write your first kernel

Save this as `main.cpp`:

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

The expression `x * w + bias` builds a graph. `Kernel::compile()` generates and
compiles its code; `run()` executes that code and returns a new output vector.
Later calls to `run()` reuse the compiled code and read the current input values.
Changing input shapes requires a new compilation.

## 3. Build and run

Run these commands from your application's directory:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
```

On Linux or macOS:

```sh
./build/my_app
```

On Windows with Visual Studio:

```powershell
./build/Release/my_app.exe
```

For other Windows generators, use `./build/my_app.exe`. The output is:

```text
3 5 7
```

### Set the runtime compiler

If GCC or clang is not found, replace the `Kernel::compile()` line with:

```cpp
CompileOptions options{Device::cpu()};
options.native.compiler = "/path/to/gcc"; // One executable path.
auto kernel = Kernel::compile(x * w + bias, options);
```

Use your compiler's actual path; forward slashes also work in Windows paths
such as `C:/toolchain/bin/gcc.exe`. You can instead select the default at CMake
configuration time with `-DINTELLECT_JIT_CC=/path/to/gcc`.

The JIT writes temporary files under `.intellect-jit` in the current working
directory and removes them when the kernel is destroyed. Set
`options.native.work_root` to use another writable directory.

## Next steps

- [Execution reference](api.md#execution): rebind inputs and reuse output buffers.
- [Operations](operations.md): broadcasting, matmul, reductions, and shape rules.
- [Gradients and training](api.md#gradients-and-training): build a training step.
- [CUDA execution](cuda.md): enable GPU execution and select a device explicitly.
- [Source generation](api.md#source-generation): generate code to call yourself.
- [Building](building.md) and [Command line](cli.md): build the repository and
  run its included examples.
