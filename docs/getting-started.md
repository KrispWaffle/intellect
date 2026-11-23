# Quickstart

Build the command-line tool, then use it to run a C++ tensor program on the
CPU. The CLI caches the program for later runs.

## Prerequisites

- CMake 3.21 or newer.
- A C++20 compiler: GCC, Clang, AppleClang, clang-cl, or MSVC.
- clang available to the running application, for compiling generated C. This
  is also required when you build the application with GCC or MSVC. Install
  the `clang` package on Linux, Xcode's command line tools on macOS (its `cc`
  is clang), or LLVM's installer on Windows.

Generating source alone does not need a runtime compiler, LLVM libraries, a
CUDA toolkit, or a GPU. The library can also be embedded in a CMake application;
see below.

## 1. Build the CLI

Clone the repository and build the `intellect` executable:

```sh
git clone https://github.com/KrispWaffle/intellect.git
cd intellect
cmake --preset release -DBUILD_TESTING=OFF
cmake --build --preset release --target intellect --parallel
```

The CLI compiles C++ files against the headers, libraries, and generated
manifest in this build tree, so keep it in place, or install a copy that can
move with `cmake --install build/release --config Release --prefix DIR`. See the
[build guide](building.md) for compiler selection and installation.

Add the build directory to PATH so you can run `intellect` from any directory.
From the repository root, with GCC or Clang:

```sh
export PATH="$PWD/build/release:$PATH"
```

On Windows with Visual Studio, in PowerShell:

```powershell
$env:PATH = "$PWD\build\release\Release;$env:PATH"
```

For other Windows generators, use `$PWD\build\release`. These commands affect
only the current shell; add the directory to your shell profile or system PATH
to keep it.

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

## 3. Run the program

From the directory containing `main.cpp`:

```sh
intellect main.cpp
```

The output is:

```text
3 5 7
```

The CLI compiles the file with the recorded toolchain, links Intellect, and runs
it. The next invocation reuses the executable if its recorded inputs still match.
Program arguments go after the filename. To record timings and open the viewer,
add `profile` before the file and `--viz` after it. Use **Download** in the viewer
to save that run for later.

### Set the runtime compiler

If clang is not found, replace the `Kernel::compile()` line with:

```cpp
CompileOptions options{Device::cpu()};
options.native.compiler = "/path/to/clang"; // One executable path.
auto kernel = Kernel::compile(x * w + bias, options);
```

Use your compiler's actual path; forward slashes also work in Windows paths
such as `C:/Program Files/LLVM/bin/clang.exe`. You can instead select the
default at CMake configuration time with `-DINTELLECT_JIT_CLANG=/path/to/clang`.

The JIT writes temporary files in a private directory under the system's
temporary directory and removes them once the module is loaded, or on Windows
when the kernel is destroyed. Set `options.native.work_root` to use another
directory. Built modules
are cached in your user cache directory, so running the same program again
skips the compiler; see the [module cache](api.md#module-cache).

## Embed the library in CMake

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

add_subdirectory(external/intellect)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE intellect::intellect)
```

Linking `intellect::intellect` provides the include path and C++20 requirement.
As a subproject, intellect builds no CLI, tests or examples unless you turn on
`INTELLECT_BUILD_CLI` or `INTELLECT_BUILD_EXAMPLES`.

Build this application with `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release` and
`cmake --build build --config Release`. Run its `my_app` executable directly.
This route uses the same C++ API without the CLI.

## Next steps

- [Execution reference](api.md#execution): rebind inputs and reuse output buffers.
- [Operations](operations.md): broadcasting, matmul, reductions, and shape rules.
- [Gradients and training](api.md#gradients-and-training): build a training step.
- [CUDA execution](cuda.md): enable GPU execution and select a device explicitly.
- [Source generation](api.md#source-generation): generate code to call yourself.
- [Building](building.md) and [Command line](cli.md): build the repository and
  run its included examples.
