# Build and test

CMake 3.21+ and a C++20 compiler build the library and CLI. Tests also
need Python 3.9+ and a GCC-compatible C compiler (`gcc` or `clang`) for the
generated C and assembly drivers. Clang 15+ enables the LLVM execution tests.
The project emits LLVM text and does not link against LLVM libraries.

For the CLI, a fresh checkout needs only:

```sh
cmake --preset release -DBUILD_TESTING=OFF
cmake --build --preset release --target intellect --parallel
```

Native kernel execution needs GCC or Clang. CMake searches PATH and standard
Windows LLVM installations; it prints the selected JIT compiler paths during
configuration. The generated `intellect.toml`, beside the executable, records the
C++ compiler and those paths. The CLI compiles C++ files with that compiler:
GCC, Clang, AppleClang, clang-cl, or MSVC.
On Visual Studio builds, run `build/release/Release/intellect.exe`.
CUDA support is enabled automatically when its toolkit and runtime are found.

```sh
cmake --preset debug
cmake --build --preset debug --parallel
ctest --preset debug --parallel 4
```

Use the `release` preset for an optimized build. The `sanitize` and `ci-*`
presets are described in [Tests](testing.md#sanitizers). Presets use CMake's default
generator, so Windows can use an installed Visual Studio toolchain without
Ninja or Make. For GCC/Clang with Ninja, choose the generator on the first
configure, for example `cmake --preset debug -G Ninja -DCMAKE_CXX_COMPILER=g++`.
Ninja must be installed and on PATH for that command.

The targets are `intellect_core` (a static library), `intellect` (the CLI), and
the test programs in `tests/`. Another CMake project can use `add_subdirectory()` and link
`intellect::intellect` to inherit the public include path and C++20 requirement.
That builds only the library unless the project turns `INTELLECT_BUILD_CLI` on.

Builds live in `build/debug` or `build/release`. Visual Studio and other
multi-configuration generators put executables in an additional `Debug/` or
`Release/` directory. Test artifacts are also separated by configuration.
Ninja and Make generators produce `compile_commands.json` for editor tooling.
Local paths and settings can go in the ignored `CMakeUserPresets.json`.
MinGW builds link the GCC runtime statically, so they don't depend on which
`libstdc++-6.dll` comes first on PATH.

Direct CMake commands work too, including external build directories:

```sh
cmake -S . -B build/custom -DCMAKE_BUILD_TYPE=Release
cmake --build build/custom --config Release --parallel
ctest --test-dir build/custom -C Release --output-on-failure
# Build, then run the tests with one job per physical core:
cmake --build build/custom --config Release --target check
```

## Install the CLI

`cmake --install` copies the CLI into a directory tree that can move:

```sh
cmake --install build/release --config Release --prefix ~/intellect
```

The tree holds `bin/intellect`, its libraries and `intellect.toml` in
`lib/intellect`, and the headers in `include/intellect`. On Windows with CUDA,
`bin` also holds the NVRTC DLLs. Add `bin` to PATH. The manifest locates the
libraries and headers relative to itself, so the tree still works after it is
moved or copied to another machine. Compiling a C++ file there still needs the
recorded C++ compiler: its path, or a compiler of that name on PATH, must
report the same version. MSVC also needs the recorded `vcvarsall.bat`, or a
Developer Command Prompt. CUDA libraries keep their recorded toolkit paths.

## Configure options

- `-DBUILD_TESTING=OFF` disables tests and skips test compiler discovery.
  Examples have a separate option below. Tests also need the CLI.
- `-DINTELLECT_TEST_CC=/path/to/gcc` selects the GCC-compatible compiler for
  generated C and assembly. It is independent of `CMAKE_CXX_COMPILER`, so the
  generator itself can be built with MSVC while these tests use GCC or Clang.
- `-DINTELLECT_CLANG=/path/to/clang` selects the compiler for generated LLVM IR.
  CMake searches PATH and the usual Windows LLVM install directories.
- `-DINTELLECT_REQUIRE_LLVM=ON` makes missing clang a configuration error.
  Use it in CI to require LLVM execution coverage.
- `-DINTELLECT_JIT_CC=/path/to/gcc` and
  `-DINTELLECT_JIT_CLANG=/path/to/clang` select JIT defaults independently of
  test compiler discovery, including with `BUILD_TESTING=OFF`.
- `-DINTELLECT_TORCH_PYTHON=/path/to/python` selects the interpreter for the
  `nn.pytorch*` tests (`nn.pytorch`, `nn.pytorch_state`, `nn.pytorch_modules`,
  `nn.pytorch_dropout`, `nn.pytorch_optimizers` and `nn.pytorch_optimizers.cuda`), which
  compare with PyTorch and skip when that interpreter lacks the torch version they need (see
  [testing](testing.md#exit-codes-and-skips)). It defaults to the Python CMake
  found, so a separate environment with PyTorch serves these tests alone.
- `-DINTELLECT_REQUIRE_TORCH=ON` makes the CPU `nn.pytorch*` tests fail instead
  of skipping when that interpreter lacks torch, the torch version they need or
  safetensors. Use it on a machine or CI job that installs them.
- `-DINTELLECT_REQUIRE_WEBGPU_TESTS=ON` makes `webgpu.hardware` and
  `webgpu.smollm_cache` fail instead of skipping when Dawn or a WebGPU adapter
  is unavailable, and `webgpu.browser` when Chromium or its GPU adapter is.
  See [WebGPU](webgpu.md) for where intellect looks for Dawn.
- `-DINTELLECT_CHROMIUM=/path/to/chrome` selects the Chromium or Chrome binary
  that `webgpu.browser` runs exported pages in. Without it that test skips.
- `-DINTELLECT_BUILD_EXAMPLES=OFF` skips the benchmark workers in
  `examples/benchmarks/` and the example tests. The other examples run through
  the CLI and are never built.
- `-DINTELLECT_BUILD_CLI=OFF` skips the `intellect` executable and the libraries
  it links into C++ files, which also skips the tests. It defaults to on in this
  repository and off under `add_subdirectory()`.
- `-DINTELLECT_ENABLE_SANITIZERS=ON` builds with AddressSanitizer and
  UndefinedBehaviorSanitizer (GCC or Clang on Linux or macOS only). See
  [Sanitizers](testing.md#sanitizers) for what it covers.

```sh
cmake --preset debug -DINTELLECT_REQUIRE_LLVM=ON
cmake --build --preset debug --parallel
ctest --preset debug -R '^llvm$' --output-on-failure
```

[Tests](testing.md) describes the suite's layout, labels and coverage, how to
run part of it, and how to add a test.

## Build wrapper

These commands call CMake and CTest:

```sh
python tools/build.py build
python tools/build.py test --require-llvm
python tools/build.py clean
```

These default to `build/cmake`, use Debug, and accept `--build-dir`, `--config`,
`--generator`, `--jobs`, `--cxx`, `--cc`, and `--clang`. `make build`, `make test`
and `make clean` call the same wrapper. Compiler choices and the LLVM requirement
persist in the CMake cache. To turn the requirement off, reconfigure with
`-DINTELLECT_REQUIRE_LLVM=OFF`.

The Python `clean` command removes only directories created or adopted by the
wrapper, marked for cleanup and inside the project. Direct CMake builds do not
grant the wrapper permission to delete a directory. CMake's standard
`cmake --build build/debug --config Debug --target clean` removes build outputs
while keeping the configuration. In-source builds are rejected.

## Optional CUDA

`INTELLECT_ENABLE_CUDA` defaults to `AUTO`. CMake enables CUDA when it finds
the toolkit, NVRTC, driver development libraries, and the installed NVIDIA driver
runtime, plus the matching NVRTC DLLs on Windows. Toolkit-only driver stubs do
not count as a runtime. Otherwise it builds without CUDA and prints the reason.
Use `ON` to require CUDA and fail if prerequisites are missing, or `OFF` to
disable CUDA explicitly. Source generation works in either build. CMake does
not enable the CUDA language or invoke nvcc. A GPU is not required to build;
programs still explicitly select CUDA execution at runtime. Explicit `ON` allows
toolkit-only builds for deployment to another machine with the driver installed.
Set `CUDAToolkit_ROOT` if CMake cannot find an installed toolkit.

Existing build directories keep their cached choices. Use
`-DINTELLECT_ENABLE_CUDA=AUTO` to opt an older build into automatic detection.

On Linux x86-64, a build with CUDA also builds [Nerve](nerve.md), which runs CUDA
source through NVIDIA's kernel module without calling the CUDA driver library; CMake
prints `Nerve support: ON`. It has no option of its own, and whether it can run
is decided at run time by `nerve_availability()`.
Compiler paths supplied explicitly also remain cached; `-U INTELLECT_JIT_CC`
and `-U INTELLECT_JIT_CLANG` clear those overrides for discovery on reconfigure.

```sh
cmake -S . -B build/cuda -DINTELLECT_ENABLE_CUDA=ON
cmake --build build/cuda --config Release --parallel
ctest --test-dir build/cuda -C Release -R cuda --output-on-failure
```

`INTELLECT_REQUIRE_CUDA_TESTS=ON` requires CUDA to be enabled and makes missing
hardware prerequisites fail rather than skip. Use this in CUDA CI. `cuda.compile`
needs NVRTC but no GPU; `cuda.smoke` independently exercises NVRTC and the driver;
`cuda.hardware` tests the public runtime and numerical behavior. Hardware skips
apply only to unavailable prerequisites, not compilation or numerical failures.
See [CUDA deployment](cuda.md) for runtime DLLs and the local research SDK.

## Count source lines

Run with Python 3.9+ and Git:

```sh
python scripts/count_loc.py
python scripts/count_loc.py src
python scripts/count_loc.py --by-file src examples
```

The script reports total, blank, comment, and code lines by language or file.
A code line has at least one character outside comments, so `int x; // note`
is code and a line holding only a comment is not. String literals, including
C++ raw strings and Python docstrings, count as code. It counts C, C++, headers,
Python, CMake, and Makefiles in tracked and unignored files. Tests and examples are included
unless you select specific paths. Paths are relative to the repository root.
Ignored build outputs, symlinks, and non-source files are skipped.

[Documentation home](index.md)
