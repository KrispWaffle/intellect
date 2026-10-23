# Build and test

CMake 3.21+ and a C++20 compiler build the library and CLI. Tests also
need Python 3.9+ and a GCC-compatible C compiler (`gcc` or `clang`) for the
generated C and assembly drivers. Clang 15+ enables the LLVM execution tests.
The project emits LLVM text and does not link against LLVM libraries.

```sh
cmake --preset debug
cmake --build --preset debug --parallel
ctest --preset debug --parallel 4
```

Use the `release` preset for an optimized build. Presets use CMake's default
generator, so Windows can use an installed Visual Studio toolchain without
Ninja or Make. For GCC/Clang with Ninja, choose the generator on the first
configure, for example `cmake --preset debug -G Ninja -DCMAKE_CXX_COMPILER=g++`.
Ninja must be installed and on PATH for that command.

The targets are `intellect_core` (a static library), `intellect` (the CLI), and
`intellect_tests`. Another CMake project can use `add_subdirectory()` and link
`intellect::intellect` to inherit the public include path and C++20 requirement.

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
# Build and then run tests in one command:
cmake --build build/custom --config Release --target check
```

## Configure options

- `-DBUILD_TESTING=OFF` disables tests and skips Python and test compiler
  discovery. Examples have a separate option below.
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
- `-DINTELLECT_BUILD_EXAMPLES=OFF` skips the programs in `examples/`.

```sh
cmake --preset debug -DINTELLECT_REQUIRE_LLVM=ON
cmake --build --preset debug --parallel
ctest --preset debug -R '^llvm$' --output-on-failure
```

CTest automatically runs the unit/setup test before a selected backend test,
even with `-R` or `-L`. Setup regenerates the kernels and drivers, and a failed
setup prevents backend tests from running against stale files. Backend groups
can run in parallel. Unsupported assembly targets and missing optional clang
appear as `Skipped`, with a reason in verbose output (`ctest --preset debug -V`).

## Test coverage

- `unit`: in-process assertions on the API, bindings and ownership, rejected
  shapes/names/IR, lowering lifetime, `render` compatibility and source hygiene.
  This also generates the numeric test inputs as a CTest setup fixture.
- `deep.array_chain`, `deep.scalar_chain`, `deep.shared_dag`,
  `deep.tensor_teardown`, `deep.iop_teardown`: isolated processes with
  300-second timeouts. Generation cases use 20000-step graphs, emit all three
  backends and interpret the linearized IR to check every output. Teardown
  cases destroy 200000-step graphs. A crash fails its individual test.
- `c`, `asm-windows`, `asm-sysv`, `llvm`: numeric cases, each generated
  with and without optimization. Each group compiles its kernels and C driver
  together, then compares every output bit-for-bit against a host reference
  (any NaN matches NaN). It checks output bounds and unchanged inputs, calls
  empty kernels with NULL buffers, and checks callee-saved registers and the
  stack pointer through a raw ABI harness for assembly.
- `cli`: option handling, exit codes, output files, and the neuron example
  compiled and run from C and assembly.
- `nn`: the math, comparison and shape operations on C (and LLVM when clang
  is found) against host values, generated x86 assembly and CUDA source for
  them, finite-difference checks of every gradient rule, and the nn module
  (losses, initializers, and SGD and Adam steps against a host reference).
- `viz`: tracing is off by default and does not change generated source;
  traces escape names, record failed generations and stop rewrite snapshots at
  their budget. `src/tests/test_viz.py` then validates the written JSON and
  HTML: graph and stage structure, the rewrite sequence (the last snapshot must
  equal the scheduled graph), compile and run events, and the `VIZ=1` exit-time
  server over HTTP. `example.viz` writes the viewer page.
- `example.basic`, `example.backends`, `example.emit_program`: run the
  examples. The last one compiles and runs the C program it writes.
  `example.linear_regression`, `example.spiral` and `example.mnist` check that
  training converges; `example.mnist` uses its random-batch mode, which needs
  no dataset.
- `tools.build`, `tools.runner`: wrapper safety, CMake command forwarding,
  test artifact ownership, compiler routing, and failure/skip handling.

Assembly routing inspects a compiled object header. It does not assume the C
compiler targets the same platform as the C++ compiler:

| C compiler makes | asm-windows | asm-sysv | CLI neuron example via asm |
|---|---|---|---|
| COFF, x86-64 (MinGW) | run | run (through `sysv_abi`) | `--abi windows` |
| ELF, x86-64 (Linux, BSD) | skip: COFF-only directives | run | `--abi sysv` |
| Mach-O | skip | skip | skipped |
| any other architecture, or x32 | skip | skip | skipped |
| unrecognised object | skip | skip | skipped |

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

`INTELLECT_ENABLE_CUDA` defaults to `OFF`. CUDA source emission and `cuda.source`
tests still work without any CUDA headers, libraries, compiler or GPU.
With `ON`, CMake uses `find_package(CUDAToolkit REQUIRED)` and links NVRTC and
the CUDA Driver API. It does not enable the CUDA language or invoke nvcc.
Set `CUDAToolkit_ROOT` if CMake cannot find an installed toolkit.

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

The script reports total, blank, and nonblank lines by language or file.
Nonblank lines include comments. It counts C, C++, headers, Python, CMake,
and Makefiles in tracked and unignored files. Tests and examples are included
unless you select specific paths. Paths are relative to the repository root.
Ignored build outputs, symlinks, and non-source files are skipped.

[Back to the README](../README.md)
