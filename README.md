# intellect

A small ML compiler in C++20. Build a tensor expression, then use `generate()`
to emit C, LLVM IR or x86-64 assembly. Source generation never invokes a
compiler. `JitKernel::compile()` explicitly compiles native code for execution.

## Supported programs

Inputs are contiguous, row-major float32 arrays with compile-time-known shapes.
Elementwise `+ - * /` broadcasts ARRAY inputs and scalar constants by aligning
dimensions from the right. Dimensions must match or one must be 1. Thus `[2,1]`
plus `[3]` produces `[2,3]`, and a rank-zero ARRAY broadcasts too. This is
shape-specialized runtime data broadcasting, not symbolic dynamic shapes.
0 with 1 broadcasts to 0; 0 with any unequal non-1 dimension is incompatible.
Negative dimensions and element counts above `INT_MAX` are rejected.

`matmul(a,b)` and `a->matmul(b)` follow NumPy rank-at-least-one semantics.
A left vector is promoted to `[1,K]`, a right vector to `[K,1]`. The contracted
K dimensions must match, leading batch dimensions broadcast, and only the
inserted dimensions are squeezed. Vector-vector gives a rank-zero result.
K == 0 produces +0 without input loads. Products and additions round separately
in float32, without FMA or fast math.

Free functions and matching Tensor members provide `sum`, `mean`, `min`, `max`,
and `reduce(a, ReduceKind, axes, keepdims)`. Omitted axes mean all axes;
`sum(a, std::vector<int>{})` is the identity. For generic `reduce`, use
`std::nullopt` for all axes and `std::vector<int>{}` for no axes. An empty
`std::optional<std::vector<int>>{}` (including bare `{}` in that optional
parameter) means all axes, not an empty axis vector.
Negative axes count from the end; duplicates and out-of-range axes throw.
`sum(a, std::vector<int>{-1}, true)` retains the last dimension with size 1.
Use `reduce(a, ReduceKind::Sum, std::nullopt, true)` to retain all axes.

Sum starts at +0 and visits reduction coordinates in row-major order in
float32. Mean divides the final sum by the float32 reduction size. Empty
reduction domains produce +0 for sum and quiet NaN for mean; min/max reject
an empty domain. Empty axes remain identity operations. Min/max seed from the
first element, propagate NaNs, and select the right operand on ties, including
signed zeros. Zero-element outputs perform no accesses.

Views, arbitrary strides, symbolic dynamic dimensions and multi-output kernels
are not supported. Invalid kernel names, unknown backends/ABIs and malformed
IR are rejected.

Values are float32, evaluated by whatever compiles the kernel. The generator
assumes the default round-to-nearest mode and no fast-math options; the
generated C and LLVM IR ask for nothing stricter than that. Under those
assumptions the optimizer only applies rewrites that are exact for every
input, including NaN, infinities and signed zero (`x*1`, `x/1`, `x+(-0)`,
`x-(+0)`, `2*x -> x+x`, constant folding on the host). It never rewrites
`x*0`, `x-x`, `x+0` or `1/x`. Constants are emitted bit-exactly, so `-0.0f`,
subnormals, infinities and NaN survive. The compiled tests check this
bit-for-bit for C, assembly and LLVM on the Windows test host. NaN payloads
are not compared. LLVM execution tests require clang; without it, LLVM output
is still generated and checked as source.

## API

```cpp
#include "intellect.hpp"

auto x = tensor({3}, {1.5f, 2.0f, 3.5f});
auto w = tensor({3}, {0.5f, 0.1f, -0.5f});
auto b = tensor({3}, {0.1f, 0.1f, 0.1f});

GenerateOptions options;            // defaults: C, "kernel", optimize = true
options.backend = genType::C;       // or genType::LLVM, genType::ASM
options.kernel_name = "forward_pass";
options.optimize = true;
options.x86_abi = X86ABI::SystemV;  // ASM only; default native_x86_abi

GeneratedKernel k = generate(x * w + b, options);
// k.source        the kernel text, with no debug output mixed in
// k.bindings      one entry per kernel parameter, in call order
```

The kernel signature is always

```c
void forward_pass(float *buf0, float *buf1, ..., float *output);
```

`k.bindings[i]` describes parameter `i`: `argument_index`, `role`, `dtype`,
`shape`, `numel` and `byte_size`. Surviving inputs come first, then any
`BufferRole::Scratch` buffers, then `BufferRole::Output` last. Input entries
retain a `std::shared_ptr<const Tensor>` in `input`; scratch/output entries
have null `input`. Do not dereference every binding before the output as an input.
An input used several times appears once; optimization may remove inputs.

Raw source callers allocate each scratch and output buffer separately using
its exact `byte_size` and pass every pointer in binding order. Scratch contents
need not be initialized. Scratch/output storage must be disjoint from each
other and all inputs; inputs may alias each other. Pure elementwise kernels
without scratch keep the old inputs-then-output ABI. `generate()` allocates no
runtime buffers and never invokes a compiler.

## Native JIT execution

```cpp
auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
auto b = tensor({3, 2}, {1, 2, 3, 4, 5, 6});
auto bias = tensor({2}, {10, 20});
JitOptions jit;
jit.work_root = "build/jit-work";
// jit.compiler = "/path/to/gcc"; // One executable, not a shell command.
auto compiled = JitKernel::compile(
    sum(matmul(a, b) + bias, std::vector<int>{1}), {}, jit);
auto first = compiled.run();  // {80, 143}
auto again = compiled.run();  // Reuses the compiled module.
```

See `examples/jit.cpp` for borrowed span and owning Tensor rebinding, repeated
runs and `run_into`. `bind_input(argument_index, span<const float>)` borrows
without copying. Keep that storage alive until reset/rebind or the last run;
later writes are visible. The Tensor overload retains its owner. Indices are
full binding argument indices and must identify Inputs, never Scratch/Output.
Spans need the exact element count; Tensor replacements also need the exact
compiled shape and contiguous storage. `reset_inputs()` restores original owners.
Active Tensor owners must still match the compiled shape/storage at execution.

`run()` allocates output; `run_into(span<float>)` requires exact-size output
that does not overlap active inputs, including borrowed spans. Both allocate
fresh scratch per call. Do not concurrently execute, mutate inputs or rebind
the same kernel. Independent kernels may run independently. The move-only
JitKernel unloads its module before cleaning its exclusively owned workdir.

JIT needs a native GCC-compatible driver, such as GCC or clang, even when the
library is built with MSVC. C is the default; LLVM needs clang, and assembly
must use the native ABI. Foreign assembly ABIs are rejected. Compiler selection
uses `JitOptions::compiler`, then the configured `INTELLECT_JIT_CC` or
`INTELLECT_JIT_CLANG`, then PATH. Compilation failures and timeouts throw with
diagnostics. `compile_timeout` defaults to 60 seconds. No shell is invoked.
Generated source is trusted native code, not a sandbox.

An empty `work_root` defaults to `current_path()/".intellect-jit"`; choose a
writable application-controlled directory. Each compile owns a fresh child
directory. `keep_artifacts=true` retains it for inspection, including failures.
Examples and tests put artifacts under the project build directory.

The [examples](examples) directory has complete programs that use the
library:

- `basic.cpp` generates a C kernel and prints which tensor goes in each
  argument.
- `jit.cpp` compiles matmul + broadcast bias + row reduction once and verifies
  repeated execution and input rebinding. Run `build/debug/examples/jit
  build/jit-work /path/to/gcc`.
- `backends.cpp` emits one expression as C, LLVM IR and both assembly ABIs,
  each with and without optimization.
- `emit_program.cpp` writes a complete C program (the kernel plus a `main` that
  fills the inputs from `k.bindings`) that you can compile and run:

```sh
build/debug/examples/emit_program build/program.c
gcc -std=c11 build/program.c -o build/program
build/program    # -2 -2 10 4 10
```

Examples build by default when intellect is the top-level project. Turn them
off with `-DINTELLECT_BUILD_EXAMPLES=OFF`. CTest runs each one, and it also
compiles and runs the `emit_program` output.

### Continuous matmul benchmark

`matmul_bench` uses one worker per logical CPU processor by default. Each worker
compiles its own square float32 matmul and verifies three warm-up runs, then
continuously executes it with independent input and output buffers. Reports show
combined FLOP/s, GFLOP/s and completed matmuls across all workers.
Stop with Ctrl+C, or use `--reports N` to exit after N reports.

```sh
cmake --preset release
cmake --build --preset release --target example_matmul_bench --parallel
build/release/examples/matmul_bench --size 256
# Finite run, useful for a quick check:
build/release/examples/matmul_bench --size 64 --reports 2 --threads 2
```

On Windows, add `.exe`; multi-configuration builds also need `Release/` before
the executable name. The default size is 256. Reports cover approximately one
second of completed calls, counting `2*N^3` floating-point operations per
matmul. Use `--threads N` to override the worker count, or `--threads 1` for
single-thread measurements. Timing includes `JitKernel::run_into` overhead and
worker scheduling; it excludes compilation and warm-up. Workers keep running
while the main thread prints reports. This measures repeated execution with
the same inputs through the C backend, using the JIT's normal
compiler settings. It does not measure peak hardware throughput.
Use `--compiler FILE` to select a GCC-compatible compiler and `--work-root DIR`
to change the default artifact directory, `build/matmul-bench-jit`.

### Matmul without the JIT

`matmul_bench_aot` runs the library's generated C kernel compiled at build time
and linked directly into the executable. It needs no runtime compiler or JIT
module. Both benchmarks use the same worker loop, inputs, warm-up verification,
and FLOPS calculation, with all logical CPU processors enabled by default.
The AOT loop calls the generated function directly and omits `run_into`'s
validation and argument setup.

```sh
cmake --preset release
cmake --build --preset release --target example_matmul_bench_aot example_matmul_bench --parallel
# Run separately so the benchmarks do not compete for CPU time:
build/release/examples/matmul_bench_aot --threads 4 --reports 5
build/release/examples/matmul_bench --size 256 --threads 4 --reports 5
```

On this project's Visual Studio build, the executables are under
`build/release/examples/Release/` and end in `.exe`.
The AOT size defaults to 256 and is fixed at build time. To change it, configure
with `cmake --preset release -DINTELLECT_MATMUL_BENCH_SIZE=512`, then rebuild
`example_matmul_bench_aot`. Use the matching `--size 512` for the JIT comparison.

CMake's C compiler compiles the AOT kernel with `-O2 -fno-fast-math
-ffp-contract=off`, or `/O2 /fp:strict` for MSVC. The JIT uses its configured
GCC-compatible compiler. Thus the default Visual Studio build compares MSVC
AOT code with GCC JIT code, including compiler differences. To compare using
the same compiler, configure a separate CMake build using GCC for C and G++
for C++, and pass that GCC executable to the JIT's `--compiler` option.
Compilation time is excluded from both throughput measurements.

`Tensor::render(type)` still exists as a convenience that prints
`generate()`'s source. Setting `NOOPT=TRUE` turns optimization off for
`render` only. `generate()` itself never reads the environment.

## Backends and ABIs

| backend | output | how to build it |
|---|---|---|
| `genType::C` | C11 function | any C11 compiler (`gcc -std=c11 -c k.c`) |
| `genType::LLVM` | textual LLVM IR with opaque `ptr` parameters and no target triple | clang/LLVM 15 or newer (`clang -c k.ll`), using the compiler's default target |
| `genType::ASM` | AT&T-syntax GNU assembly for x86-64 | `gcc -c k.s` / `as` on an x86-64 target |

The assembly backend's calling convention comes from `x86_abi`. The default,
`native_x86_abi`, is Windows when built with `_WIN32` and SystemV otherwise.
The ABI choice controls two separate things: the calling convention and the
assembler directives.

- `X86ABI::Windows` uses the Win64 convention (rcx/rdx/r8/r9, shadow space)
  and emits COFF-only `.def`/`.seh_*` directives. It assembles only for
  COFF targets (MinGW/Windows). A GNU assembler targeting ELF rejects it.
- `X86ABI::SystemV` uses rdi..r9 with stack arguments after the sixth, and
  emits only `.text`/`.globl`/`.p2align`.

What the tests verify: on the MinGW host used for development, Windows-ABI
assembly links and runs natively. SystemV assembly links and runs from C
through a `__attribute__((sysv_abi))` declaration, compiled from the raw
emitted file. No ELF (Linux) toolchain was available, so SystemV assembly on
Linux has not been run. Only the test routing for ELF is checked, against a
simulated compiler. The assembly contains no `.note.GNU-stack` section, so
recent GNU ld may warn about an executable stack. The emitted symbol has no
leading underscore, so Mach-O (macOS) is not supported.

## Build and test

CMake 3.21+ and a C++20 compiler build the library and CLI. Tests additionally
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

CMake tracks source and header dependencies and rebuilds only affected targets.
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

Configure options:

- `-DBUILD_TESTING=OFF` builds only the library and CLI, without Python or test
  compiler discovery.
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
appear as **Skipped**, with a reason in verbose output (`ctest --preset debug -V`).

The suite registers these tests:

- **unit**: in-process assertions on the API, bindings and ownership, rejected
  shapes/names/IR, lowering lifetime, `render` compatibility and source hygiene.
  This also generates the numeric test inputs as a CTest setup fixture.
- **deep.array_chain**, **deep.scalar_chain**, **deep.shared_dag**,
  **deep.tensor_teardown**, **deep.iop_teardown**: isolated processes with
  300-second timeouts. Generation cases use 20000-step graphs, emit all three
  backends and interpret the linearized IR to check every output. Teardown
  cases destroy 200000-step graphs. A crash fails its individual test.
- **c**, **asm-windows**, **asm-sysv**, **llvm**: numeric cases, each generated
  with and without optimization. Each group compiles its kernels and C driver
  together, then compares every output bit-for-bit against a host reference
  (any NaN matches NaN). It checks output bounds and unchanged inputs, calls
  empty kernels with NULL buffers, and checks callee-saved registers and the
  stack pointer through a raw ABI harness for assembly.
- **cli**: option handling, exit codes, output files, and the neuron example
  compiled and run from C and assembly.
- **example.basic**, **example.backends**, **example.emit_program**: run the
  examples. The last one compiles and runs the C program it writes.
- **tools.build**, **tools.runner**: wrapper safety, CMake command forwarding,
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

The existing convenience commands delegate to CMake and CTest:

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

## Command line

`build/debug/intellect` prints the kernel for a built-in example by default.
Only `--run` compiles and executes it. With Visual Studio Debug builds, use
`build/debug/Debug/intellect.exe` instead.

```text
intellect [--example neuron|mul-add|matmul|reduction|broadcast] [--emit c|llvm|asm] [--name SYMBOL]
          [--output FILE] [--no-opt] [--abi native|sysv|windows] [--bindings]
          [--run [--compiler FILE] [--work-root DIR]]
```

The source goes to stdout, or to `--output FILE`. `--bindings` lists the
parameters on stderr. `--abi` only applies to `--emit asm`. The exit status is
0 on success, 1 for generation, compilation, execution or file errors, and 2
for invalid usage. `--run` prints output values instead of source and cannot be
combined with `--output`. Compiler/work-root options require `--run`.

```sh
build/debug/intellect --example matmul --run --work-root build/jit-work
# 22 28 49 64
build/debug/intellect --example reduction --run --work-root build/jit-work
# 6 15
build/debug/intellect --example broadcast --run --work-root build/jit-work
# 11 12 13 21 22 23
```

```console
$ build/debug/intellect --name forward_pass --bindings --output build/neuron.c
arg0 input x float32 shape=[3] bytes=12
arg1 input w float32 shape=[3] bytes=12
arg2 input b float32 shape=[3] bytes=12
arg3 output out float32 shape=[3] bytes=12
$ gcc -std=c11 tools/neuron_driver.c build/neuron.c -o build/neuron
$ build/neuron
0.85 0.3 -1.65
```

The same driver links against the native-ABI assembly
(`--emit asm --output build/neuron.s`, then
`gcc tools/neuron_driver.c build/neuron.s`) or, with clang, against
`--emit llvm` output.
