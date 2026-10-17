# intellect

A small ML compiler in C++20. You build an expression from tensors, and
`generate()` turns it into the source of one float32 elementwise kernel in C,
LLVM IR or x86-64 assembly. It only produces source. Nothing is evaluated,
compiled or run for you.

## Supported programs

- Inputs are contiguous, row-major float32 arrays (`tensor(shape, values)`).
  Every array in one expression must have exactly the same shape.
- Compile-time scalar constants (`tensor(float)`) and expressions built only
  from them broadcast against arrays of any shape.
- The only operations are elementwise `+ - * /`, and each kernel writes one output buffer.
- Scalar outputs (shape `[]`) and zero-element outputs are allowed. A
  zero-element kernel performs no loads or stores.
- These are rejected with an exception: mismatched shapes (including `[1]` or
  `[]` *arrays* against larger arrays, since there is no runtime broadcasting),
  negative dimensions, element counts above `INT_MAX`, invalid kernel names
  (including C keywords, reserved identifiers and `main`, which would need to
  return `int`), unknown backends or ABIs, and malformed or unsupported IR.

Reductions, matmul, views/strides, runtime broadcasting, JIT execution and
multi-output kernels are out of scope.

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

`k.bindings[i]` describes parameter `i`. The inputs that survive optimization
come first, in the generated order, and the output comes last. Each entry
records `argument_index`, `role` (`Input`/`Output`), `dtype`, `shape`, `numel`
and `byte_size`. Input entries also hold a `std::shared_ptr<const Tensor>`
(`input`), which keeps the source tensor alive, so callers can pass its data
pointer straight through. For the output entry, `input` is null. The caller
allocates the output buffer (`byte_size` bytes, with the expression's shape,
which optimization never changes) and every input buffer. Call the kernel in binding order and
don't assume the order you wrote the expression in. An input that is used
several times appears once.

The [examples](examples) directory has complete programs that use the
library:

- `basic.cpp` generates a C kernel and prints which tensor goes in each
  argument.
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
- **c**, **asm-windows**, **asm-sysv**, **llvm**: 87 numeric cases, each generated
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

`build/debug/intellect` prints the kernel for a built-in example. It never compiles
or runs anything. With Visual Studio Debug builds, use
`build/debug/Debug/intellect.exe` instead.

```text
intellect [--example neuron|mul-add] [--emit c|llvm|asm] [--name SYMBOL]
          [--output FILE] [--no-opt] [--abi native|sysv|windows] [--bindings]
```

The source goes to stdout, or to `--output FILE`. `--bindings` lists the
parameters on stderr. `--abi` only applies to `--emit asm`. The exit status is
0 on success, 1 for generation or file errors and 2 for invalid usage.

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
