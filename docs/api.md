# API reference

## Source generation

```cpp
#include "intellect.hpp"

auto x = tensor({3}, {1.5f, 2.0f, 3.5f});
auto w = tensor({3}, {0.5f, 0.1f, -0.5f});
auto b = tensor({3}, {0.1f, 0.1f, 0.1f});

GenerateOptions options;            // defaults: C, "kernel", optimize = true
options.backend = genType::C;       // or genType::LLVM, genType::ASM, genType::CUDA
options.kernel_name = "forward_pass";
options.optimize = true;
options.x86_abi = X86ABI::SystemV;  // ASM only; default native_x86_abi

GeneratedKernel k = generate(x * w + b, options);
// k.source        the kernel text, with no debug output mixed in
// k.bindings      one entry per kernel parameter, in call order
```

For CPU backends, the callable entry has this C signature:

```c
void forward_pass(float *buf0, float *buf1, ..., float *output);
```

CUDA emits `__global__` stage entries with the same pointer argument order.
`k.launches` lists their names and launch dimensions.

`k.bindings[i]` describes parameter `i`: `argument_index`, `role`, `dtype`,
`shape`, `numel` and `byte_size`. Inputs used by the generated code come first, then any
`BufferRole::Scratch` buffers, then `BufferRole::Output` last. Input entries
retain a `std::shared_ptr<const Tensor>` in `input`; scratch/output entries
have null `input`. Check for `BufferRole::Input` before dereferencing `input`.
An input used several times appears once; optimization may remove inputs.

When calling generated code yourself, allocate each scratch and output buffer
separately using its exact `byte_size`. Pass every pointer in binding order. Scratch contents
need not be initialized. Scratch and output buffers must not overlap each other or any input. Inputs
may overlap each other. Elementwise kernels without scratch take the inputs
followed by the output. `generate()` allocates no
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

See [examples/jit.cpp](../examples/jit.cpp) for replacing inputs with spans or
Tensors, running a kernel again, and using `run_into`.

`bind_input(argument_index, span<const float>)` borrows without copying. Keep
that storage alive until you reset or replace the input, or finish the last
run. Later writes to the storage are visible to the kernel. The Tensor overload
retains its owner.

Use the input binding's `argument_index`, not its position among inputs.
Scratch and output bindings cannot be rebound. Spans need the exact element
count. Tensor replacements also need the exact compiled shape and contiguous
storage. `reset_inputs()` restores the original owners. At execution, each bound
Tensor must still have the compiled shape and valid contiguous storage.

`run()` allocates output; `run_into(span<float>)` requires exact-size output
that does not overlap active inputs, including borrowed spans. Both allocate
fresh scratch per call. Do not concurrently execute, mutate inputs or rebind
the same kernel. Separate kernels may run concurrently. `JitKernel` can be moved but not copied.
Its destructor unloads the module before removing its work directory.

JIT needs a native GCC-compatible driver, such as GCC or clang, even when the
library is built with MSVC. C is the default; LLVM needs clang, and assembly
must use the native ABI. Foreign assembly ABIs are rejected. Compiler selection
uses `JitOptions::compiler`, then the configured `INTELLECT_JIT_CC` or
`INTELLECT_JIT_CLANG`, then PATH.

Compilation failures and timeouts throw exceptions with compiler diagnostics.
`compile_timeout` defaults to 60 seconds. The JIT invokes the compiler directly,
without a shell.
Generated code runs with the host process's permissions.

An empty `work_root` defaults to `current_path()/".intellect-jit"`; choose a
writable application-controlled directory. Each compile owns a fresh child
directory. `keep_artifacts=true` retains it for inspection, including failures.
Examples and tests put artifacts under the project build directory.

## Examples

The [examples](../examples) directory has complete programs that use the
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

## Source printing shortcut

`Tensor::render(type)` prints the source returned by `generate()`. Setting `NOOPT=TRUE` turns optimization off for
`render` only. `generate()` itself never reads the environment.

## CUDA execution

`CudaJitKernel` is a move-only counterpart to `JitKernel`, exposed through
`intellect.hpp` without CUDA headers in its public API. Native `JitKernel`
rejects CUDA source. `CudaJitKernel::compile` accepts a tensor with
`GenerateOptions{genType::CUDA}`, or an existing CUDA `GeneratedKernel`.
`CudaJitOptions` selects `device` (default 0) and `reuse_device_buffers`
(default true). The first nonempty run allocates input, scratch and output device
buffers; the instance retains them until destruction. This saves repeated
allocation but holds device memory while the kernel is idle. Set the option to
false before compiling for per-call allocation and release instead. Both modes
upload current host inputs and download output on every nonempty run; retained
device buffers do not cache host values. See the [CUDA guide](cuda.md) for input
lifetime, empty programs, timings, launch metadata and deployment requirements.
CUDA compilation needs an enabled runtime; source generation does not.

## Backends and ABIs

| backend | output | how to build it |
|---|---|---|
| `genType::C` | C11 function | any C11 compiler (`gcc -std=c11 -c k.c`) |
| `genType::LLVM` | textual LLVM IR with opaque `ptr` parameters and no target triple | clang/LLVM 15 or newer (`clang -c k.ll`), using the compiler's default target |
| `genType::ASM` | AT&T-syntax GNU assembly for x86-64 | `gcc -c k.s` / `as` on an x86-64 target |
| `genType::CUDA` | CUDA source with ordered stage entries | NVRTC through `CudaJitKernel`, or a caller-managed CUDA compilation and launch path |

The assembly backend's calling convention comes from `x86_abi`. The default,
`native_x86_abi`, is Windows when built with `_WIN32` and SystemV otherwise.
`x86_abi` controls both the calling convention and assembler directives.

- `X86ABI::Windows` uses the Win64 convention (rcx/rdx/r8/r9, shadow space)
  and emits COFF-only `.def`/`.seh_*` directives. It assembles only for
  COFF targets (MinGW/Windows). A GNU assembler targeting ELF rejects it.
- `X86ABI::SystemV` uses rdi..r9 with stack arguments after the sixth, and
  emits only `.text`/`.globl`/`.p2align`.

On the MinGW host used for development, the tests link and run Windows-ABI
assembly natively. SystemV assembly links and runs from C
through a `__attribute__((sysv_abi))` declaration, compiled from the raw
emitted file. No ELF (Linux) toolchain was available, so SystemV assembly on
Linux has not been run. Only the test routing for ELF is checked, against a
simulated compiler. The assembly contains no `.note.GNU-stack` section, so
recent GNU ld may warn about an executable stack. The emitted symbol has no
leading underscore, so Mach-O (macOS) is not supported.

[Back to the README](../README.md)
