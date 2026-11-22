# Export a program as C

`export_c(name, program, dir)` writes a whole program as C source that any C99
compiler builds, so a C or C++ application can ship a model without
intellect, a C++20 compiler, or a compiler on the machine that runs it. The
program may be inference or a training step, with captured weights and state
that each call updates.

```cpp
#include "intellect.hpp"

int main() {
  nn::Sequential model{std::make_shared<nn::Linear>(64, 32), relu, std::make_shared<nn::Linear>(32, 4)};
  auto x = zeros({1, 64}); // the caller passes it on each call
  auto y = nn::softmax(model.forward(x), -1);
  if (const auto out = export_directory(); !out.empty())
    export_c("model", {.inputs = {{"x", x}}, .results = {{"y", y}}}, out);
}
```

```sh
intellect export model.cpp -o build/model
cc -O2 -c build/model/model.c -o model.o   # C99 or later; link with -lm
```

`intellect export` runs the program with a fresh folder that
`export_directory()` returns, then copies what the program wrote into `-o`
([command line](cli.md#export-a-program)). Calling `export_c()` with any folder
works the same without the CLI.

## The files

| File | Contents |
| --- | --- |
| `NAME.h` | Declares `void NAME(...)` and the sizes and offsets its caller needs, as macros named `NAME_...` in capitals. It compiles as C and as C++. |
| `NAME.c` | The program's stages, called in order on one thread. It allocates nothing, includes only `NAME.h`, and calls only the libm functions its stages use, such as `expf` and `tanhf`. |
| `NAME.bin` | The weights, then each state's first values, little-endian. |

A `CProgram` names every tensor the header shows, each a C identifier that
does not start with `_` or with the macro prefix `NAME_`, is not a C or C++
keyword, and is none of `weights`, `state` and `workspace`. No two names may
be the same in capitals, since each also names macros:

- `inputs` are ARRAY tensors the caller passes on every call. A float32
  input is a `const float *`; an [f16 or bf16 input](operations.md#f16-and-bf16-inputs)
  is a `const unsigned short *` to its bit patterns, which the stages widen as
  they load. An input no stage reads stays a parameter, which the call
  ignores.
- `results` are values each call writes in full, each a `float *`. A result
  that is an input, or another result, gets a copy stage of its own.
- `state` pairs a float32 ARRAY tensor with its next value, as a
  [`write_back`](api.md#updating-captured-tensors) does: each call computes
  every next value from the old states, then writes them over the states.
  A state starts with the values its tensor holds when the program is
  exported.

Every other ARRAY the program reads is a weight: `NAME.bin` keeps the values
it holds when the program is exported, in its own storage type, as a `jit()`
function reads them on every call.

## Calling the function

```c
void NAME(inputs..., results..., const void *weights, void *state, void *workspace);
```

The inputs and results come in their `CProgram` order. `weights`, `state`
and `workspace` come last, each only when the program has bytes for it:

| Argument | Bytes | What the caller passes |
| --- | --- | --- |
| `weights` | `NAME_WEIGHTS_BYTES` | The first bytes of `NAME.bin`, read only, such as a loaded copy of the file or one placed in flash. |
| `state` | `NAME_STATE_BYTES` | Memory the caller first fills from `NAME.bin` at offset `NAME_STATE_OFFSET`. Each call updates it; save it to keep a trained model. |
| `workspace` | `NAME_WORKSPACE_BYTES` | Memory each call overwrites. |

`NAME_<INPUT>_ELEMENTS` and `NAME_<RESULT>_ELEMENTS` give each argument's
element count. Each state has `NAME_<STATE>_OFFSET`, its offset in the state,
and `NAME_<STATE>_ELEMENTS`. A comment in `NAME.h` lists each argument's type
and shape and each weight's offset, type and shape.

Every value starts at a multiple of `NAME_ALIGNMENT` (64) bytes within its
block, so no two values share a cache line, but a block needs only float
alignment, which `malloc` gives. `NAME.c` reads each value through its own
type, `float` or `unsigned short`, so back the blocks with memory that has no
declared C type: `malloc`'d memory that `fread` fills, as below, or a linker
section that holds `NAME.bin` in flash and that the program reaches through a
pointer. An array declared with another type, such as the `unsigned char` array
`xxd -i` writes, breaks C's aliasing rules even when it is declared in another
file, and link-time optimization can act on that. Results, state and workspace must not overlap
each other or any input. A call keeps nothing between calls, so two calls may
run at once on different threads when each has its own results, state and
workspace.

```c
#include "model.h"
#include <stdio.h>
#include <stdlib.h>

int main(void) {
  unsigned char *file = malloc(MODEL_FILE_BYTES);
  void *workspace = malloc(MODEL_WORKSPACE_BYTES);
  float x[MODEL_X_ELEMENTS] = {0}, y[MODEL_Y_ELEMENTS];
  FILE *bin = fopen("model.bin", "rb");
  if (!file || !workspace || !bin || fread(file, 1, MODEL_FILE_BYTES, bin) != MODEL_FILE_BYTES)
    return 1;
  fclose(bin);
  model(x, y, file, workspace);
  printf("%g\n", y[0]);
  return 0;
}
```

`examples/codegen/emit_program.cpp` exports a small program, and
`examples/codegen/emit_program_main.c` calls it.

## Training steps

`nn::step_program(optimizer, loss)` returns the step that
`optimizer.compile(loss)` runs, for a built-in SGD, Adam, AdamW or RMSprop. Its
result is `loss`, from before the update, and its state is every parameter
(`param_<i>`, in `optimizer.parameters()` order) and the optimizer's own arrays
for it (`param_<i>_state_<k>`). Its inputs are the scalars a `TrainStep` sets
before each call, which the caller now passes:

| Input | Value |
| --- | --- |
| `lr`, or `lr_<g>` per group | The learning rate. |
| `correction1`, `correction2` | Adam and AdamW: `(float)(1.0 / (1.0 - pow(beta, t)))`, with the float `b1` or `b2` widened to double, for update `t` = 1, 2, ... |
| `apply` | With `accumulation_steps` > 1: 1 on each call that updates the parameters, 0 on the calls that only add their gradients. |
| `seed_<k>` | Each `nn::dropout`'s key: any positive normal float, and a new one for a new mask. |

Add the batch as inputs of your own:

```cpp
nn::Adam adam(model.parameters(), 1e-3f);
auto program = nn::step_program(adam, nn::mse_loss(model.forward(x), target));
program.inputs.insert(program.inputs.begin(), {{"x", x}, {"target", target}});
export_c("train", program, export_directory());
```

## Same results as intellect

A call's results and state match a `jit()` function's, or a `TrainStep`'s,
on the CPU bit for bit, given the same inputs. The export plans the program
the same way, and every stage runs over its full range, which gives the same
bits as the CPU's thread pool. That holds under these conditions:

- No `-ffast-math`, nor any option it turns on. `NAME.c` stops the build with
  an `#error` when GCC or clang reports one (`__FAST_MATH__`,
  `__FINITE_MATH_ONLY__`, and GCC's `__ASSOCIATIVE_MATH__`,
  `__RECIPROCAL_MATH__` and `__NO_SIGNED_ZEROS__`). Clang reports neither
  `-fassociative-math` nor `-freciprocal-math`, so do not pass them alone.
- No fused multiply-adds. `NAME.c` turns them off itself
  (`#pragma GCC optimize("fp-contract=off")` for GCC,
  `#pragma STDC FP_CONTRACT OFF` for clang and others, and
  `#pragma fp_contract(off)` for MSVC), so a compiler's defaults are fine
  without the JIT's `-ffp-contract=off`, even with GCC's `-ffp-contract=fast`.
  Clang's `-ffp-contract=fast` ignores every pragma and nothing in the source
  can detect it, so do not pass it to clang.
- Float arithmetic rounds to float. On 32-bit x86, GCC's x87 code does not,
  and `NAME.c` stops the build; use `-msse2 -mfpmath=sse`.
- The same libm. `expf`, `logf`, `tanhf`, `erff`, `powf`, `sinf` and `cosf`
  come from the C library the program links. Another libm may round them
  differently in the last bit; `sqrtf` and `fabsf` are exact everywhere.
- For `pow` with a constant exponent, the same compiler and flags.
  Compilers turn `powf(x, c)` into arithmetic for the exponents they know,
  depending on the compiler and its flags, and either result can differ from
  libm's `powf` in the last bit. GCC and clang at `-O1` or more compute
  `powf(x, 2.0f)` as `x * x`, and at `-O0` call `powf`, which differs at
  `x = 0x3e912aa3`; clang at `-O1` or more with `-fno-math-errno` computes
  `powf(x, 0.5f)` as a square root, where GCC calls `powf`, which differs at
  `x = 0x40462168`. So intellect's own CPU results for such a power depend
  on its JIT compiler, and a program that has one matches them when `NAME.c`
  is built with the compiler the compared run used (`intellect doctor` names
  the default, which `JitOptions::compiler` overrides) and the JIT's flags,
  `-std=c11 -O2 -fno-fast-math -ffp-contract=off -fno-math-errno`.
- No flushing of subnormals. A thread with flush-to-zero or
  denormals-are-zero set, as audio code often sets, gets other results for
  subnormal values, and the f16 widening of a subnormal input reads 0.

Apart from `pow` with a constant exponent, the optimization level does not
change results.
`execution.c_export` builds an exported inference program and an Adam step
with every GCC and clang on the test machine, at `-O0`, at `-O2` with C99 and
`-Wall -Wextra -Wpedantic -Wmissing-prototypes -Werror`, at `-O2
-march=native` with the compiler's own float defaults, and with GCC also at
`-O3 -march=native -ffp-contract=fast`, and checks each call against the host
bit for bit. Its powers have the exponent 1.5, which GCC and clang leave a call,
and it builds a program with `pow(x, 0.5f)` with the JIT's compiler and flags
only ([tests](testing.md#coverage)).

## Other compilers and platforms

`NAME.c` uses C99's `restrict`, hexadecimal float literals and mixed
declarations, so C89 compilers reject it. It compiles cleanly with Zig's clang
for Windows on x86-64 and arm64, against both MinGW and MSVC headers, and
freestanding for Cortex-M4, 32-bit RISC-V and wasm32; none of those builds was
run. MSVC itself is untested: build `NAME.c` as C with `/std:c11` or later,
which accepts `restrict`, and keep the default `/fp:precise`; the file sets
`#pragma fp_contract(off)` for it. A target without a hosted libm needs its own
`expf` and the other functions the stages call.

## What the export leaves to the caller

- **Threads.** A call runs every stage on the calling thread. A call keeps
  no state of its own, so a caller runs calls at once on its own threads,
  such as one per audio voice or per item of a batch. Splitting one call's
  stages across threads, as the CPU runtime does, would put each stage's
  range entries and the waits between stages in the header, for the same
  results: each iteration of a stage writes its own outputs.
- **CUDA and WebGPU.** [`export_webgpu`](webgpu.md#export-for-the-browser)
  already writes whole programs with state for the browser. A CUDA
  application has the CUDA driver, and intellect's CUDA runtime compiles
  through NVRTC, which ships with the CUDA toolkit as a library an application
  may redistribute; nothing on that path needs a C compiler on the user's
  machine, which is what the C export removes.
- **Shapes.** Shapes are fixed when the program is exported, as everywhere in
  intellect. Export one program per shape.
