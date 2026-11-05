# Working on intellect

intellect is a small C++20 tensor compiler with native execution, optional CUDA,
reverse-mode gradients, and C, LLVM IR, x86-64 assembly, and CUDA source generation.

## Engineering defaults

I like ambitious ideas, simple systems, and software that feels obvious. Do not
preserve complexity just because it already exists. Do not introduce machinery
because it looks architecturally impressive. Understand the real constraint,
then fight for the smallest model that makes the correct behavior unsurprising.

Channel both "measure twice, cut once" and "YAGNI". Fight scope creep. Try to
honor the developer's intent in both a minimal and realistic fashion.

- Read the relevant code, callers, and tests before editing. Verify assumptions
  and surface uncertainty that would materially change the solution.
- Solve today's problem. Reuse existing mechanisms and avoid abstractions,
  configuration, or dependencies for hypothetical future needs.
- Simplify at the source of the problem; remove complexity made obsolete by the
  change. Keep unrelated cleanup out of scope.
- Prefer explicit data flow and ownership, clear names, and comments explaining
  non-obvious constraints. Verify observable behavior and measure performance claims.

The rest of this document helps you navigate the codebase and make changes
effectively. Treat these instructions as good defaults, not rigid rules. The
developer's explicit instructions and preferences take precedence over them.

## Start here

- Read [README.md](README.md) for the public API and supported behavior.
- Read [docs/building.md](docs/building.md) and
  [docs/testing.md](docs/testing.md) before changing build or test infrastructure.
- For numerical or compiler changes, read
  [docs/operations.md](docs/operations.md); for scheduling changes, also read
  [docs/performance.md](docs/performance.md).
- Check the working tree before editing. Preserve unrelated local changes and
  untracked files. Keep changes focused on the requested behavior and follow the
  surrounding code's style.

## Code map

- `src/intellect.hpp` is the umbrella header. Includes are relative to `src/`,
  for example `#include "compiler/kernel.hpp"`.
- `src/frontend/`: tensor operations, gradients (`autograd`), and training
  helpers (`nn`, `resident_training`).
- `src/compiler/`: graph lowering (`graph`), optimization and stage planning
  (`schedule`, `program_plan`), linearization, and source generation (`kernel`).
- `src/render/`: C, LLVM IR, and assembly renderers; `src/backends/cuda/`:
  CUDA rendering, runtime, device memory, and tuning.
- `src/runtime/`: native JIT, device-first execution, traced function replay,
  and multi-output program execution.
- `src/cli/`: the `intellect` command. `main.cpp` dispatches commands;
  `source_runner.*` compiles, caches, and runs C++ files with the toolchain
  CMake records in `intellect.toml` (`cmake/SourceRunner.cmake`);
  `source_capture.*` holds the capture hooks the library calls.
- `src/viz/`: tracing and the embedded viewer. Edit `viewer.html` here;
  CMake generates its embedded header in the build tree.
- `src/support/`: helpers the library and the CLI share, such as the JSON
  parser (`json`) that reads safetensors headers and CLI metadata.
- `tests/`: suites grouped by area, with shared references in `tests/support/`.
  `examples/` contains runnable usage examples; `docs/` holds detailed contracts.

## Build and check

Run from the repository root:

```sh
cmake --preset debug -DBUILD_TESTING=ON
cmake --build --preset debug --parallel
ctest --preset debug --parallel 4
```

- Requirements: CMake 3.21+, a C++20 compiler, Python 3.9+, and GCC or clang
  for generated-code tests and native JIT execution. MSVC can build the library,
  but does not replace that runtime compiler. Clang 15+ enables LLVM tests.
- While iterating, select the affected CTest labels, for example
  `ctest --preset debug -L schedule --output-on-failure`. Use `-N` to list tests.
  Broaden coverage for shared graph, numerical, codegen, or runtime changes.
- Register tests in their area's `CMakeLists.txt` using `cmake/Testing.cmake`
  helpers. Preserve fixtures, timeouts, suite labels, and per-configuration
  artifact directories. Follow the area's existing assertion conventions.
- Use the `release` preset for performance measurements. Use `sanitize` for
  relevant host lifetime or memory checks on supported GCC/Clang Linux/macOS
  environments; it is not a Windows preset.
- Keep generated files under the build tree. Put machine-specific compiler
  paths in ignored `CMakeUserPresets.json`; do not hardcode them in shared files.
- Report checks actually run, failures, and skipped coverage. Documentation-only
  changes need link/command checks, not a full compiler build.

## Contracts to preserve

- Inputs are contiguous float32 arrays with shapes fixed at graph construction.
  Dynamic shapes, arbitrary strides, and multi-output kernels are unsupported.
  Consult [docs/api.md](docs/api.md) before changing bindings or ownership.
- Preserve documented rounding, NaN, signed-zero, and empty-tensor behavior.
  Algebraic rewrites must respect these rules; do not introduce fast math, FMA,
  or reassociation into strict paths. `Baseline` is the default schedule;
  `Default` preserves its results bit for bit. `Fast` explicitly permits the
  documented CUDA sum/mean reassociation.
- Source-only `generate()` must work without a runtime compiler, LLVM libraries,
  CUDA toolkit, or GPU. CUDA execution is opt-in, and an explicit CUDA request
  must not silently fall back to CPU. See [docs/cuda.md](docs/cuda.md).
- CUDA source tests run without CUDA enabled. NVRTC compilation tests and GPU
  tests have different prerequisites. Exit code 77 is reserved for unavailable
  prerequisites; compilation errors and incorrect numerical results must fail.
- For semantic fixes, add a regression case to the owning suite. Compiler
  changes should validate generated behavior against existing host references,
  including relevant edge cases, rather than relying only on emitted text.
- Support performance claims with reproducible before/after measurements and
  correctness checks. Record the compiler, device, shapes, and schedule; use
  [docs/benchmarks.md](docs/benchmarks.md) and existing benchmark tools.
- When intentionally changing a public contract, update its documentation and
  affected examples/tests together.

## Rules and what enforces them

Each row is a mistake that has happened at least twice. "Review only" means
nothing fails when the rule is skipped.

| Rule | Enforced by | Past mistakes |
| --- | --- | --- |
| Graph rewrites must be exact for NaN, infinities and signed zero; never rewrite `x*0`, `x-x`, `x+0` or `1/x`, and keep `x/1 -> x` ([operations](docs/operations.md#floating-point-behavior)). | `unit` (`no_unsafe_elimination`, numeric `ident_*` cases), the `c`/`asm-*`/`llvm` groups, and `schedule.structure` (division-by-one stage budget). | `fe2432a` reverted; `9465d96` reverted by `f8a824f` |
| A benchmark or example correctness check must fail when the path it checks is skipped or writes nothing. Count coverage against an independent inventory, not a self-reported total. Give each path its own output and poison it before each checked call. | Validator rejection cases in `tests/examples/test_cuda_bench.py`; `execution.source_runner` rejects unwritten finite and NaN benchmark repeats; `jit` rejects a no-op kernel through `run_poisoned` (`tests/support/poison.hpp`); `tools.runner` rejects a driver that passes fewer checks than `unit` generated; `intellect_add_test` rejects `PASS_REGULAR_EXPRESSION`, which ignores the exit code, and `EXPECT_OUTPUT` requires exit 0 and the output (`tools.cmake_helpers`). New rules: review only, so add a rejection case with each one. | `25a5e55`, `78b31ea`, `a232023` |
| Docs describe current, verified behavior and change in the same commit as the code. | Links: `zensical build --strict` on pushes to main. Content: review only. | `06ecd00`, `1d7b15a` |
| Comments explain non-obvious constraints; they don't restate the code or describe removed code. | Review only. | `1d7b15a`, `a802c97` |

## Maintaining this file

Keep instructions concrete and specific to this repository. Link to detailed
documentation instead of copying it. Update commands and paths when the project
changes. Keep task status, temporary experiments, and benchmark results out of
this file.

When a correction repeats, add a row to the table above. If the row already
exists and says review only, that repeat means the rule needs an enforcer: add
a test or check in the same change, then update the row. Drop a row once its
mistake can no longer be written.
