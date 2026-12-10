# Working on intellect

intellect is a C++20 tensor compiler with native execution, optional CUDA and
WebGPU, reverse-mode gradients, and C, LLVM IR, x86-64 assembly, CUDA, and WGSL
source generation.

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

## Pull requests
- Conventional commit titles, plain language: fix(web): new threads no longer spike CPU.
- Body: the problem in a sentence or two, then how you fixed it. End with the model and harness that did the work.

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
  (`schedule`, `program_plan`), a stage's loop nest and its transformations
  (`loop_nest`), the rules that pick `Default`'s transformations (`recipe`),
  the moves a schedule search may take from a schedule (`moves`),
  linearization, and source generation (`kernel`).
- `src/render/`: C, LLVM IR, and assembly renderers; `src/backends/cuda/`:
  CUDA rendering, runtime and device memory; `src/backends/nerve/`:
  the same CUDA source run through NVIDIA's kernel module without calling the
  CUDA driver library (`abi.hpp` is the module's interface); `src/backends/webgpu/`:
  WGSL rendering, the Dawn runtime, and browser export.
- `src/runtime/`: native JIT, device-first execution, traced function replay,
  the split of a function by the devices its tensors are placed on
  (`placement`), multi-output program execution, a whole program's export as C source
  (`c_export`), and the measured schedule search (`schedule_search`). `capture_hooks.hpp` declares the hooks the library
  calls on each compile and run.
- `src/cli/`: the `intellect` command. `main.cpp` dispatches commands;
  `source_runner.*` compiles, caches, and runs C++ files with the toolchain
  CMake records in `intellect.toml` (`cmake/SourceRunner.cmake`);
  `source_capture.*` installs those hooks for `emit`, `inspect`, `profile`,
  and `bench`.
- `src/viz/`: tracing and the embedded viewer. Edit `viewer.html` here;
  CMake generates its embedded header in the build tree.
- `src/support/`: helpers the library and the CLI share, such as the JSON
  parser (`json`) that reads safetensors headers and CLI metadata.
- `tests/`: suites grouped by area, with shared references in `tests/support/`.
  `examples/` contains usage examples that run through the CLI
  (`intellect examples/basics/simple.cpp`), grouped by topic; only the workers in
  `examples/benchmarks/` are CMake targets. `docs/` holds detailed contracts.

## Build and check

Run from the repository root:

```sh
cmake --preset debug -DBUILD_TESTING=ON
cmake --build --preset debug --parallel
ctest --preset debug --parallel 4
```

- Requirements: CMake 3.21+, a C++20 compiler, Python 3.9+, and clang for
  generated-code tests and native JIT execution. GCC and MSVC can build the
  library, but do not replace that runtime compiler. Clang 15+ enables LLVM tests.
- Before you test, read [the verify skill](.claude/skills/verify/SKILL.md). It
  maps changed paths to CTest labels and gives the commands for a machine other
  agents share, the configure switches that turn skips into failures, the known
  test traps, and what a pull request's Verification section says.
- Run the full suite once per pull request, on its final head. Don't run it for
  a baseline on main, for each commit, or again after a rebase or review fix
  that the affected labels cover. In a stack, run it on the top branch only.
- Run `hardware` tests only when the change touches a CUDA or WebGPU path, and
  in the final full run. Run one GPU job at a time on a machine: wrap the whole
  `ctest` run in the GPU lock. On the RTX 3060 Ti and the RTX 5070 a run's GPU
  tests hold the GPU for nearly all of it, so two worktrees sharing it only
  finished later, and more tests on the GPU at once slowed each other and ran
  it out of memory ([testing](docs/testing.md#the-gpu-lock)).
- Benchmark only while nothing else is building, testing, or using the GPU on
  the machine, and fix the number of rounds before starting. If the machine
  stays busy, report the number as unmeasured instead of adding rounds.
- After you merge to `main`, record a benchmark suite run of it on each machine
  you can reach, so the benchmark page shows the merge: `intellect bench --suite`
  from a clean checkout of `main` and a `release` build of it, with
  `INTELLECT_BENCH_HISTORY=~/intellect-bench-history`
  ([command and setup](docs/cli.md#benchmark-suite)). The run pushes itself to
  the `bench-history` branch and rebuilds the page. Record `main` only: a run
  names its commit but not its branch, so a branch head would sit on `main`'s
  line. Exit 75 recorded nothing, so run it again in a quiet window.
- Give every background test or benchmark command a `timeout`, and wait for it
  to finish instead of polling its log in a `sleep` loop. A command that runs
  well past its expected time is hung, so check it.
- Treat a flaky test as a bug: don't rerun it until it passes, and don't add
  sleeps or retries. Find the cause, or delete the test and record why. A
  known cause with a documented fix, such as the stale benchmark binary after
  editing `src/` mid-run, is not flakiness.
- After three failed fix attempts on the same check, stop and bring in the
  developer with what you tried.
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

- Inputs are contiguous arrays with shapes fixed at graph construction. They
  hold float32, or f16, bf16, u8, u4, e2m1, e4m3 or e8m0 that every kernel
  load widens exactly to float32; all arithmetic is float32. A backend that cannot load a narrow
  input refuses it at `generate()` and never widens it on the host.
  Dynamic shapes, arbitrary strides, and multi-output kernels are unsupported.
  Consult [docs/api.md](docs/api.md) before changing bindings or ownership.
- Preserve documented empty-tensor behavior.
- Source-only `generate()` must work without a runtime compiler, LLVM libraries,
  CUDA toolkit, Dawn, or GPU. CUDA and WebGPU execution are opt-in, and an
  explicit CUDA, Nerve or WebGPU request must not silently fall back to CPU. See
  [docs/cuda.md](docs/cuda.md), [docs/nerve.md](docs/nerve.md) and
  [docs/webgpu.md](docs/webgpu.md).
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
| A benchmark or example correctness check must fail when the path it checks is skipped or writes nothing. Count coverage against an independent inventory, not a self-reported total. Give each path its own output and poison it before each checked call. | Validator rejection cases in `tests/examples/test_cuda_bench.py`; `execution.source_runner` rejects unwritten finite and NaN benchmark repeats; `jit` rejects a no-op kernel through `run_poisoned` (`tests/support/poison.hpp`); `schedule.search.native` and `schedule.search.cuda` reject a searched plan that writes nothing or another result; `tools.runner` rejects a driver that passes fewer checks than `unit` generated, and a backend group compiled without the JIT's `-ffp-contract=off`; `execution.bench_suite` rejects a `benchmarks/suite` program that never checks, never times, times a call that writes nothing, times a training step that changes no parameter, or prints no result line, and `example.bench_suite` counts the suite's results against its own inventory; `run_ci_group.py --check` rejects a CI preset that registers no tests for a suite, such as the examples; `tools.suite_policy` rejects a Python test script that checks with `assert` but keeps running under `python -O`; `intellect_add_test` rejects `PASS_REGULAR_EXPRESSION`, which ignores the exit code, and `EXPECT_OUTPUT` requires exit 0 and the output (`tools.cmake_helpers`). New rules: review only, so add a rejection case with each one. | `25a5e55`, `78b31ea`, `a232023` |
| Docs describe current, verified behavior and change in the same commit as the code. | Links: `zensical build --strict` on pull requests (`ci.yml`) and pushes to main (`docs.yml`). Test inventory: `tools.suite_policy` rejects a registered test that `docs/testing.md` does not name. Other content: review only. | `06ecd00`, `1d7b15a` |
| Comments explain non-obvious constraints; they don't restate the code or describe removed code. | Review only. | `1d7b15a`, `a802c97` |
| Do not commit raw benchmark captures, CSVs, logs, or one-off scripts under `benchmarks/`; record ad-hoc studies as a single Markdown writeup in `benchmarks/studies/<date>-<topic>.md`. | `tools.suite_policy` rejects any file under `benchmarks/` outside `benchmarks/suite/`, `benchmarks/README.md`, and top-level `.md` files in `benchmarks/studies/`. | `6d54631` |

## Maintaining this file

Keep instructions concrete and specific to this repository. Link to detailed
documentation instead of copying it. Update commands and paths when the project
changes. Keep task status, temporary experiments, and benchmark results out of
this file.

When a correction repeats, add a row to the table above. If the row already
exists and says review only, that repeat means the rule needs an enforcer: add
a test or check in the same change, then update the row. Drop a row once its
mistake can no longer be written.
