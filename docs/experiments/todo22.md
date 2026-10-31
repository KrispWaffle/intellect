# Item 22 prototype

The goal is to explore Intellect as one command for examples, benchmark workers,
ordinary C++ programs, and user-defined kernels. This branch implements the five
core parts of TODO item 22. It is an experiment, not a merge proposal. Optional
`.ix` text graphs and capture are outside this prototype.

```powershell
build/debug/Debug/intellect.exe list
build/debug/Debug/intellect.exe run matmul
build/debug/Debug/intellect.exe examples/user_kernel.cpp
# 21 29 48 65
build/debug/Debug/intellect.exe --emit cuda emit examples/user_kernel.cpp
build/debug/Debug/intellect.exe bench cpu_schedule --help
```

For GPU execution, use the executable from a CUDA-enabled build and put
`--device cuda` before the kernel target. The [CLI reference](../cli.md)
describes command precedence, arguments, and cache locations.

## Code map and choices

| Files | Responsibility |
| --- | --- |
| `src/main.cpp` | Resolve commands, supported C++ files, and built-in targets. Preserve the old flag interface. |
| `src/cli_kernel.*` | Reuse the old graph factories, source emission, and `Kernel` execution. Add a small whole-call benchmark mode. |
| `src/tasks.*`, `cmake/Tasks.cmake` | Explicit task table and separately compiled example entry points. Keep strict floating-point flags and shared numerical references. |
| `src/kernel_entry.hpp`, `src/kernel_driver.cpp` | Type-check `TensorPtr intellect_kernel()` and link a driver for files without `main()`. |
| `scripts/run_source.py`, `cmake/SourceRunner.cmake` | Record the toolchain, compile user files, inspect object symbols, track dependencies, and publish cached executables. |
| `tests/execution/test_task_cli.py`, `test_source_runner.py` | Exercise real command routing, compiler invocations, cache invalidation, concurrent builds, and argument forwarding. |
| `examples/user_kernel.cpp` | A small matmul, bias, and ReLU kernel that runs on CPU or CUDA. |

The other example-source changes add explicit successful returns. Once CMake
renames `main`, C++ no longer supplies its implicit `return 0`.
The root CMake file and execution test registration connect the new pieces.
The existing CLI harness now accepts a positional kernel target. README and
the CLI, build, and benchmark guides describe the experiment.

The `/how` pass traced the old CLI into `generate()` and `Kernel::compile()`.
The tensor compiler and execution implementations did not need changes.
The native dispatcher calls embedded tasks directly, once per process.
Standalone examples remain available because existing capture scripts expect
executable paths. `matmul_bench_aot` is unchanged apart from its shared source's
explicit return.

Two designs were considered. A native runner could share process code with the
JIT, but would also need manifest parsing, hashing, dependency parsing, and a
new inherited-stdio process mode. The selected Python helper keeps those
concerns outside the tensor library and uses only the standard library.
It requires Python 3.9+ only for C++ file targets. The independent architecture
review preferred the native design for distribution; that remains a reasonable
merge-time choice.

Model the Domain led to the explicit task table. The Laziness Protocol led to
reusing example entry points and the existing kernel executor. Prove It Works
led to compiling and running real user files rather than testing parser output
alone. Explain the Number led to separate correctness checks, alternating
benchmark processes, and profiling outside the reported samples.

The compiler's object symbols identify programs and kernels. Source text is
never searched for `main`. Programs receive their trailing arguments unchanged.
Kernel factories have no arguments, so kernel targets reject a trailing tail.
Compiler identity is checked on every file invocation. The generated manifest
preserves MSVC runtime selection and prepares its recorded Developer Prompt.
GCC and GNU-style Clang use `-MMD`; MSVC uses `/sourceDependencies`.

Cache identity includes source, configuration, compiler identity, runner code,
linked libraries, and dependency contents. The tests change a header while
preserving its size and timestamp. Publication uses immutable directories and
an atomic index replacement. Ordinary concurrent input edits are rejected
before publication. An edit that also restores a header's timestamp during
compilation still needs stronger snapshot handling before production use.

## Verification

The final MSVC Debug build passed the existing suite and the new checks:

- **83 passed, 5 skipped, 0 failed** across 88 registered tests.
- The five skips are CUDA examples in the CPU-only build. CUDA source tests ran.
- Clang 23.1.4 Release passed all three focused CLI tests on Windows.
- Concurrent source builds, special-character header paths, header invalidation,
  compiler identity mismatch, compile failures, and incompatible hooks were checked.
- Ordinary programs preserved empty arguments, spaces, quotes, backslashes,
  shell-looking text, and exit code 23.
- A separate CUDA-enabled Release build ran `user_kernel.cpp` on CPU and an
  RTX 5070. Both returned `21 29 48 65`. CUDA source emission also passed.

The host build used MSVC 19.44.35229, Python 3.15.2, and Clang 23.1.4 for JIT
and generated-code tests. GPU checks used CUDA 13.3.73 and driver 610.88.
The CUDA build emitted an LNK4098 runtime-library warning; the checked commands
completed successfully. The complete CUDA hardware suite was not run.
GCC, Linux, macOS, and sanitizers were not tested on this Windows machine.

An earlier full run failed two benchmark freshness checks after CLI sources
changed during verification. Both targets were relinked. The final complete
run above passed those checks and took 243 seconds.

Local evidence is under `build/todo22/`: `test-debug-final.log`,
`debug-final.xml`, `test-clang-final.log`, `cuda-demo.txt`, and `decisions.tsv`.
Builds, tests, and measurements ran outside 21:35–22:45 Pacific. The NVIDIA
overlay was left alone.

## Measurements

No measurable kernel performance change was resolved in this capture.
The comparison used `main` at `06da6e67d430938318b8fe49f807e4d6dffab559`,
built before edits, against the prototype. Both used MSVC Release, CUDA disabled,
the same Clang JIT, and a Ryzen 7 7800X3D with 8 cores and 16 logical processors.

The workload was `[64,64] * [64,64]`, seed 20261018, C backend, with explicit
scalar, block4, and block8 schedules. Each process used two warmups, nine checked
samples, and 3 ms target batches, plus the worker's untimed special-value checks.
Five processes per side alternated order. Values below are medians of process
medians; parentheses contain the observed minimum and maximum, not confidence
intervals.

| Whole-call latency | Main, microseconds | Prototype, microseconds |
| --- | --- | --- |
| Scalar | 108.231 (108.015–110.824) | 110.197 (108.200–118.236) |
| Block4 | 106.303 (105.417–108.443) | 105.426 (105.290–106.146) |
| Block8 | 106.117 (104.832–107.832) | 105.515 (105.276–105.836) |

All 270 timed batches passed their existing host-reference checks. Every output
had 4096 elements, and all three generated C files were byte-identical across
revisions and processes. A separate longer run's CPU counters showed roughly
one busy core during active intervals, consistent with the unchanged sequential
native kernel loops. Initial system load was 13%; our builds and tests had
finished, and process order was alternated to reduce drift bias.

The complete benchmark process took a median 3103 ms on main and 3097 ms in the
prototype. Their ranges were 3102–3112 ms and 3086–3151 ms. Compilation and the
worker's additional correctness checks dominate that end-to-end path.

Twenty-five alternating source-emission launches per side produced identical
output bytes. Median process time was 4.04 ms on main and 4.48 ms in the prototype,
with ranges 3.79–6.99 ms and 4.13–5.15 ms. This capture does not establish a
startup regression. The executable did grow from 943,616 to 2,124,288 bytes.

A warm cached source-file run took a median **859 ms**, range 852–887 ms over
five runs. Every run reported a cache hit and returned the expected values.
A separate warm-cache profile spent 0.638 of 0.843 seconds in
`compiler_environment`, mostly waiting for `vcvarsall`; hashing took 0.072 seconds.
Those profiled times are explanatory and are excluded from the reported samples.

The existing worker commands were:

```powershell
build/main/examples/Release/cpu_schedule_bench.exe --backend c --matmul 64x64x64 --warmups 2 --samples 9 --batch-ms 3 --suite smoke
build/release/Release/intellect.exe bench cpu_schedule --backend c --matmul 64x64x64 --warmups 2 --samples 9 --batch-ms 3 --suite smoke
```

`build/todo22/measure.py` contains the local comparison and validation script.
Its `measurements/summary.json`, per-process CSV files, generated C files, and
profile reports retain the raw evidence. `/benchmark-checklist` was applied
before measurement and reporting. No GPU speed claim is made.

## Rough edges and merge work

- Decide how to distribute the source runner. Its Python executable, helper,
  manifest, and libraries currently use absolute build-tree paths.
- Cache the MSVC environment safely to reduce warm-run overhead. Add cache
  eviction, stronger input snapshots, and broader interruption coverage.
- Add GCC/Linux CI and decide whether to implement AppleClang and clang-cl.
  The prototype rejects those two file-runner toolchains explicitly.
- Handle Windows Unicode arguments and longer paths beyond the tested cases.
- Derive more toolchain usage requirements instead of maintaining a link list.
- Avoid compiling examples twice. Migrate benchmark capture scripts to command
  prefixes before removing standalone targets. Review task initialization and
  the larger default binary, including use through `add_subdirectory()`.
- Resolve the CUDA SDK runtime-library warning and run the complete GPU suite.

The independent Claude Opus 5.5 review found the portability and argument-boundary
issues fixed in this branch. Its remaining concerns are the packaging, cache,
startup, and platform-coverage limits listed above. The comment audit removed
two explanatory comments; no application behavior was changed for comment style.
Grok exploration and the bundled `deslop` and `control-cli` helpers were unavailable.
Local code tracing, direct CLI execution, and the independent review supplied
the corresponding evidence for this prototype.
