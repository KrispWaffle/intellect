# Item 22 prototype

This page records the original experiment and its follow-ups. The CLI is now
the documented workflow for running a C++ file; see the [quickstart](../getting-started.md)
and [current command reference](../cli.md) for supported behavior.

The goal is to explore Intellect as one command for examples, benchmark workers,
ordinary C++ programs, and user-defined kernels. This branch implements the five
core parts of TODO item 22. It is an experiment, not a merge proposal. Optional
`.ix` text graphs are outside this prototype. The follow-up adds automatic
kernel capture for ordinary C++ programs, described below.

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
The tensor compiler's numerical behavior is unchanged. The capture follow-up
adds optional callbacks at native/CUDA compilation and host execution boundaries.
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
Compiler identity is checked on cache misses. The generated manifest preserves
MSVC runtime selection and prepares its recorded Developer Prompt for compilation.
GCC and GNU-style Clang use `-MMD`; MSVC uses `/sourceDependencies`.

Cache keys include source, configuration with recorded compiler identity,
runner code, and linked libraries. Hits also validate dependency contents.
The tests change a header while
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

Before the cache follow-up below, a warm cached source-file run took a median
**859 ms**, range 852–887 ms over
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
- Add cache eviction, stronger input snapshots, and broader interruption coverage.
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
and platform-coverage limits listed above. The comment audit removed
two explanatory comments; no application behavior was changed for comment style.
Grok exploration and the bundled `deslop` and `control-cli` helpers were unavailable.
Local code tracing, direct CLI execution, and the independent review supplied
the corresponding evidence for this prototype.

## Ordinary program capture follow-up

`intellect emit examples/program_kernel.cpp` and
`intellect bench --samples 30 examples/program_kernel.cpp` now work on an
ordinary `main()` using `JitKernel::compile`, without an exported hook. The
example prints `11 22 33` in normal execution. `Kernel` and `CudaJitKernel`
host execution are covered too.

The runner force-includes a small startup declaration rather than renaming
`main`. This preserves implicit successful returns, argv, and `std::exit`.
Private environment values activate capture only in the child process and are
cleared there before it can spawn children. Compile callbacks collect source;
run callbacks repeat the actual call while its input bindings and output buffer
remain alive. Normal execution leaves the thread-local callbacks unset.
Each compiled kernel's first successful call performs a reference execution,
warmups, and timed samples. Later calls execute once with their current inputs.
The reference preserves ordinary exception handling; repeat failures are capture
errors. Reporting, comparisons, and program printing are outside the timed calls.

Both commands execute the program and its side effects. The parent redirects
program stdout to stderr, then publishes the capture only after successful exit.
Nonzero exit codes are preserved. These commands respect the program's device
and backend instead of applying graph-only overrides. Main-thread capture is the
current scope. `emit` includes native and CUDA Program stages, including resident
training. `bench` rejects Program execution, device-buffer calls, and batched
CUDA calls. Unsupported paths produce a diagnostic
instead of a partial successful report. See the CLI guide for detailed limits.

The focused tests exercise multiple kernels and calls, rebound inputs, implicit
return, `std::exit`, ordinary caught errors, unsupported execution, output files,
argument forwarding, no-kernel programs, and failed programs. Independent review
caught unnecessary headers in the forced include and incorrect handling of
ordinary caught exceptions; both were corrected.

Final verification passed 83 Debug tests with five CUDA-disabled skips, plus
all three Clang Release CLI suites. The latest CUDA Release executable captured
source and benchmark rows for ordinary CPU and GPU programs returning
`11 22 33`. An intermediate test run was invalidated by edits while it ran;
the full final run after rebuilding passed in 232.53 seconds.

Disabled capture overhead was checked against the saved main build using the
same MSVC Release/Clang C worker configuration above. Five alternating processes
per side ran each shape, with two warmups, nine samples, and 3 ms target batches.
All 540 sample batches passed reference checks; generated C was byte-identical.
The observed ranges overlap in every schedule. These measurements resolve no
regression; they do not prove equivalence.

| Shape and schedule | Main median (range), microseconds | Capture-capable median (range), microseconds |
| --- | --- | --- |
| 1x1x1 scalar | 0.268213 (0.261987-0.277490) | 0.264087 (0.263159-0.276196) |
| 1x1x1 block4 | 0.269629 (0.262695-0.276953) | 0.267749 (0.263184-0.278613) |
| 1x1x1 block8 | 0.267529 (0.261572-0.276245) | 0.263477 (0.263208-0.275513) |
| 64x64x64 scalar | 108.281 (107.807-108.482) | 109.811 (108.164-110.800) |
| 64x64x64 block4 | 105.925 (105.175-106.526) | 105.475 (104.989-105.579) |
| 64x64x64 block8 | 105.904 (105.611-107.726) | 105.304 (104.796-105.710) |

Whole-process medians were 3048/3046 ms for main/prototype on the tiny shape
and 3091/3108 ms on the larger shape. Ranges also overlap: 3019-3197/3037-3080
ms and 3087-3116/3103-3134 ms. Those paths include compilation and validation.
Initial machine load was 34% after our builds/tests ended; alternating order
limits drift bias but does not remove external noise. A separate tiny-workload
CPU profile observed a median 0.928 busy cores during active intervals,
consistent with the sequential host call loop. The one-element case stresses
allocation and call overhead rather than useful arithmetic; the larger case
uses the same compute-bound kernel as the initial comparison. No causal speed
claim is made from these samples. The overlay remained enabled.

Local raw CSV, emitted source, and summaries are in
`build/todo22/capture-perf-1x1x1` and `capture-perf-64x64x64`; the runner is
`build/todo22/measure_capture.py`. The separate profile and validation logs
use the `capture-` prefix in that directory. `/benchmark-checklist` was applied
before capture and reporting.

## Automatic build setup follow-up

Fresh configurations find GCC/Clang on PATH and LLVM in the standard Windows
installation directories. Compiler overrides remain available, but ordinary
Windows users no longer need to supply two absolute LLVM paths. Test compiler
discovery uses the same search locations.

CUDA defaults to `AUTO`. It enables the runtime when the toolkit, development
libraries, matching NVRTC DLLs on Windows, and a real NVIDIA driver runtime
are present. Missing prerequisites produce a CPU-only build with a reason in
the configure output. Explicit `ON` remains strict about toolkit prerequisites
and permits toolkit-only deployment builds; `OFF` always disables support.
Programs still choose their execution device explicitly. The resolved build
capability is recorded separately from the policy for benchmark tooling.

Validation used a new Release build with Clang removed from PATH and no JIT or
CUDA options. CMake found LLVM and CUDA 13.3, and both ordinary CPU and GPU
programs returned `11 22 33`. A fresh configure with toolkit discovery disabled
selected CPU-only operation and still found both test compilers. Nine affected
CTest suites passed. Focused configure fixtures cover missing/partial toolkits,
missing driver runtimes, Unix driver stubs, missing NVRTC DLLs, AUTO reconfigure,
explicit overrides, and standard-directory compiler discovery. Existing cached
choices remain intact; old build directories can opt into AUTO explicitly.

## Direct visualization option

`intellect program.cpp --viz` now enables the existing viewer without shell
environment setup. The option also works before the target, with built-in
kernels and examples, and with the legacy CLI. `--no-viz` overrides an inherited
enabled value. Parsing stops at `--`; a separator after the target still reaches
the program. The CLI sets its own environment before dispatch, so compiled
source programs inherit the setting without changes to the runner or viewer.
With `emit` or `bench`, the flag requires `VIZ_PATH` so the viewer cannot block
program exit and prevent the runner from publishing its capture.

Six affected MSVC Debug tests passed, including the source runner, CLI suites,
visualization suite, and the required unit fixture. All three Clang Release CLI
suites passed. The rebuilt CUDA Release executable produced a trace from an
ordinary C++ program and served a built-in kernel's viewer and JSON over HTTP.
Regression checks cover argument forwarding, option-value collisions, invalid
values, repeated flags, environment overrides, and the literal argument boundary.
This changes command parsing only; no new performance comparison was needed.
The final `--viz` and `--no-viz` spellings passed the three MSVC Debug CLI suites
and the CUDA Release viewer and C++ program checks again.

## Resident capture and cached startup follow-up

This follow-up makes `emit` work with resident training, limits `bench` to one
row per compiled kernel, and removes compiler setup from valid cached launches.

Native `ProgramModule` reports its generated stages after successful module
loading. CUDA `ProgramAccess::compile_stage` reports each compiled stage too.
The unsupported callback is active only in benchmark mode, where repeating
resident steps would mutate training state.

Model the Domain keeps the sampled flag in each native or CUDA kernel's owned
implementation. Moves preserve it; a new compilation starts unsampled. The
first successful call supplies the reference, warmups, and samples. An ordinary
first-call exception leaves the kernel eligible for a later call. Sampling
copies the name and backend before execution because CUDA tuning can replace
the generated kernel on that first call.

Independent review found that repeats could pass without writing output left
by the reference call. Each warmup and sample now starts with a value different
from its expected element, including when that element is NaN. Poisoning stays
outside timing. Rejection fixtures cover unwritten finite and NaN outputs.
The CUDA Program rejection now lives at Program construction, so an empty stage
list cannot bypass it. Tests also cover device-buffer and batched calls under
both capture modes. Windows source tests remove Developer Prompt header and
library variables before testing both misses and hits.

The runner hashes source, manifest, libraries, its own implementation, and cached
dependencies before invoking the compiler. A miss prepares MSVC and verifies
the recorded compiler identity. Both paths launch the executable with the same
inherited environment plus compiler and CUDA runtime directories on PATH.
Changing the toolchain or include search paths still requires reconfiguration.

The new fixtures in `tests/execution/source_capture_*.cpp` exercise resident
stage capture, ownership changes, rebinding, failed first calls, unused kernels,
and first-run CUDA tuning. Stage coverage is checked against the execution plan.
Native invocation markers and CUDA replay counts detect extra calls. Native
and CUDA kernel output buffers are poisoned before checked calls. Cache tests
remove the compiler and MSVC setup script after publication, then verify that
hits run and misses fail.

`examples/linear_regression.cpp` produced 612 CSV rows before this change with
`--warmups 0 --samples 1`. It now produces four rows under both those options
and the defaults. Both benchmark runs matched ordinary execution's complete
printed output and recovered the expected weights.

Validation passed the full MSVC Debug suite with 85 passes and five CUDA-disabled
skips. Clang Release passed all three CLI suites and the native JIT suite.
Its first JIT run lacked the sleeper test executable; building that prerequisite
and rerunning the suite passed. Seven CUDA Release tests passed, including source
capture, Program execution, device-first execution, and resident training with
direct launches, graphs, and stage timing. No NVIDIA overlay or running viewer
was closed. The Release build retains the existing LNK4098 runtime-library warning.
After the review fixes, the three CLI suites passed again under both MSVC Debug
and Clang Release, and all seven affected CUDA tests passed again.

### Cached startup measurement

Warm cached launches are faster. Ten alternating processes per side compared
the runner saved from `458dc38` with this runner, using the same Release manifest,
libraries, sources, and Python executable. Both caches were warmed and every
timed process reported a cache hit, exited successfully, and printed the exact
expected output. The JIT program also checked all three sums against `11 22 33`.
There were zero failures across the 40 paired samples and 20 current-CLI samples.

| Program and invocation | Before median and range, ms | After median and range, ms |
| --- | --- | --- |
| Minimal program, Python runner process | 794.54, 787.81-807.11 | 97.31, 96.48-100.02 |
| Three-element addition with native JIT, Python runner process | 899.52, 885.51-916.66 | 204.16, 199.73-206.87 |
| Minimal program, complete current CLI process | Not measured | 108.62, 107.07-110.68 |
| Addition program, complete current CLI process | Not measured | 217.49, 211.39-223.29 |

The paired times include Python startup, cache hashing, and program execution.
They exclude the native CLI dispatcher. The last two rows measure that complete
current command separately, also over ten runs. This isolates the runner change
against the preceding PR revision; main does not provide this source runner.

Separate profiles, excluded from timing, put 676 ms in MSVC environment setup
before the change. The minimal program's runner profile fell from 750 to 61 ms,
with 54 ms still spent reading and hashing build inputs and dependencies. For
the addition program, the new profile spent 79 ms hashing and 91 ms executing
the program, which performs its own native JIT work. The roughly 700 ms saved
per launch agrees with removing environment setup and compiler probing.
Explain the Number kept those profiles separate from the timed samples.

The machine was a Ryzen 7 7800X3D with 16 logical processors. Initial CPU load
was 11%; alternating sides limits drift but does not eliminate background noise.
The toolchain was MSVC 19.44.35229, Python 3.15.2, and Clang 23.1.4 for native JIT.
CUDA support was enabled with toolkit 13.3. All work ran outside the nightly
benchmark window. `/benchmark-checklist` was applied before reporting.

Local evidence is under `build/todo22/capture-fixes`. `measure_startup.py` takes
`--before`, `--after`, `--config`, `--source`, `--cli`, `--out`, and `--runs`.
`startup-final` and `kernel-startup-final` contain all samples and separate
profiles. `linear-after-*.csv` and `linear-after-output.txt` retain the training
checks. The cache still needs eviction, stronger snapshots against concurrent
edits, and packaging and platform work before this prototype is mergeable.

## Inspect, profile, and doctor follow-up

The approved follow-up makes ordinary C++ programs easier to inspect, profile,
and diagnose. It adds these commands and keeps separate emitted files outside
the scope:

```sh
intellect inspect examples/linear_regression.cpp
intellect emit --kernel 2 --output selected.c examples/linear_regression.cpp
intellect bench --kernel 3 examples/linear_regression.cpp
intellect profile examples/linear_regression.cpp
intellect doctor
```

Model the Domain led to one ID per successful compiled instance. Generating one
artifact and compiling it twice produces two IDs. Moving or rebinding keeps the
ID. IDs are assigned in compilation order, including unused kernels, and shared
by inspection, emission, benchmarking, profiling, and viewer metadata. Graph IDs
remain separate. This preserves the existing once-per-instance benchmark
contract. A generated-artifact ID would have merged distinct compilations.

Profiling adds counters and wall-clock durations at existing execution boundaries.
It never repeats or poisons a call. Standalone kernels, native Program stages,
Program executors, and resident training steps have distinct row kinds. The
durations are inclusive; summing different kinds would count nested work twice.
CUDA Program timing stays aggregate so profiling preserves graph replay and
stage-timing settings. Memory grows with compilations, not calls, and the viewer's
event cap does not truncate profile totals.

The Laziness Protocol kept the generated-manifest checks in the Python runner
and reused the native JIT's actual compiler resolver for `doctor`. The diagnostic
queries the recorded source compiler's version, checks build inputs, and reports
CUDA availability and cache location. It does not compile a probe, prepare
`vcvarsall`, create the cache, or launch the viewer. Optional CUDA and LLVM
failures do not fail a usable native C setup.

The changes are concentrated in `src/main.cpp`, `src/cli_kernel.cpp`,
`scripts/run_source.py`, `src/source_capture.*`, native/CUDA JIT entry points,
Program/resident execution boundaries, and the viewer's compilation-ID metadata.
The source runner and built-in graph CLI share inspection formatting.
`tests/execution/test_cli_tools.py` and its fixtures cover the new boundaries;
the CUDA capture suite adds passive profiling checks. README, CLI, viewer, and
testing documentation describe the same contracts.

The full MSVC Debug suite completed with 86 passes and five CUDA-disabled skips
out of 91 tests. After the final review fixes, the affected suites passed again:
five Debug tests, four Clang Release tests, and five CUDA Release tests including
their fixture. Earlier broader runs also covered native JIT, CUDA execution,
Program execution, and resident training. The strict documentation build passed.
The CUDA linker retains its existing `LNK4098` warning. The full GPU suite and
GCC/Linux/macOS were not run for this follow-up.

The installed PATH command was exercised from a normal shell. Inspection found
four compiled kernels in `examples/linear_regression.cpp`; profiling reported
300, 300, 11, and 1 successful calls, totaling 612. Its program output exactly
matched ordinary execution. Selecting kernel 2 emitted C that passed Clang's
syntax check. The regression fixtures also verify caught failures, failed
compilation without an ID, duplicate compilations, moves, rebinding, mixed
resident/standalone selection, and worker-thread exclusions. A 250,007-call
fixture checks every result and proves profiling neither replays calls nor stops
counting at the viewer's event limit. CUDA cases preserve graph replay counts,
first-run tuning, device-buffer calls, and batched execution.

### Disabled-profile performance

`/benchmark-checklist` was applied to these measurements. The hypothesis was that
disabled profiling would not produce a resolved regression in native whole-call
latency. Five processes per revision ran in alternating order, with no concurrent
builds or tests. Each process used two warmups and nine samples per schedule,
targeting 3 ms batches capped at 4,096 calls. The existing CPU schedule worker
checked all three schedules against its independent host reference, with 27 timed
samples per process and identical generated C hashes between revisions.

Main was the unchanged current local `350846f31e63364aacf0cca8c14adcf5a37fc42a`,
archived and built under this worktree's build directory. Before was the saved
Release executable from `1c41b25148fbcd714c89b1c69b3107c14372147a`. After was this
follow-up's rebuilt Release executable. Main lacks the custom `--matmul` option,
so the shared `matmul-9x21x13` case compares all three revisions; the other shapes
compare the two prototype revisions. These are MSVC 19.44.35229 Release hosts
using Clang 23.1.4 generated C, strict float32 arithmetic, and the worker's
Baseline scalar and forced block-4/block-8 schedules. Main was built CPU-only;
the prototype binaries include CUDA 13.3, although these measurements use CPU.

Times below are microseconds per public call: median of five process medians,
with the minimum and maximum of those medians in parentheses. They include input
validation, scratch allocation, and execution, but exclude code generation,
compilation, warmups, and correctness checks. Ranges are not confidence intervals.

| Matrix shape / schedule | Main, us | Before, us | After, us |
| --- | --- | --- | --- |
| 9x21x13 / scalar | 1.3126 (1.3097-1.3393) | 1.3105 (1.3099-1.3349) | 1.3138 (1.3122-1.3231) |
| 9x21x13 / block4 | 1.2678 (1.2649-1.2903) | 1.2710 (1.2658-1.2854) | 1.2682 (1.2653-1.2692) |
| 9x21x13 / block8 | 1.3334 (1.3275-1.3665) | 1.3362 (1.3311-1.3461) | 1.3337 (1.3324-1.3385) |
| 1x1x1 / scalar | Not measured | 0.2867 (0.2696-0.2883) | 0.2813 (0.2665-0.2937) |
| 1x1x1 / block4 | Not measured | 0.2744 (0.2727-0.2882) | 0.2906 (0.2643-0.2940) |
| 1x1x1 / block8 | Not measured | 0.2827 (0.2664-0.2884) | 0.2827 (0.2691-0.2946) |
| 64x64x64 / scalar | Not measured | 107.9346 (107.8148-108.3071) | 108.1333 (107.7111-108.8821) |
| 64x64x64 / block4 | Not measured | 105.4615 (105.2345-105.4857) | 105.1607 (104.9333-105.5963) |
| 64x64x64 / block8 | Not measured | 105.4889 (105.3115-105.8786) | 105.3759 (104.8889-105.7679) |

The matrix call-time ranges overlap for every schedule. This experiment did not
resolve a regression there; it does not establish zero overhead. Whole-process
medians for the common case were 3,602 ms main, 3,604 ms before, and 3,653 ms after,
with ranges of 3,594-3,638, 3,590-3,648, and 3,632-3,680 ms. Those include the
worker's compilation and verification work, so they are not kernel latency.

A second worker exercised three-stage native resident SGD, with a constant
gradient that decrements a scalar by exactly one. Each process checked both the
loss and downloaded state after 100 warmups and each of fifteen 10,000-step
batches. Five alternating processes per side verified 150,000 timed updates each.
The median was **0.2961 us on main versus 0.3136 us after**, about **5.9% slower**,
with ranges 0.2934-0.3091 and 0.2972-0.3222 us. Whole-process medians were 132.7 and
138.5 ms. This small workload exposes wrapper costs; the new disabled hook checks
are on the Program, stage, and resident paths. The comparison spans other branch
changes as well and does not isolate their individual cost. The increase remains
a merge consideration, even though the process ranges overlap.

The resident source comparison initially rejected the per-process randomized
export names. After normalizing only that symbol prefix, generated C matched
across every process. Raw artifacts and the rejected check remain available.
No numerical or operation differences were normalized away.

The machine was a Ryzen 7 7800X3D with eight cores and sixteen logical processors.
CPU load was 3% before and 2% after; affinity was not pinned and user background
processes were left running. A separate excluded process-CPU sample observed
about 0.93 of one core during active intervals, consistent with the worker's
synchronous call loop. Tiny kernels expose wrapper overhead; the larger matrix
spends more time in arithmetic. These observations do not establish a hardware
counter-level bottleneck. All work ran outside the nightly benchmark window,
and the NVIDIA overlay was untouched.

Local reproducibility artifacts are under `build/todo22/cli-tools`: `measure.py`
accepts `9x21x13`, `1x1x1`, or `64x64x64`; `measure_resident.py` drives the separately
built resident workers. The `perf-*` and `resident-perf-final` directories contain
settings, generated sources, correctness results, raw samples, and summaries.
`measurement-plan.md`, the machine snapshots, binary hashes, and the separate
CPU sample record the setup. `performance.html` presents the comparisons.

Before merging, capture still needs a decision about worker threads, stable
identifiers across different execution paths, and packaging outside a build tree.
Current capture is main-thread only, including compilation. Profile timings are
observations with per-call instrumentation overhead. Program stage ranges rely
on their current consecutive compilation order. CUDA Program stage times and
empty Programs are not reported individually. These limits are explicit in the
[CLI guide](../cli.md).

## Hotspots and source locations follow-up

`intellect profile program.cpp --viz` now prints the profile and then serves
the viewer's **Profiler** tab on its **Timeline** view. The **Hotspots** view
ranks each profile section by total time and links each row to the kernel's
graph and generated code. Reports
name the line that compiled each kernel.

Choices:

- **Source locations use `std::source_location`.** The public compile
  functions take a defaulted final parameter. A thread-local guard keeps the
  outermost public call, so `Optimizer::compile`, resident training, and
  `jit()` report the user's line rather than library code. Walking the stack
  would have needed debug information and per-platform symbolization. The
  parameter changes those functions' types, so taking their address with
  `&Kernel::compile` now needs the new signature.
- **The CSV gains a final `source` column** for `inspect`, `profile`, and
  `bench`. Readers that select columns by name keep working; readers that
  compare whole headers or count columns need the new column.
- **The profile travels inside the viz trace.** The capture library writes the
  trace at exit with its aggregate rows, keyed by kernel ID, in microseconds.
  The viewer maps rows to entries through `compiled_ids`. The ranking therefore
  covers every call, independent of the 250,000-event timeline limit.
- **The CLI serves after the report.** A program serving at exit would block
  before the runner printed its output, which is why `--viz` previously
  required `VIZ_PATH` for these commands. The CLI now collects the trace in a
  temporary file, deletes it, then serves it from memory. Built-in targets
  already printed before their exit-time server; they now flush first.
- **The terminal profile is sorted slowest first** within each section; CSV
  keeps ID order for scripts.

Verification: on the Windows MSVC debug build, `ctest -L "cli|viz"` passed all
10 tests, including the new `viz.profile` Node.js check of row mapping and
ranking. `execution.cli_tools` checks source columns against fixture line
numbers, nested public calls, slowest-first ordering, and the trace profile
against the CSV. It also fetches the served viewer and checks that its
temporary trace was removed. Headless Edge rendered a 64x64 demo trace with the
Hotspots view selected and a kernel card showing its source and profile rows.
Compilation performs one extra thread-local store and, under the CLI, one
working-directory lookup. Each call of a `jit()` function also checks and sets
that thread-local; other execution paths are unchanged. No performance
measurement was taken for this follow-up.

## PR review and discovery commands

The README and quickstart now lead with `intellect program.cpp`. File execution
still needs Python, the recorded C++ toolchain, and the source/build tree;
this change does not create a relocatable installation.

`list` now exposes `cache`, `devices`, and `trace FILE`.
Trace inspection reads saved JSON or viewer HTML without rerunning the program.
Cache inspection is read-only, reports recorded-input validity and disk usage,
and retains metadata for superseded artifacts. Plain device discovery queries
prerequisites without compiling a probe. `list devices --probe` (or `--p`)
also compiles and checks a fixed three-element expression on each discovered
CPU backend and CUDA device, reporting success or failure for each. Native probe
files are removed afterwards; CUDA may populate the driver cache.
Reference information remains in
[operations](../operations.md), [gradients and training](../api.md#gradients-and-training),
and [performance schedules](../performance.md).

The review found and fixed five issues:

- Malformed cache indexes could raise Python exceptions instead of rebuilding.
- A deleted cached executable could not be rebuilt into its existing artifact
  directory. Rebuilds now publish into their own directory before replacing the index.
- Custom C++ numeric locales corrupted report numbers and shape formatting.
- Benchmark repeat checking accepted changes between negative and positive zero.
- CUDA `run_device()` omitted caught output-buffer validation failures from profiles.

Verification on Windows: the full MSVC Debug run covered 95 tests, with five
CUDA-disabled skips. The new signed-zero fixture initially expected a portable
exit code from an uncaught exception; after making the fixture catch that
exception, its owning suite passed again, leaving 90 passing tests and five skips.
The six focused CUDA Release checks also passed after that fixture correction,
including the GPU prerequisite and source-capture paths. The strict documentation
build passed. The existing CUDA LNK4098 warning remains. The full GPU suite and
Linux/macOS were not run for this follow-up, and no new performance measurement
was made. The earlier resident-loop overhead observation still applies.

## Native runner and merge work follow-up

This follow-up resolves the rough edges listed above.

- **Python is gone from the CLI.** `src/source_runner.*` replaces
  `scripts/run_source.py`. Small helpers parse JSON, compute SHA-256, run child
  processes, and read object symbol tables (COFF including `/bigobj`, ELF, and
  64-bit Mach-O) instead of calling `nm` or `link /dump`. Python remains a test
  dependency only.
- **Distribution.** `intellect.toml` now sits beside the executable. `cmake
  --install` writes a tree whose manifest locates libraries and headers relative
  to itself; `execution.install` installs, moves, and runs from it. The cache
  moved to the user cache directory, because an installed `bin/` may be read-only.
- **Cache.** Each new build of a file replaces that file's earlier builds;
  `INTELLECT_CACHE_MAX_MB` (default 2048) removes the least recently used
  programs; `intellect cache clean` empties it. Linked libraries are compared by
  size and modification time rather than hashed, because Debug libraries reach
  73 MB. Sources, headers, and the manifest are still hashed.
- **Snapshots.** A preprocessor pass lists and hashes every input before
  compilation, and the build compares them afterwards. The timestamp-restoring
  edit described earlier now fails the build; the regression edits a header
  while a gated compiler waits.
- **Interruption.** Ctrl+C stops the compiler (a Windows job object, or the
  terminal's process group), removes its scratch directory, and exits 130.
  Scratch directories left by a killed CLI are removed by a later build once an
  hour old. Both paths are tested.
- **Toolchains.** AppleClang uses the Clang path. clang-cl uses MSVC options with
  make-rule dependencies through `/clang:`, because it ignores
  `/sourceDependencies`. A clang-cl NMake Release build passed the five CLI
  suites. AppleClang, GCC, and Linux were not run: the existing Linux CI
  (GCC 13, Clang 18, sanitizers) covers the CLI suites when dispatched, and no
  macOS job exists.
- **Windows arguments and paths.** An application manifest gives the CLI a UTF-8
  code page and long-path awareness. Unicode file names and arguments are tested.
  With `LongPathsEnabled` off, MSVC cannot open paths over 260 characters even
  with a `\?\` prefix, so the CLI reports the limit instead.
- **Usage requirements.** CMake derives link inputs from the libraries'
  `INTERFACE_LINK_LIBRARIES` and compile requirements from their transitive
  interface properties, including sanitizer flags, instead of a hand-kept list.
- **Examples.** The embedded tasks are removed; examples build once as standalone
  programs and run as `intellect examples/<name>.cpp`. Under `add_subdirectory()`,
  `INTELLECT_BUILD_CLI` defaults off, so consumers build only the library.
- **CUDA warning.** `cuda.lib` names `LIBCMT`; `CUDA::cuda_driver` now carries
  `/NODEFAULTLIB:LIBCMT` unless the target selects that runtime. Parallel NVRTC
  DLL copies into one directory, which failed intermittently, now run once per
  directory.

Measurements used MSVC 19.44.35229 Release, CUDA 13.3, and a Ryzen 7 7800X3D,
comparing `main` at `ec091a1` with this branch. The CLI executable shrank from
2,489,344 to 1,550,848 bytes. Warm cached launches alternated between the two
CLIs, 15 runs each, every one checked for the expected output:

| Program | Main median (range), ms | Native median (range), ms |
| --- | --- | --- |
| `int main() {}` | 111.76 (109.94–121.45) | 43.06 (41.04–48.71) |
| `examples/simple.cpp` (JIT kernel) | 225.88 (220.98–232.37) | 158.75 (154.20–166.06) |

The roughly 68 ms saved is Python startup and hashing; the program's own JIT
work is unchanged. A cache miss adds one preprocessor pass.

Verification on Windows: the complete Release suite with
`INTELLECT_REQUIRE_CUDA_TESTS=ON` ran all 117 tests, including the 24 hardware
tests, on an RTX 5070 with driver 610.88; none skipped. The cache size-limit case
then failed because Release programs fit under its limit; its programs now carry
2 MiB of data, and it passes in Debug and Release. `tools.suite_policy` fails on
`execution.list_devices`, as it does on `main`. The full MSVC Debug suite passed
apart from that check and benchmark freshness checks invalidated by edits during
the run, which passed after rebuilding. Neither build reports LNK4098.

Review of PR #28 found four defects, each now covered by a regression in
`execution.source_runner`: make-rule `$$` escapes collapsed repeatedly, so a
header named `pair$$.hpp` went untracked; Windows `clang++` received MSVC
options because the manifest confused the MSVC ABI with MSVC syntax; a
header-only rebuild left its replaced build outside the cache budget; and on
POSIX, a closed stdin let the compiler log take descriptor 0. The fixed CLI
passed the CLI suites with MSVC Debug and Release, clang-cl, and Windows
`clang++`. The closed-stdin case runs only on Linux and macOS.
