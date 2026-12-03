# Tests

The test suite lives in `tests/`, one directory per area. Each directory owns
its test programs, its scripts and a `CMakeLists.txt` that registers them with
CTest. [Build and test](building.md) covers toolchains and configure options;
this page covers what the suite contains, how to pick parts of it and how to
add to it.

```sh
cmake --preset debug
cmake --build --preset debug --parallel
ctest --preset debug --parallel 4            # everything
ctest --preset debug -L codegen              # one area
ctest --preset debug -R '^deep\.'            # by name
```

## Layout

| Directory | Owns | CTest names |
|---|---|---|
| `tests/support/` | Shared C++ code: `check.hpp`, host references, the numeric and schedule corpora, the sleeper and hog programs | none |
| `tests/codegen/` | API, IR and renderer checks, deep graphs, graph fuzzing, generated kernels run natively | `unit`, `deep.*`, `codegen.fuzz`, `codegen.fuzz.cuda`, `codegen.fuzz.nerve`, `codegen.fuzz.webgpu`, `c`, `asm-windows`, `asm-sysv`, `llvm`, `cli` |
| `tests/jit/` | Native JIT compilation, loading, timeouts, CPU threads, `fork`, symbol binding | `jit`, `jit.*` |
| `tests/nn/` | Math and shape ops, gradients, `detach`, nn modules, optimizers, learning rates, resident training, and comparisons with PyTorch | `nn`, `nn.*` |
| `tests/viz/` | VIZ traces, the exit-time server, the relay, and the viewer's layout, profile ranking, downloads, stage entries and kernel list | `viz`, `viz.*` |
| `tests/schedule/` | Kernel plans, loop transformations, prologue fusion, numeric cases under the default schedule, schedule moves and search | `schedule.*` |
| `tests/execution/` | The device-first `Kernel` API, the function JIT, programs and their plans and storage, and the CLI on top of them | `execution`, `execution.*` |
| `tests/cuda/` | CUDA source and metadata; NVRTC; GPU hardware | `cuda.*` |
| `tests/nerve/` | Nerve: the device-code reader, generation selection, cubin cache keys and address ranges without a GPU; kernels, hand-written kernels, transfers, device buffers, queued runs, stage timing, the cubin cache, runs beside a CUDA context, and GPU faults that name their stage, page and access in any launch of a kernel or program; f16 and bf16 inputs; functions with placed tensors | `nerve.unit`, `nerve.hardware`, `nerve.storage`, `nerve.placement` |
| `tests/webgpu/` | WGSL source, browser export and `intellect export`; Dawn and headless Chromium runs on the GPU | `webgpu.*` |
| `tests/tools/` | `tools/` scripts, and the policy check of the suite itself | `tools.*` |
| `tests/examples/` | The programs in `examples/`, run through the CLI, the benchmark workers, and the benchmark artifact validator | `example.*` |

`cmake/Testing.cmake` has the registration helpers. `tests/CMakeLists.txt`
finds the test compilers, lists the areas and labels, and defines the `check`
target, which builds every test program and runs CTest with one job per
physical core. The CUDA backend's test hooks, declared in
`backends/cuda/*_test.hpp` next to the code they expose, are compiled into
every build and do nothing until a test installs a probe or turns on allocation
poisoning. Tests, benchmarks and applications therefore run the same library.

`execution.cli_tools` exercises inspection IDs, kernel selection, passive
profiling, and `doctor` through the real executable and compiled C++ fixtures.
It checks caught failures, unused and moved kernels, duplicate compilations,
resident state, and more calls than the visualization event limit. CUDA capture
and profiling are covered by `execution.source_capture_cuda` when enabled,
including rejected batch counts, incompatible batching options, and a successful
call after a caught failure without double counting.
`execution.cli_tools` also checks readable reports, explicit CSV, redirected
output, scalar shapes, nested profile sections, and failed-only timing fields.
`execution.list_files` checks read-only cache inspection, invalidation, malformed
metadata recovery, and JSON/HTML trace inspection without execution.
`execution.list_devices` checks device discovery, report formats, the wrapped
terminal view at three widths, and optional
compile-and-run probes with the GPU hidden (`CUDA_VISIBLE_DEVICES=-1`), so it
requests no GPU slot; in CUDA builds the hardware test
`execution.list_devices.cuda` repeats it with a CUDA device discovered and
probed. `execution.source_runner` compiles and runs real files:
cache hits and misses, header edits during compilation, Ctrl+C and killed
builds, pruning and the cache size limit, Unicode file names and arguments,
long paths, and `--compile-memory-limit`: a scan through the hog fails with the
flag's message at `256M`, finishes without it, and a malformed size is a usage
error. `execution.install` installs the CLI, moves the installed tree, and
runs a program from it. `execution.commands` checks command routing, help, and
`cache clean`. `execution.bench_suite`, registered off Windows like the
suite itself, runs `bench --suite` on fixture programs
in `tests/execution/bench_suite/` with a copy of the manifest that says Debug,
so it rehearses in any configuration, on the CPU with CUDA hidden. Each fixture
breaks one rule of `benchmarks/suite/bench.hpp`: it never times, never checks,
times a call that writes nothing, times a training step that changes no
parameter, prints no result line, or prints a result line and a skip line. The
test requires each failure's own message, that a program whose only workload
runs on WebGPU is skipped on the CPU without failing, and that only the
correct program is recorded. It then checks the change printed against the
series' latest earlier run (and not another machine's), the results missing
since that run, that two clean runs at one commit set the noise band that
labels the next change `noise` and that the page holds (and a dirty run at
that commit does not widen it), that the page holds every run file and loads
nothing, that another machine's run file is left untouched, that a damaged run
file stops the command, that an unavailable `--device cuda` exits 77, or 1 when
a program before it failed, that a run without `--device` notes each of the
four devices skipped by a program that exits 77, and the usage errors. It
commits a one-program scratch checkout with an untracked file a one-program scratch checkout with an untracked file
outside its suite and `src/`, runs it with a Release copy of the manifest while
holding `/tmp/intellect-quiet.lock`, and requires exit 75 with nothing compiled
into the cache or recorded. It then adds an untracked program to the scratch
suite and requires exit 1 naming that file as an uncommitted change. Last, it
clones a scratch bare repository twice as a shared history, requires a run
into the first clone to commit and push its run file and nothing else, and
`bench --page` in the second clone to pull it into the page. Capture
regressions also cover custom numeric locales, signed-zero repeat checking, and
rejected CUDA outputs.

Test programs build into `build/<preset>/tests/<area>/`, with an extra
`Debug/` or `Release/` directory for multi-configuration generators. Generated
files go to per-configuration directories at the top of the build tree, such
as `test-artifacts/Debug` and `jit-work/Debug`, never into the sources.
CMake and `tools/run_tests.py` reject build or artifact directories inside
the source directories listed in `cmake/protected-directories.txt`.

Test programs that run kernels through the JIT use its
[module cache](api.md#module-cache) in your user cache directory, which every
build tree and worktree shares, so a kernel built before, in this run or an
earlier one, is not compiled again. The `c`, `asm-*` and `llvm` groups compile
their generated files with the compiler directly and do not use the cache. `jit` disables the cache for its checks of
the compiler itself and tests the cache in directories of its own, and the
device probe never uses it. To start cold, delete the cache directory, or on
Linux point `XDG_CACHE_HOME` at an absolute directory of its own.

## Labels and selection

Every test has a *suite* label naming the area that owns it (`codegen`, `jit`,
`nn`, `viz`, `schedule`, `execution`, `cuda`, `webgpu`, `tools`, `examples`). Tests that
cross areas carry the other area's label too: `execution.cuda` is labeled
`execution` and `cuda`, and `nn` is also labeled `jit`. The `nerve.*` tests belong
to the `cuda` suite, since Nerve runs CUDA source and builds with the CUDA
toolkit. The other labels describe what a test needs or does:

| Label | Meaning |
|---|---|
| `unit` | In-process checks, including the setups that generate artifacts |
| `deep` | One deep-graph case per process |
| `fuzz` | Bounded graph generation with reproducible seeds and bitwise comparisons, except 1 ulp for `pow` with a constant exponent on the CPU and the bounds [GPU graph fuzzing](#gpu-graph-fuzzing) states |
| `backend`, `c`, `asm`, `asm-windows`, `asm-sysv`, `llvm` | Generated code compiled and run by a native compiler |
| `cli` | Runs the `intellect` executable |
| `source` | CUDA and WebGPU source and metadata checks that need no CUDA toolkit or Dawn |
| `compile` | NVRTC compilation without a GPU |
| `hardware` | Needs a GPU and takes one or both of its two CTest slots |
| `residency` | The CUDA residency subset |
| `nerve` | The [Nerve](nerve.md) tests alone |

`-L` and `-LE` take regular expressions and can be combined:

```sh
ctest --preset debug -LE hardware            # everything that runs without a GPU
ctest --preset debug -L cuda -LE hardware    # CUDA source and NVRTC checks only
ctest --preset debug -LE 'deep|examples'     # skip the slowest groups
ctest --preset debug -L tools                # the Python tool and policy checks
ctest --preset debug -N -L codegen           # list without running
```

CTest runs a fixture's setup before a selected test that needs it, even with
`-R` or `-L`: `unit` before `c`, `asm-*`, `llvm` and `cli`; `schedule.unit`
before the `schedule.*` backend groups; `cuda.smoke` before the hardware tests.
Setup regenerates kernels and drivers, so a failed setup stops the backend
tests from running against stale files. Backend groups can run in parallel.
Hardware tests share one GPU with two slots. A test registered with `GPU`
takes one slot, so `--parallel` runs at most two hardware tests at once. A test
registered with `GPU_EXCLUSIVE` takes both slots and has the device alone. Use
it when a check can fail because of GPU timing, such as a schedule search's. CTest
reads the slot count from `tests/gpu_resources.json` through the build tree, so
a plain `ctest` honors it. `--resource-spec-file` overrides it.

### The GPU lock

CTest's slots order the GPU tests of one run only. A run that includes
hardware tests holds `/tmp/intellect-gpu.lock` from start to end, after the
quiet lock:

```sh
flock -s /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock \
    ctest --preset debug --parallel 4 --output-on-failure
```

Another worktree's run then waits for the whole run, CPU-only tests included.
On both GPUs measured, an RTX 3060 Ti and an RTX 5070, that costs no time
([`benchmarks/studies/2026-11-22-gpu-lock-sharing.md`](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-gpu-lock-sharing.md)).
A run already runs its CPU-only tests beside its GPU tests, and its GPU tests
held both GPU slots for nearly all of it: two tests at a time, then the
`GPU_EXCLUSIVE` tests one by one. With each GPU test taking the lock itself
instead, two full suites started together finished in 1177 s against 1143 s
on the RTX 3060 Ti and 1472 s against 1475 s on the RTX 5070, and the first
of them at 943 s instead of 571 s, and at 1471 s instead of 735 s. In one sitting with four
GPU slots on the RTX 3060 Ti, `cuda.hardware`, `nerve.hardware` and `cuda.residency` took two to
three times as long and `example.bench_suite.cuda` ran the 8 GB card out of
memory. A run without hardware tests (`-LE '^hardware$'`) takes only the
quiet lock.

### Exit codes and skips

A test passes with 0 and fails otherwise. Exit code 77 means *skipped* and is
reserved for missing prerequisites: an assembly target clang cannot build, or
no CUDA driver or device. Compilation and numerical failures always fail.
Configuring tests without clang is an error, so LLVM tests never skip, and
`-DINTELLECT_REQUIRE_CUDA_TESTS=ON` turns CUDA prerequisite skips into failures. The `nn.pytorch*` tests skip when
the configured Python (`-DINTELLECT_TORCH_PYTHON`) cannot import PyTorch or
safetensors or has an older torch than they need (below).
`-DINTELLECT_REQUIRE_TORCH=ON` turns those skips into failures for all of them
but `nn.pytorch_optimizers.cuda`, which runs in the same interpreter as
`nn.pytorch_optimizers`. `webgpu.hardware`, `webgpu.threads` and
`webgpu.smollm_cache` skip without Dawn or a WebGPU adapter,
`webgpu.dawn_release` skips when `INTELLECT_DAWN` names no Dawn library,
`execution.storage_webgpu` and `example.inkling.webgpu` skip without Dawn or a
WebGPU adapter,
`webgpu.browser` skips without Chromium or when Chromium finds only a software
adapter, `webgpu.pages` skips without Chromium,
`execution.placement_webgpu` skips without Dawn or a WebGPU adapter, and
`-DINTELLECT_REQUIRE_WEBGPU_TESTS=ON` makes them fail instead. `nerve.hardware`,
`nerve.storage` and `nerve.placement` skip where [Nerve does not run](nerve.md#requirements), and
`-DINTELLECT_REQUIRE_NERVE_TESTS=ON` makes them fail instead; the same holds for
`nn.resident_training.nerve`. `nerve.hardware` runs
[hand-written operations](cuda.md#hand-written-operations) in kernels, their
gradients and a `jit()` program, each bit for bit with the same graph of
ordinary ops on Nerve, and requires an operation that writes nothing to leave
its poisoned output. It checks that 100,000 timed runs in a cycle of kernels
each record every launch's time. It ends with kernels that read and write
unmapped addresses, one of them among queued runs, and a program whose fifth
stage does, each with and without stage timing, which leave `Xid 31` lines in
the kernel log on every run. Verbose output
(`ctest --preset debug -V`) shows skip reasons.

The PyTorch checks need a minimum torch version and exit 77 with a message on
an older one. `nn.pytorch_state` and `nn.pytorch_optimizers` need torch 2.3,
the first whose `torch.optim.SGD` takes `fused=False`. Before torch 2.14,
`nn.pytorch` skips its three `clamp` cases: PyTorch then gives `clamp` a
gradient of 1 at a value equal to a bound, where intellect gives 0.

## Adding a test

1. Put the source in the directory of the area that owns the behavior. C++
   programs are named `*_tests.cpp`; Python and Node scripts `test_*.py` and
   `test_*.cjs`.
2. Use `tests/support/check.hpp` for C++ assertions. `check(ok, what)` throws
   on failure and counts passes in `checks`; `rejects<E>(f, what)` requires `f`
   to throw `E` or a subclass, and `rejects_exactly<E>(f, what, prefix)`
   requires exactly `E` with a message prefix. `tests/support/equal_bits.hpp`
   compares floats bit for bit, with any NaN matching any NaN. `main()` catches the exception,
   prints it and returns 1, then prints `checks` on success. The `codegen`,
   `nn` and `viz` programs keep their own checks that collect all failures
   before exiting, because their runners parse that summary.
   A failed `check` ends the program, because later checks often rely on it,
   as an index read relies on the size check before it. A loop over
   independent cases instead runs each through `each_case(failures, name,
   body)`: a failure ends that case and is printed, the loop goes on, and the
   loop then checks that `failures` is 0, so one run reports every failing
   case. The numeric corpora of `cuda.hardware` and `nerve.hardware` do;
   `webgpu.hardware` collects its corpus's failures the same way by hand.
   Check a compiled kernel's output through `run_poisoned(kernel, what)` from
   `tests/support/poison.hpp`, not `run()`: `run()` returns a zero-filled
   vector, so a kernel that writes nothing still matches an expected zero.
   `run_poisoned` runs into two buffers with different fill patterns and fails
   on any element left unwritten. Dawn zero-fills new buffers, so on WebGPU it
   reaches the device only after `webgpu_detail::test::upload_output_before_run(true)`,
   which `webgpu.hardware`, the WebGPU fuzzer and the storage tests turn on.
   CUDA's `run_into` downloads the device output
   over the host buffer, so CUDA tests poison the device output with
   `poisoned()` and `run_device`. A test can instead call
   `cuda_detail::test::poison_device_memory(true)`, or hold a
   `PoisonedDeviceMemory` for one scope, which fills every device allocation,
   and each `run_into` output and program result before its launches, with a
   value no check expects. A test that compiles
   many kernels shares one context, because creating and destroying one per
   kernel is slow, and a kernel on a shared context could read an earlier
   kernel's output from recycled memory, so it needs the hook. `cuda.hardware` turns it on in `main`. Other
   tests call `poison_allocations_and_share_context()` from
   `tests/support/cuda_poison.hpp`, which turns it on and returns one context
   for the whole run. When a loop skips cases or
   counts what it ran, compare the count with an exact inventory (case names
   or a literal total), not a lower bound, so losing cases fails.
   Draw each random input from a `HostRandom` or `nn::default_generator()`
   in its own statement or declarator. C++ leaves the order of a call's
   arguments, and of the operands of `+` or `*`, to the compiler. For
   `f(r(a), r(b))` GCC took the arguments right to left and clang left to
   right, so a GCC build tested other numbers than a clang build. A braced
   list such as `{r(a), r(b)}` draws left to right.
3. Register it in the area's `CMakeLists.txt`:

```cmake
intellect_add_test_program(intellect_widget_tests NUMERIC_CASES SOURCES widget_tests.cpp)
intellect_test_work_dir(work widget-work)
intellect_add_test(widget TIMEOUT 120 LABELS codegen unit
    COMMAND intellect_widget_tests --work-root "${work}" --cc "${INTELLECT_JIT_CLANG}")
```

`intellect_add_test_program` links `intellect::intellect`, includes from
`tests/`, copies CUDA runtime DLLs when needed and adds the program to `check`.
Options: `NUMERIC_CASES` compiles in the numeric corpus, `STRICT_FP` disables
fast math and contraction for bitwise host references, `STANDALONE` skips the
library and `LIBRARIES` links more.

`intellect_add_test` requires a `TIMEOUT` in seconds and `LABELS` with a suite
label; unknown labels are configuration errors. It runs the test from the
build directory unless `WORKING_DIRECTORY` is given, and passes `PROPERTIES`
on to `set_tests_properties` (fixtures, `SKIP_RETURN_CODE`, `ENVIRONMENT`).
`EXPECT_OUTPUT <regex>` runs the command through `tools/expect_output.py`, which
passes only when the command exits 0 and its combined output matches the Python
regular expression (`.` matches newlines). A nonzero exit code passes through
unchanged, so `SKIP_RETURN_CODE` still applies. `PASS_REGULAR_EXPRESSION` is a
configuration error, because CTest then ignores the exit code and a program that
prints its marker before failing would pass. `GPU` adds the `hardware` label and
one GPU slot. `GPU_EXCLUSIVE` adds the label and both slots. Pass generated-file
directories from `intellect_test_work_dir`, which appends the configuration.

CUDA programs use `intellect_add_cuda_test(<name> <target>
[COMPILE_ONLY | GPU_EXCLUSIVE] [ARGS ...] ...)` with the same options. It runs
the target through `tools/run_cuda_test.py`, which puts the toolkit on PATH,
checks the driver, and handles `--require`. Without `COMPILE_ONLY` the test is
a GPU test that skips with 77. `GPU_EXCLUSIVE` gives it the device alone.
Register hardware tests inside `if(INTELLECT_ENABLE_CUDA)` and give them
`PROPERTIES FIXTURES_REQUIRED cuda_driver`.

A new area is a new directory with a `CMakeLists.txt`, an `add_subdirectory`
line in `tests/CMakeLists.txt` and its name in `INTELLECT_TEST_SUITES`. A new
label goes in `INTELLECT_TEST_LABELS` and the table above.

### Suite policy

`tools.suite_policy` reads the configured suite back from
`ctest --show-only=json-v1` and fails if a test:

- has no positive timeout or no suite label;
- requests GPU slots without the `hardware` label, or the reverse, requests
  anything other than `gpu:1` or `gpu:2`, or is a GPU test that does not skip
  with 77;
- requires a fixture that no test sets up, or is a backend group without its
  generation fixture and skip code;
- passes `--artifacts`, `--work-root`, `--scratch`, `--out`, `--work-dir` or
  `-DWORK_DIR=` a directory without the configuration in its path, or shares
  one with a test outside its fixture;
- names a `.py`, `.cjs` or `.cmake` script that does not exist;
- runs a Python script with `assert` statements that does not exit at the top
  under `python -O` or `PYTHONOPTIMIZE`, which remove every `assert`. Such a
  script starts with `if not __debug__: raise SystemExit(...)`;
- is not named, in backticks, on this page. Describe a new test under
  [Coverage](#coverage) in the same change that registers it.

`tools.suite_policy` also checks `PATH_LABELS` in `scripts/verify.py`. It fails
if the table names a label outside `INTELLECT_TEST_LABELS` or a path that does
not exist, or if a directory under `src/` that holds files has no row of its
own. It checks CMake files so tests register through `cmake/Testing.cmake`
helpers rather than raw `add_test()`, shared CMake and preset files contain no
hardcoded user home paths, and `.gitignore` ignores `CMakeUserPresets.json`. It
checks docs hygiene (`CLAUDE.md` points to `@AGENTS.md`, `zensical.toml` `nav`
matches `docs/*.md`, relative `.md` links resolve, and consecutive duplicate
headings are absent). It also checks `benchmarks/` and
fails if any file outside `benchmarks/suite/` is not `benchmarks/README.md` or a
top-level `.md` writeup in `benchmarks/studies/`, so raw benchmark captures and
one-off scripts stay off `main`.

It runs the CI groups' coverage check (below) on the build's own inventory, so
a configuration with CUDA or WebGPU tests fails as soon as a test or fixture
lands in two groups. Last, it configures the source three times into its work
directory, with the build's generator, compilers and `INTELLECT_*` options:
with tests, with `BUILD_TESTING=OFF`, and through `add_subdirectory()` as a
consumer does. It reads each configuration's targets through CMake's File API
and fails if a target that a user configuration builds compiles another set of
sources, or any source with other flags, defines or include directories, than
with tests. A test-only definition on the library, such as the CUDA test hooks
that PR #208 removed, fails it.

`tools.suite_policy_rules` checks each of those rules against a known-bad
inventory, table or pair of compile models, and `tools.cmake_helpers` configures throwaway projects to
check that the helpers reject bad registrations and set the documented
properties.

## Coverage

- `unit`: in-process assertions on the API, bindings and ownership, rejected
  shapes/names/IR, lowering lifetime, `render` compatibility and source hygiene.
  For every `Op`, each renderer (C, LLVM, both assembly ABIs and CUDA) renders
  it with its own operand count or throws, and never renders it as DIV. The
  `INDEX` and `ITOF` conversions, which change dtype, render in a well-typed
  program of their own. The
  library and this program build with `-Werror=switch` (MSVC `/we4062`), so a
  new `Op` fails the build until every renderer switch and `value_arity` name
  it. It also checks that `tests/support/numeric_case_names.txt` lists exactly
  the names `numeric_cases()` builds; add a new numeric case's name there. The
  benchmark validator counts CUDA corpus coverage against that list. This also
  generates the numeric test inputs as a CTest setup fixture.
- `deep.array_chain`, `deep.scalar_chain`, `deep.shared_dag`,
  `deep.remap_chain`, `deep.shared_remap`, `deep.tensor_teardown`,
  `deep.iop_teardown`: isolated processes with 300-second timeouts. Generation
  cases emit all three backends and interpret the linearized IR to check every
  output. They use 20000-step graphs, except `shared_remap`, whose 2000 steps
  each add the previous step to its transpose. Teardown cases destroy
  200000-step graphs. A crash fails its individual test.
- `c`, `asm-windows`, `asm-sysv`, `llvm`: numeric cases, each generated
  with and without optimization. Each group compiles its kernels at `-O2`
  with the JIT's `-fno-fast-math -ffp-contract=off` and links them with the
  generated C driver, compiled at `-O0` because it only compares outputs. It
  compares every output bit-for-bit against a host reference (any NaN matches
  NaN). Cases that call `exp`, `log`, `tanh`, `erf`, `pow`,
  `sin` or `cos` match a float64 reference within `1e-6 * max(1, |reference|)`
  instead, with NaN and infinities still exact, because C kernels compute
  intellect's float32 functions and LLVM kernels the C library's, each with
  its own rounding; the assembly groups check that the assembly backend rejects them
  with an error naming the C and LLVM backends. The `c` group also calls each
  stage function over three uneven ranges of its iterations, last range first, and requires the
  same bits as the whole-kernel call (any NaN matches NaN). It checks output bounds and
  unchanged inputs, calls empty kernels with NULL buffers, and checks
  callee-saved registers and the stack pointer through a raw ABI harness for
  assembly. `unit` writes each driver's check count to `driver-checks.txt`,
  and the group fails unless the driver passes exactly that many, so a
  driver that skips cases fails.
- `codegen.math`: C kernels of `exp`, `log`, `tanh`, `erf`, `sin`
  and `cos` over every 4099th float32 bit pattern of both signs, and the
  special values, subnormals, `FLT_MIN`, `FLT_MAX` and the inputs where a
  function changes method (`exp`'s overflow and underflow edges, `tanh`'s
  `2^-13` and `13 ln 2`, `erf`'s `1e-4`, `2.5` and `6`, and for `sin` and `cos`
  `125` and the floats nearest `k pi/2`), each with its neighbors; every
  result must lie within 1 ulp of float64 and keep the sign of a zero or
  infinite reference. `pow` runs a grid of special values, which must give
  the C library's `powf` bits, as C kernels call it, and the
  constant exponents 1, 2, -1, 0.5 and 0 must give `x`, `x * x`, `1 / x`,
  the square root rule and 1 bit for bit. The test prints each function's
  worst error and where.
- `cli`: option handling, exit codes, output files, and the neuron example
  compiled and run from C and assembly.
- `jit`: native compilation and loading, compiler failures and timeouts (the
  sleeper stands in for a compiler that never exits), the compile memory limit
  (the hog stands in for a compiler that holds 192 MiB and starts a child
  that holds 192 MiB more, so only the two together exceed its 256 MiB limit,
  and names the stage it was compiling on SIGABRT, so the error must name the
  limit, the option and the stage, a timeout must name the stage, and the
  default limit must let it finish), and the configured default compilers. It
  also runs representative kernels in every schedule on one and on eight CPU
  threads, which must give the same bits and match host references, including
  from several calling threads at once.
  `tests/support/stage_log.hpp` wraps each stage function so every call logs
  its range, thread and start and stop ticks. The log shows that large stages
  ran as several ranges, that each stage's ranges covered its iterations once, and
  that each stage finished before the next began. To show that a large stage
  ran on several threads without depending on how fast workers wake, the
  wrapper can make a split stage's first range wait, up to 60 s, until a
  second thread enters the stage. `execution.program` checks the same for a
  CPU program, and `nn` checks that training steps give the same bits on one
  and eight threads. The module cache checks swap two kernels' records, so a
  hit must run the stored module and start no compiler. They also cover
  damaged records, another compiler, an empty `compile_cache_directory`, eight
  threads building one kernel, and, with sparse files, the 512 MiB trim.
  `execution.program` checks that a rebuilt program is a hit, and that a
  program compile over its memory limit names the stage through the program's
  renamed functions. Both memory limit checks run on the in-memory path and
  with `shared_library`, and on the in-memory path an entry compile over the
  limit stops while its kernel's slower compile still runs. On Linux x86-64 every math function the renderers
  use (C's `intellect_expf` to `intellect_cosf`, `sqrtf` and `fabsf`, LLVM's
  intrinsics and calls of `tanhf` and `erff`, and the two that assembly
  kernels support) gives the same bits loaded in memory as from a
  `shared_library` build. A kernel whose object carries an unknown relocation
  falls back to a shared library and runs correctly. Records of objects that
  hold no objects, one object too few, or an object for another machine are
  compiled again without a fallback, and a shared library's record never loads
  as objects. Only that kernel and the stage-logged ones, whose
  `_Thread_local` needs the system loader's thread-local storage, fall back.
- `jit.thread_limit`: with `RLIMIT_NPROC` at 0, so no worker thread can
  start, a kernel whose stages split still runs twice on eight CPU threads with
  the bits of one thread. The same wait, with a 1 s limit, times out there and
  the stage shows one thread. It skips with 77 off Linux and when threads still
  start, as they do for root.
- `jit.cpu_affinity`: a process restricted to one CPU defaults to one CPU
  thread, and the worker that a caller pinned to one CPU starts runs on the
  process's two CPUs. It runs on Linux and Windows, and skips with 77
  elsewhere and on a single CPU.
- `jit.fork`: a child forked while another thread holds the allocator's lock
  returns from `fork`, so the CPU pool's fork handler must not allocate. It
  skips with 77 on Windows and on one CPU. `jit.host_symbols`: a host that
  exports functions named like a kernel's entry and stages does not receive
  the module's own calls, for C, staged C, LLVM and assembly kernels.
- `jit.elf_loader`: the in-memory loader on two objects from clang that call
  each other, read each other's variables and call libm
  through a table: results match the host's bits, code is mapped read and
  execute only, constants and the relocated table read only, and variables
  read and write, and destruction unmaps them. It refuses an undefined symbol,
  a hidden symbol that only the host defines, a symbol defined twice, a short
  file, another machine, thread-local storage, a constructor, a `.ctors`
  table, an `.init_array.5` that clang types as plain data, an unknown relocation, relocations for a section the object lacks,
  and relocation or symbol tables that end inside an entry. Every truncation
  of an object and every inverted byte in it either loads or is refused. The `sanitize` preset checks
  that none of them reads outside the object. It skips with 77 off Linux
  x86-64.
- `nn`: the math, comparison and shape operations on C (and LLVM when clang
  is found) against host values, generated x86 assembly and CUDA source for
  them, finite-difference checks of every gradient rule, and the nn module
  (losses, initializers, and SGD and Adam steps against a host reference).
- `nn.detach`: `detach` and the stabilizing max that `log_softmax` and
  cross-entropy detach, by graph shape and by bits. `nn.optimizer_state`: the
  optimizer state protocol, including rejected steps that write nothing,
  hooks, steps that share a recipe, and resident checkpoints.
  `nn.learning_rate`: a changed learning rate reaches the next host or
  resident step without a compile, with and without groups. `nn.module`:
  modules, `state_dict` loads and saves, safetensors files (F16, BF16 and
  F8_E4M3 kept bit for bit and saved back, or widened as `widen()` does; U32,
  U16 and U8 bytes kept as u4 or u8 codes, and U8 bytes as e2m1 or e8m0 codes,
  when asked, each saved as U8 and read back; the refusals of both; an
  optimizer's error for an e4m3 parameter, which names `nn::HalfFloats::Widen`,
  and for an e2m1 one, which names only `widen()`; and on Linux, where
  `/proc/self/pagemap` says which pages a process holds, that a loaded tensor
  is the file's pages, codes included, that an unwritten one gives them back
  and a written one keeps them, and that unaligned float data is copied
  instead while codes map at any offset), `nn::dequantize` against a float32
  host computation, gathered rows included, with no float32 copy of a
  gathered table or of a summed matrix, and over codes and scales that `load`
  mapped, dropout, and
  resuming a run bit for bit; it is also the worker the PyTorch module and
  dropout scripts drive. `nn.resident_training`: resident steps against host
  steps, checkpoints, the optimizer lease, lifetimes, rejected inputs, and
  a loss of shape `[1]` trained like the same scalar loss.
- `nn.cuda`, `nn.detach.cuda`, `nn.learning_rate.cuda` and
  `nn.resident_training.cuda` repeat their CPU tests on a GPU.
  `nn.learning_rate.graphs` and `nn.resident_training.graphs` run them with
  CUDA graphs, and `nn.resident_training.timing` with per-stage timing.
  `nn.resident_training.nerve` runs the resident tests on Nerve.
- `nn.optimizer_exact` and `nn.optimizer_exact.cuda` train a ReLU MLP with
  softmax cross-entropy, the model the examples train, with tolerance 0. Host
  and resident steps give the same bits. A run that exports a checkpoint,
  discards its step and compiles a new one on either path resumes bit for bit, and `upload_state()` after three steps resumes from the
  checkpoint. On a linear model, whose gradients are its inputs exactly, every
  step matches a scalar float32 replay of PyTorch's documented update, so a
  formula error fails without PyTorch installed.
- `nn.pytorch_optimizers` and `nn.pytorch_optimizers.cuda` replay 20 updates
  with float32 `torch.optim` (`foreach=False`, `fused=False`, TF32 off) from the
  same initial weights and batches. Each run switches between the host and
  resident paths through a host checkpoint. Every step's parameters, optimizer
  state, learning rate of each group and loss must be within `rtol=1e-5, atol=5e-7`. When a
  state series' largest reference magnitude exceeds 1, `atol` is multiplied by it:
  RMSprop's momentum buffers sum normalized steps near 10, where float32
  spacing alone exceeds `5e-7`. That is
  tighter than the `rtol=2e-4, atol=2e-6` of the `mlp` workload in
  `examples/benchmarks/compare_pytorch.py`, because the observed errors were far below
  that. The script prints the largest absolute and relative error at every
  step and the share of the bar each case uses; `--rtol`, `--atol` and
  `--loss-atol` override the bar. It exits 77 when the configured Python has no
  PyTorch 2.3 or later. The PyTorch reference always runs on CPU.
- `nn.pytorch`: op values and input gradients against PyTorch in float64, per
  op tolerances, from `tests/nn/pytorch_cases.cpp` and `test_pytorch_ops.py`.
  NaN must match NaN and infinities must match exactly.
  An op joins with one case in the C++ file and one reference in the script.
  It skips with 77 when `INTELLECT_TORCH_PYTHON` cannot import `torch`.
- `nn.pytorch_modules`: each module in `test_pytorch_modules.py` against the
  float32 torch module of the same name. The script draws parameters and
  inputs; `intellect_module_tests --module-worker` loads them by strict
  `state_dict` and saves its initial parameters, output and gradients,
  including those of its float inputs. Initial values must equal torch's
  constants or pass a two-sample Kolmogorov-Smirnov test against at least 4096
  of torch's random draws. A tensor too small for that test to reject, such as
  a bias of 4, must vary and stay within the range of torch's draws. A module joins with one entry in each file; the two lists must match,
  and a missing output file fails. The attention
  cases may also miss by twice float32 torch's own distance from float64
  torch, because their parameter gradients sum enough products that float32
  torch itself misses the shared `atol`.
  It needs torch 2.4 or later, for `RMSNorm`; an older torch skips with 77.
- `nn.pytorch_dropout`: dropout against float32 PyTorch. `F.dropout` with
  `p = 0.3` drops a fraction near `p` and keeps `x * s`, where `s` is the one
  nonzero value in intellect's masks. Given the masks intellect drew, which
  the worker computes on the host from each draw's seed and stream, PyTorch
  reproduces the training-mode logits and gradients of
  `Sequential(Linear(4, 8), ReLU(), Dropout(0.3), Linear(8, 3))`, four SGD
  steps on the host and in a resident session, and the eval-mode logits of
  its own `nn.Dropout`, within `rtol=1e-5, atol=5e-7`. PyTorch's
  `nn.MultiheadAttention` drops attention weights with the same fraction and
  scale, and a PyTorch reference that multiplies its attention weights by the
  mask intellect drew reproduces the training-mode output and gradients of
  `MultiheadAttention(8, 2, 0.3)`. It skips with 77 without torch or
  safetensors.
- `viz`: tracing is off by default and does not change generated source;
  traces escape names, record failed generations and stop rewrite snapshots at
  their budget. `tests/viz/test_viz.py` then validates the written JSON and
  HTML: graph and stage structure, each stage's function in the source, a
  program's entry and one entry per stage, the rewrite sequence (the last
  snapshot must equal the scheduled graph), compile and run events, the
  2,000-entry limit, and the `VIZ=1` exit-time server over HTTP. With a C
  compiler it checks a schedule search's trace against what `search_schedule`
  returned: each source line and each plan's source listed once, the requested
  plan's source equal to the kernel's source step and the selected plan's to
  the returned kernel's, in a search whose trial compiles may take 1 ms,
  every moved plan rejected with a reason that says it timed out, and in a
  search whose budget ends its first batch while it times it, that batch
  listed with each plan it compiled and none timed. A child the program starts
  holds neither viz's port, a connection it accepted, nor its upload's
  connection to a relay. `viz.layout`
  runs the viewer's layout code under Node.js when it is installed, then opens
  the Metrics tab of a trace with training and system metrics, opened from a
  file with a long name, in Chromium
  (`-DINTELLECT_CHROMIUM`) at widths from 500 to 2560 pixels: no sideways
  scrolling, every row of cards filled and of one kind, no negative axis
  values for a metric that stays at 0, and the table in card order. Without
  Chromium it skips after the Node.js checks. `viz.profile` checks its
  mapping and ranking of profile rows. `viz.download` checks
  downloaded trace round trips, script escaping and the default profiler view,
  that live chunks rebuild a trace's tables of source lines and plan sources
  across a reset, that a source of thousands of lines shows its changed lines
  as a diff wherever they are, and that 150,000 added lines are reported as
  too many to line up.
  `viz.stages` checks stage entries and their merging, with a rejection case
  per rule, that merged stages in the trace `viz` writes have the same
  code, that closing and reopening a kernel list entry keeps the selection,
  and that a schedule search's batch the budget ended selects no plan. `example.viz` writes the viewer page.
  `viz.relay` starts `intellect relay` in a directory of its own, uploads a
  `VIZ=1` trace to it and opens it by code. A live run's later chunks carry
  only the source lines and plan sources it has not sent, and a clear or a
  checkpoint sends them over again from the start.
- `schedule.search.plan`, `schedule.search.native`, `schedule.search.cuda`:
  [schedule search](performance.md#schedule-search). Without a compiler, the
  [move](performance.md#moves) lists of hand-written stages on each backend
  equal lists written out in the test, under both sum orders, and a shared
  chunk that only lowering rejects is no move. Every move of every stage of
  the schedule corpus validates and renders, none repeats or equals the
  stage's schedule, none reassociates under the strict sum order, and a seed
  starts only from a schedule without transformations; for the suite's own
  graphs so does every move two steps from a `Baseline` plan. The beam search
  runs against scripted costs: coupled stages, rejected plans, the 2% margin,
  plans two and three steps away, a first step that only a beam of 2 follows,
  the round that gains under 2%, more than four rounds while each one gains,
  the path of moves each selection records, a budget that ends among a
  stage's moves or in the second round, and no plan measured twice. A
  compiler that hangs on every module after its first must cost each trial
  only the search's `compile_timeout` (and up to a second more for a compiler
  that catches SIGABRT), and the search must go on past it. A batch's plans
  compiled on four jobs must overlap (a compiler that waits for another
  trial's to start sees one) and on one job must not, must be rejected and
  measured as on one job with the same reasons, and a search must measure the
  same plans and store the same record with one job and four. A trial
  compiler that holds 300 MB is stopped under a limit of 800 MB, a quarter
  each, and the same plan checked alone compiles.
  The native and CUDA runs compile each move of the strict sum order, and each
  move after it from a `Baseline` plan, and compare its poisoned output with
  the requested plan's bit for bit. The bench must reject a plan that writes
  nothing, computes another result or does not compile, and a requested kernel
  that writes nothing; a plan that reorders a sum of a `Default` kernel passes
  within the sum's rounding bound and fails beyond it. On CUDA a scatter's
  [walk](performance.md#cuda-walks) is one of its moves, and the bench rejects
  a walk that writes nothing or computes another result. The native runs take
  each plan's time from `lanes_clock` in `tests/support/search_clock.hpp`
  through `schedule_search_detail::test_time`, which makes a plan faster the
  more outputs each iteration computes, so the same plans win on a loaded
  machine; the plans still compile, run and get checked. The CUDA runs time
  on the device. They then search
  end to end: a matmul; a kernel whose search must reach a second round, with a
  plan two steps from the requested one compiled, checked, timed and read back
  from its record; and one sum under both modes. The cache cases are a hit, records of
  plans five moves away, records the search could not have written (an
  illegal schedule, an amount no move makes, a path that skips a move or
  starts at a schedule the stage did not request, a reordered sum under a
  `Baseline` key, the format before paths, the format without its first
  line), a damaged record, another thread count and another shape. A
  [hand-written operation's](cuda.md#hand-written-operations) stage has no
  move while the matmul beside it has some, and `validate_plan` rejects it
  under any other schedule and the operation's schedule on another stage; the
  CUDA run searches that matmul and keeps the operation and every bit of the
  same graph of ordinary ops.
- `schedule.compile_search.plan`, `schedule.compile_search.native`,
  `schedule.compile_search.cuda`: the
  [switch that searches every compile](performance.md#searching-every-compile).
  Without a compiler, `BEAM` and `set_compile_search` set it, a value that is
  no beam width is rejected, and a WGSL kernel and program come back as
  generated. The native and CUDA runs compile with the switch off and on:
  `Kernel::compile` of an expression, a `jit()` function, an
  `Optimizer::compile` step and, on C and CUDA, a resident step. Off, nothing
  is searched and the generated source is the plan's own; on, each searches
  (a kernel of several stages a stage at a time),
  selects another plan for the expression and the function, and gives every
  bit the switch-off run gives, for each loss and parameter of three
  `Baseline` training steps. The native runs time plans with the same
  `lanes_clock` as `schedule.search.native`, and a native training step must
  run a searched plan, which the capture hook sees compiled.
  `compile(shapes)` waits for a call, and the same
  function or expression compiled again finds every kernel in the cache and
  measures nothing. A compiler that breaks every C kernel module whose source
  is none of the requested kernels', so that each moved plan writes nothing or
  another result, must leave the program's selection without one and its
  output unchanged; one that breaks only the kernel of the moved stages of
  several, exactly once, must leave the requested kernel.
  A resident decode step with `in_place_states`, whose scatters are searched
  as stages that copy their tables, must still update both caches
  [in place](performance.md#in-place-scatters) with the copy's bits.
  A searched kernel keeps its `generate()` trace, and `compile(shapes)` of a
  WebGPU function traces at once.
- `schedule.plan`, `schedule.native`: kernel plans, and forced CPU blocks and
  output lanes through the native JIT with input rebinding and source mutants. A
  laned C stage must hold one accumulator and one store per lane, and the
  poisoned output must catch a lane whose store was removed. They also check
  the [loop transformations](performance.md#loop-transformations): the nest
  each one leaves, the plans validation rejects, the strict sum order, and
  forced partial sums and lanes on matmuls and along two axes, run and
  compared bit for bit with a host reference of the same order or with
  `Baseline`.
  `schedule.unit` and the backend groups `schedule.c`, `schedule.asm-windows`,
  `schedule.asm-sysv` and `schedule.llvm` repeat the numeric cases under the
  default schedule. A C or LLVM kernel that
  [splits a sum](performance.md#cpu-split-sums) is checked bit for bit against
  a reference that adds in the same order, and the split kernels are counted.
  They are the only test that compiles the `Default` plan of every numeric
  case each of C, LLVM and assembly supports: 534 of their 1,934 C kernels (184 of them forced-block
  and forced-lane variants), 534 of 1,934 LLVM and 150 of 1,236 assembly
  kernels differ from the Baseline groups' (split sums, lanes, fused stages),
  and the rest are byte-identical to them. On the RTX 5070 machine the four
  that run there take 87 to 91 s of test time, 4% of the full suite's 2,232 s,
  which ran in 16 minutes at `--parallel 4`. Each backend group
  compiles its kernels as one file, so by the identical kernels' share of
  them, skipping those would save roughly 27 s, too little for the code to
  skip them
  ([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-26-fp-leftovers.md)).
- `schedule.prologue.plan`, `schedule.prologue.native`,
  `schedule.prologue.cuda`: which permutes, broadcasts and random draws a
  reduction or matmul fuses as its prologue on each backend, and which it
  stores, including convolutions without padding, and the stage counts the
  [store rule](performance.md#stored-and-recomputed-values) gives values that
  a sum reads several times, through a slice or above a stored pad, or that
  two stages read. The native and CUDA runs compare the fused plans with
  `Baseline`.
- `execution`, `execution.cli`: the `Kernel` API on CPU backends, and the CLI's
  device options. `execution` hides every GPU, so in a CUDA build it also
  checks that an explicit CUDA request fails instead of running on the CPU.
  `execution.function`: the function JIT's tracing, replay,
  specialization and eviction, outputs and rejected calls on the CPU, and
  rejected CUDA function options, which need no GPU. It also runs the state
  scatter cases (`tests/support/state_scatter_cases.hpp`): resident tensors
  whose new value is a scatter, each as a resident function and as one that
  writes its states back on the host, which always copies. Both must give the
  same bits for every output and state of every call, with repeated ids, ids
  that name no row, `scatter_add`, each axis, and the steps that must keep
  the copy. Each case counts, from the kernels' bindings, the scatter stages
  that [update a state in place](api.md#states-updated-in-place) and the ones
  that bind a state as their table; without the in-place rewrite every case
  that expects one fails. With `in_place_states` off every one of them must
  copy. A resident scatter into a 64 MiB table must hold that table once, by
  the allocator's count.
  `execution.placement`: [`place()`](api.md#one-model-on-two-devices). Without
  a GPU, it splits graphs whose tensors are placed on devices that need not
  exist, checks which device and order each part gets (a chain, a residual
  stream through a placed layer, a tie, a value of inputs alone, two devices
  in one operation, a constant the function makes, linear layers that read
  `transpose(weight)` or a scaled weight, whose weights must not cross, a
  product of two captured tensors, which may, and views the function
  returns, which join the part that reads their tensor), and runs every part on
  the CPU, where the split graph must give the bits of the whole one for
  reductions, permutes, slices, concats, scatters and matmuls past a cut.
  `execution.placement_cuda` runs functions with placed tensors on a GPU into
  outputs that hold NaN: a CPU function with one layer placed on the GPU, a
  GPU function with layers placed on the CPU, resident and written-back state
  on the GPU, a resident tensor the function leaves unchanged, a resident
  weight the function adds a constant to, also when it is read after a
  hand-over, a view of state the function's own program holds or a CPU part
  replaces, two resident tensors that replace each other, a training step
  whose weight is placed, and the state scatter cases of `execution.function`
  with the function on the GPU and with the states placed on it, under the
  backend's default (in place on WebGPU, the copy on CUDA and Nerve) and with
  `in_place_states` set. On CUDA two more caches must take four more device
  allocations by default and two when a step updates them in place, and the
  in-place cases also run with CUDA graph replay. Each must match the unplaced function on the
  CPU and report the expected backend for each program. A resident tensor
  read on another device than the one that updates it must be refused, as
  must an LLVM function over a tensor placed on the GPU, and a state download
  that fails on the GPU after the CPU's must leave both host tensors as they
  were. Tensors loaded from a file must leave the host once the GPU holds
  them: after a run of placed tensors in a CPU function, of a function or a
  resident function for the GPU, and of GPU kernels, the process holds under
  half of an unwritten tensor's pages, u4 codes included, which must read
  back unchanged, and all of one written before or after its
  upload, with the written values, while CUDA kernels that upload on every
  run keep every page. `execution.placement_webgpu` and `nerve.placement` run
  the same cases through Dawn and on Nerve, without the injected fault and
  the CUDA-only kernels.
  `execution.cuda` runs the API on a GPU, including CUDA graph capture, replay,
  in-place updates and capture failures, and the function JIT's shared CUDA
  program: transfers, outputs, graphs and eviction.
- `execution.storage`: f16, bf16, u8, u4, e2m1, e4m3 and e8m0 inputs.
  `widen()` matches the formats' definitions, computed with `ldexp`, on all
  65,536 patterns of each 16-bit type and every code of the others, and the
  definitions give known values: e2m1's 8 is -0, e4m3's 1 is 2^-9 and its
  0x7F and 0xFF the NaNs PyTorch widens them to, and e8m0's 0 is the float32
  subnormal 2^-127, its 254 2^127 and its 255 the quiet NaN. C and LLVM
  kernels copy every code to the bits `widen()`
  gives, as does the maximum that 64 neighboring outputs take of the lowest
  value and each code, also in a workgroup that runs past its outputs. A u4
  and an e2m1 copy of 15 codes must read the last one alone in its byte, and
  empty u4 and e2m1 inputs must run. `packed()` must keep its bytes, read u4
  and e2m1 codes low nibble
  first, and refuse a wrong byte count, a set bit past the last element and a
  16- or 32-bit type. Each read path (elementwise,
  broadcast, an odd element count, a transposed matmul operand, a row sum, a
  row softmax, a convolution filter, a gather, a scatter table and an
  attention) runs under `Baseline` and `Default` on narrow inputs and on their
  `widen()`ed copies, with the same plan, and must give equal bits; the check
  itself must fail for a run compiled from widened values, for a reference
  that reads the patterns as numbers, for one that reads each u4 or e2m1
  byte's high nibble first, and for one that flushes e8m0's 2^-127 to zero.
  Every backend `generate()` accepts,
  found by probing the `Backend` values until one is unsupported, must appear
  in the suite's table, and those that do not convert must refuse a narrow
  input with an error naming its storage. Rebinding checks the storage, and a
  narrow tensor refuses `values()`; a C kernel takes its u4 input as bytes
  and refuses a u8 tensor, an e2m1 tensor and a binding sized as u8. C
  declares e2m1, e4m3 and e8m0 inputs as bytes and widens them with
  functions no kernel may be named after. `jit()` runs captured narrow weights in a
  borrowed and in a resident C program, read by several stages of one module,
  with the same plan and bits as on their widened copy, and returns them
  widened; a program sizes and uploads a narrow input by its bytes, 30 for
  f16 and 5 for 9 u4 codes, and refuses a float32 download of it. A narrow
  call input must give the bits its `widen()`ed copy gives, borrowed and
  resident, one function called with each narrow type and float32 inputs of
  one shape must trace eight plans, and the compile search must trace an
  odd-length u4 call input with its values; `jit()` refuses narrow outputs
  and `write_back` tensors. A tensor of each narrow type that `nn::load`
  mapped must be the file's pages and must give `widen()`'s bits through
  every kernel, as must 4,097 u4 or e2m1 codes mapped at an odd offset, while
  a mapped u4 or e2m1 tensor with a set bit past its last code is refused.
  `execution.storage_cuda` runs the same binary on
  a GPU: the copies of every code, the mapped tensors, which must also give
  back most of their host pages and widen unchanged on the host after the
  upload, and the read paths under both modes, each
  also required to take its CUDA form under `Default` (shared tiles for the
  matmul, `CudaTreeRow` for the softmax, `CudaScatter` for the scatter) and to
  write every element past the device poison; borrowed and resident `jit()`
  on captured narrow weights and narrow call inputs; rebinding of a bf16, a
  u4, an e2m1, an e4m3 and an e8m0 input, which must upload a tensor that
  differs only in its last element; the refusal of float spans and device
  buffers; and a schedule search of a bf16 mat-vec, whose `Baseline`
  result keeps the bits. `nerve.storage` runs it on Nerve, without the
  search Nerve does not run, and requires each kernel to give the
  CUDA run's bits. `execution.storage_webgpu` runs it through Dawn: the
  copies of every code, the mapped tensors, the read paths under both modes, borrowed and
  resident `jit()` on captured narrow weights and narrow call inputs,
  rebinding, and the refusal of
  float spans, with every output written past a poisoned output buffer. Its
  read paths add a fused attention whose queries, keys and values are one
  bf16 or f16 tensor, which must run as a `WgslAttention` stage under
  `Default`, and a convolution, which must widen an f16 or bf16 filter into
  workgroup memory in both modes, and a WebGPU program must read a 30-byte f16
  upload and a 5-byte u4 one and refuse a float32 download of either.
- `execution.program_forest`: optimizing a forest of roots, with shared and
  duplicate roots, deep chains without recursion, and the caller's graph left
  unchanged. It also draws 400 random forests from seed 20261122 (`--seed`
  and `--forests` change them) and plans each on C, CUDA and WGSL, under both
  schedules, optimized or not. Every stage `plan_program` records must equal
  the plan of its cut graph alone: the same compute, schedule, reason, reads
  and rendered source. Reverting #123's fix in `lane_fit` fails it at forest
  261. The comparison must reject a stage whose schedule, reason or source
  differs from its cut graph's. `execution.program_plan`: program plans from a forest, their
  stages, which keep the compute and schedule the forest's partition chose,
  copies and validation, on C and in CUDA and WGSL source, and the rewrite of
  a state's scatter to an [in-place stage](performance.md#in-place-scatters):
  what the stage binds, each condition that keeps the copy, and the programs
  `validate_program` refuses.
  `execution.program_storage`: the storage plan that gives each value a slot
  for its lifetime, readback that rejects an overwritten value, and the one
  slot a state updated in place shares with its new value, which needs the
  two to be a state swap.
  `execution.c_export`: `intellect export` writes an inference program (f16,
  bf16 and u4 inputs, a u4 weight, math functions, sums split into partials
  and into lanes, a matmul whose lanes take two rows, an input no stage
  reads, results that are an input or repeat another, an empty result,
  swapped and unchanged
  state) and an Adam step with dropout as C. Every GCC and clang on `PATH`
  builds each with only the export folder on its include path, at the C
  export's sets of flags ([C export](c-export.md#same-results-as-intellect)),
  and each call must match the host's `jit()` or `TrainStep` bit for bit,
  with results and workspace poisoned first. A third program, `pow(x, 0.5f)` and
  `pow(x, 2.0f)` at inputs where libm's `powf` differs from a square root and
  from `x * x`, and at -inf and -0, and a power by 1.5, must match in the same
  builds. Linked against a `powf` of the test's own, only the power by 1.5 may
  change, so a power written out exactly that calls libm again fails. The test
  counts each driver's matches against the references the host wrote, and
  fails when a driver that skips the call passes or when `-ffast-math` builds
  the source.
  `execution.program_cuda` runs programs on a GPU, including batched uploads,
  Adam steps, and recovery from injected faults. `execution.row_cuda` runs
  CUDA row groups, such as softmax, `logsumexp`, norms and causal attention,
  against `Baseline`.
- `cuda.source`, `cuda.access`: CUDA source and access metadata, without a
  toolkit. `cuda.source` requires an f16 or bf16 input to be an
  `unsigned short` parameter whose every read widens it, on each read path.
  `cuda.source` also
  rejects each invalid hand-written kernel description, for CUDA and for Nerve,
  before any device work, and an entry named only in a comment or a string.
  For [hand-written operations](cuda.md#hand-written-operations) it rejects
  each invalid `cuda_op()` call; checks the module text (each distinct source
  once in its own namespace, the call's buffers in the operation's input order
  with repeats, a grid, block or shared size that changes the text); requires
  C, LLVM, assembly and WGSL kernels and C, LLVM and WGSL programs to refuse the
  operation, the C, LLVM and x86 renderers to refuse its stage in a program
  linearized for CUDA, and constant and f16 inputs, also behind const folding, a reshape
  or `detach`, to be refused; rejects launches that disagree with the
  operation; requires the scratch plan to keep
  each operation's output apart from what it reads; rejects forged
  hand-written stage descriptors; and requires `gradients()` to refuse an
  operation without a gradient only when a parameter lies below it, to pass a
  gradient the operation's inputs, output and upstream gradient, and to reject
  a gradient of another count or shape. `cuda.op` runs operations on a GPU and
  compares every output, poisoned first, with the same graph of ordinary ops
  bit for bit, through host and device buffers: at the root, between
  elementwise stages, after a reduction, under a matmul, reading one value
  twice, without inputs, with dynamic shared memory, with CUDA graphs, with
  shared scratch, in `jit()` programs, and with one entry name
  and two bodies in a shared PTX cache. It compares gradients built from
  ordinary ops and from further operations, and an input's zero gradient from
  `nullptr`, with the ordinary graph's, and the parameters after three SGD
  steps through an operation with those of the same steps through ordinary
  ops. An operation that writes nothing must
  fail the comparison.
  In CUDA-enabled builds, `cuda.compile` needs NVRTC but no GPU; `cuda.smoke`
  independently exercises NVRTC and the driver; `cuda.hardware`
  and `cuda.residency` test the runtime and numerical behavior
  on a device. `cuda.residency` also runs hand-written kernels into poisoned
  outputs, in a per-configuration PTX cache directory, and checks that NVRTC
  refuses an entry that does not take one float pointer per buffer.
  `cuda.compile` and `cuda.hardware` include the schedule cases.
  `cuda.hardware` unrolls each loop axis of padded and unpadded shared tiles
  by 2, 3, 4 and 8, the batch included, runs every plan the validator and the
  renderer accept into a poisoned output, compares it with the host matmul bit
  for bit, and requires each unroll that `schedule_moves` proposes to be one
  of them.
  `cuda.hardware` also forces the [CUDA walk](performance.md#cuda-walks) on
  every numeric case's scatter and on narrow tables along their first and
  later axes whose ids repeat and name no row, and compares each with the host
  reference bit for bit; a walk that multiplies where it should add fails it.
  On two tables the [walk's rule](performance.md#cuda-walks) takes,
  `[32000, 8]` with 16 ids and `[8, 50257]` along its second axis with 256
  ids, `Default`'s plan must be the walk and match the scalar stage and the
  host reference bit for bit.
  `cuda.nvrtc.cache` checks that every compile input changes the PTX cache
  key.
  `cuda.driver_version` checks which driver and NVRTC versions call for the
  load probe in `CudaJitKernel::availability` and that its message names both;
  `cuda.hardware` checks that a driver taken as older than NVRTC, but loading
  its PTX, stays available.
- `webgpu.source`: WGSL source and plans without Dawn, such as output blocks,
  lanes, matmul and convolution blocks, and the fused attention stage.
  `webgpu.source` also requires an f16 or bf16 input to bind as `array<u32>`
  read through one reader function, a float32 kernel to define no widening, a
  convolution to widen its f16 filter into workgroup memory between barriers
  and read it there, three tiles to fit 16 KiB of workgroup memory once each
  rounds up to 16 bytes, and a mat-vec, whose invocations share no weight, to
  widen as it loads. `webgpu.wgsl` runs the same checks, then compiles every
  module they generate through Dawn's WGSL front end on its Null backend,
  which needs no GPU. It builds each stage's pipeline and bind group as the
  runtime does, on a device with WebGPU's default limits, so a module must
  parse, type-check, bind as the runtime binds it and fit the limits every
  adapter supports. It must also reject mutated modules: a constant-expression
  infinity, a written binding declared read-only, a syntax error, a call of an
  undefined function, 4 bytes of workgroup storage past 16 KiB and a ninth
  storage binding. It needs only Dawn, so it skips with 77 when Dawn does not
  load and fails then under `INTELLECT_REQUIRE_WEBGPU_TESTS`.
  `webgpu.export`: the files `export_webgpu` writes, its float16
  rules, f16 and bf16 inputs written with their own dtype and bits (an odd
  element count included), u8, u4, e2m1, e4m3 and e8m0 inputs written as
  their U8 bytes with their element counts, narrow inputs refused as runtime inputs or state, state,
  runtime inputs and the cap of 8 storage buffers per stage.
  `webgpu.export_cli`: `intellect export` moves what a program wrote into
  `-o` and fails when it wrote nothing. `webgpu.dawn_release`: intellect
  refuses a Dawn library whose `dawn-release.json` names another release.
  `webgpu.hardware` runs kernels, functions and training steps on a GPU
  through Dawn against host references. Its numeric corpus allows each output
  `1e-6 + 1e-5 |want|`, or `1e-4` relative after a math function, except the
  documented differences the test names with their rules. One of them holds
  `conv2d_padded_bias`, whose products the shader compiler fuses into sums
  that cancel, to `2 gamma_(n+1)` times each output's sum of magnitudes, with
  `gamma_n = n u / (1 - n u)` over its n terms. Any two orders of a float32
  sum, fused or not, stay within that bound, and the test fails when an
  output lies just past it. On Linux it also fails when a
  kernel's first run over 1 GiB of inputs raises the process's peak memory by
  512 MB or more, as it did while Dawn held a staging copy of every input.
  A resident function downloads an empty output beside a reduction of it,
  which the `sanitize` preset fails on if the download copies into the empty
  output's null span, and calls again after
  `webgpu_detail::test::fail_next_readback()` made Dawn refuse its readback
  buffer; the second call must succeed. `webgpu.threads` starts eight threads
  that make the process's first adapter requests at once, four through
  `webgpu_adapters()` and four by compiling and running a kernel; each must
  finish, and the four adapter counts must agree. It then forces the device lost with
  `wgpuDeviceForceLoss` while holding the device's mutex. Dawn must report the
  loss before that call returns, and the next run must fail naming it.
  `webgpu.smollm_cache` runs SmolLM2's
  cached decoding and its whole-context step on a small random model and
  compares them. It also places the two middle layers on the GPU, decodes
  with a step compiled for the CPU, and compares the logits and the caches
  with an all-CPU decode; that check fails unless the placed model compiles
  fewer CPU kernels than the all-CPU decode. Every key and value cache a
  CPU step writes must be an
  [in-place scatter](performance.md#in-place-scatters), counted from the
  kernels it compiles, with none that copies its table. `cuda.smollm_cache`
  runs the same program on CUDA, whose steps must copy each cache.
- `webgpu.browser`: exports a kernel that runs several stages through scratch
  buffers and a program with state through `intellect export`, opens a page
  that runs each twice through `intellect-webgpu.js` in headless Chromium, and
  compares the outputs bit for bit with a reference that
  `tests/webgpu/test_browser.py` computes. Its values make every float32 sum
  exact, so the comparison needs no tolerance. It also exports kernels that
  copy all 65,536 f16 and all 65,536 bf16 patterns, one whose four outputs per
  f16 pattern read it from workgroup memory, one that multiplies
  an odd-length bf16 weight by a page's input, and ones that copy all 256 u8
  codes, 17 u4 codes in 9 bytes, all 16 e2m1 codes, and all 256 e4m3 and
  e8m0 codes; the page reports outputs as
  float32 bits, and each code must widen to the bits the formats'
  definitions give. The page posts its outputs and
  its device's adapter to the test's HTTP server, so the test needs only
  Python's standard library. Set the browser with
  `-DINTELLECT_CHROMIUM=/path/to/chrome`; it has run with Chromium 141. On
  Linux the test passes the flags that select the Vulkan GPU adapter, and it
  passes only when the page reports an adapter that is not a fallback. The
  page also loads a kernel whose weight is missing and checks that the load
  fails and leaves no error scope on the device. The test also checks that it
  rejects an output one ulp off (in the rows, an f16 NaN pattern, a bf16
  subnormal, the last u4 code, e2m1's -0, an e4m3 NaN and e8m0's 2^-127), a page that never reports, and the same page on SwiftShader.
- `webgpu.loader`: loads a kernel's weights through `intellect-webgpu.js`
  under Node.js, with a device that records what each buffer receives and a
  fetch that delivers the file in pieces of 7 bytes to the whole file. Each
  weight must arrive with its bits: float32 tensors larger than the loader's
  staging array, a float32 weight the export stored as float16 widened, f16,
  and an odd-length bf16 weight and 9 u4 codes padded to a whole word, and the
  same 5 bytes as 9 e2m1 codes or 5 e4m3 or e8m0 codes. Every read must find
  the bytes before it written to buffers already, but for one staging array
  and one piece, so a loader that holds the whole file fails. Without a
  `Content-Length`, progress must count toward the size the header gives. A
  missing weight, a weight of another storage, one larger or smaller than its
  buffer, a bf16 weight an element short of its buffer's count, a u4 weight two
  codes short, a U8 weight for a float32 buffer, a truncated file, an unsupported dtype, a reversed or partial byte
  range, a write the device reports failing and a write that throws must each
  be refused by name, with no error scope left pushed. A manifest from before
  element counts must still load.
- `webgpu.pages`: opens the three example pages in `examples/webgpu/` in
  headless Chromium with loads that fail: without their model files, and
  without `intellect-webgpu.js`, so that the worker does not load. Each page
  must show the error and keep its form disabled. A stub `worker.js` with an
  old modification time is then replaced under the same address, and each
  page must run the new one. Every load fails before the page asks for an
  adapter, so the test needs Chromium (`-DINTELLECT_CHROMIUM`) but no GPU.

  A failure prints, after each failing case, the worker `error` events that
  page saw, with their type, message, file and line. Then it prints every
  request the server answered, with its time, client port and status, and a
  `failed on` line for any request whose handler raised. Next come the
  requests to the server that Chromium's NetLog (`netlog.json` in the test's
  work directory) saw end in a net error, and any network change Chromium saw.
  Last is `chromium.log`, which stays empty unless Chromium runs with
  `--enable-logging=stderr`, as the test now starts it. The test asks Chromium
  to exit (SIGTERM on Linux) rather than killing it, so that it can write more
  of its NetLog. A worker whose script or an import fails to fetch, parse or
  link fires a plain `Event` with no message, and the page then shows "the
  worker did not load". Every run checks this evidence on the pages without
  their runtime. Each must record one plain `Event`, the server's list must
  show the 404 for its `intellect-webgpu.js`, and the NetLog must record that
  request. The patterns below are clues, not proof. To read a failure:

  - A request with a net error in the NetLog, such as `ERR_EMPTY_RESPONSE`
    or `ERR_CONNECTION_RESET`, and no line in the server's list failed on its
    connection before the server answered. Chromium dropped it for a network
    change only if its error is `ERR_NETWORK_CHANGED`.
  - A net error on a request the server answered means the response was cut
    off after the server sent it.
  - A `failed on` line is an exception in the server's handler, with the
    request it was serving. The test's output has its traceback.
  - If the NetLog shows no net error and the server answered the page's
    files with 200 or 304, Chromium had the bytes, or a cached copy, and
    rejected a module. A wrong MIME type gives a `CONSOLE` line in
    `chromium.log` with "Failed to load module script" and "MIME type" in it.
    A parse or link error leaves no line there.
  - The NetLog section lists only failures. When the worker reads a file from
    Chromium's cache without revalidating it, its load adds no line to either
    list, and only the page's earlier prefetch shows in the server's list.
  - A request error with "no end for this request" may have been retried by
    Chromium. "The NetLog ends early" means its last events were not written
    before the test read it.

  In a passing run, each page's prefetch asks for its worker files once. The
  worker then reads them from Chromium's cache, except `intellect-webgpu.js`
  (and `tokenizer.js` in `smollm_chat`). The test copies those with a new
  modification time, so the worker revalidates them and the server answers
  304.

  The test failed once this way, on 2026-11-23 (#188), before it printed any
  of this. In 484 later attempts beside the GPU fuzzers it did not fail
  again: 284 on anja with Chromium 141 and 200 on user1pc with Google Chrome
  157. `benchmarks/studies/2026-11-24-pages-worker-load.md` records those attempts and
  the server faults that do and do not reproduce the message.
- `example.basic`, `example.backends`, `example.ir`, `example.emit_program`,
  `example.simple`, `example.basic_jit`, `example.execution`,
  `example.execution.llvm`, `example.execution.asm`, `example.function_jit`,
  `example.schedule_search` and `example.transformer`: run the examples and
  match a line of their output. The examples outside `examples/benchmarks/`
  run as users run them, through `intellect FILE.cpp`, with one program cache
  per build configuration.
  `example.emit_program` also compiles `emit_program_main.c` with the C the
  example exports and runs it.
  `example.linear_regression`, `example.spiral` and `example.mnist` check that
  training converges; `example.mnist` uses its random-batch mode, which needs
  no dataset. `example.mnist_idx` runs the dataset mode on generated IDX files
  and checks that it fails when test accuracy falls below 90%.
  `example.emeans` checks that Lloyd's k-means lowers the mse of
  its seeds and that e-means reaches Lloyd's 25-epoch mse within 5 epochs.
  Examples that are not about CUDA use the GPU when it is available,
  so their native-JIT tests set `CUDA_VISIBLE_DEVICES=-1`. `example.cpu_schedule_bench`, `example.cpu_schedule_bench.corpus` and the CUDA benchmark tests run
  smoke runs through `tests/examples/test_cuda_bench.py`, which validates
  their artifacts. `example.matmul_bench`, `example.matmul_bench_aot` and
  `example.kernel_analysis` run their workers small and require verified
  results. `example.pytorch_bench` runs the native comparison worker, and
  `example.pytorch_driver` the comparison script without torch.
- `example.inkling` runs `examples/inkling` on a miniature Inkling-2-Mini,
  without the 20 GB checkpoint. `example.inkling.checkpoint` writes it first
  (and `example.inkling.checkpoint.gpu` a copy for the GPU tests, since a
  fixture may not cross CI groups)
  with `tests/examples/inkling_tiny.py`, which needs only Python's standard
  library: a random checkpoint with the real one's tensor names, dtypes and
  packing (NVFP4 experts in four layers, MXFP8 in two) at 6 layers of 64
  dimensions, two of them looped three times, with a sliding window of 6
  positions, and a byte-level BPE tokenizer with the real split pattern.
  `inkling_tiny_reference.txt` holds what transformers 5.24 and tokenizers
  gave for those files, and the test compares the port's logits at 14
  positions, more than two windows, within 1e-4 of each position's largest
  logit, and its token ids of 8 texts exactly. It then decodes another
  transcript and the first one again, whose logits must have their first bits,
  since a restart reads caches that still hold the last transcript.
  `example.inkling.cuda` and `example.inkling.webgpu` decode with layers 2 to
  4 [placed](api.md#one-model-on-two-devices) on the GPU, and with every layer
  there. Regenerate the reference with
  `inkling_tiny.py OUT_DIR --reference tests/examples/inkling_tiny_reference.txt`
  in an environment with torch and transformers, such as the one
  `benchmarks/studies/2026-11-25-inkling-logits.md` describes, only when the generator's
  files change.
- The CUDA examples run on a GPU: `example.cuda`, `example.cuda_source`, `example.cuda_op`,
  `example.schedule`, `example.execution.cuda`, `example.function_jit.cuda`
  and `example.kernel_analysis.cuda` run their programs, and
  `example.cuda_matmul_bench`, `example.cuda_residency_bench` and
  `example.cuda_bench` their benchmark workers. `example.cuda_residency_bench`
  writes to a per-configuration directory that the
  `example.cuda_residency_bench.clean` setup fixture empties first, because the
  benchmark refuses a nonempty one. `example.cuda_bench_cli` and
  `example.cuda_residency_bench_cli` check those workers' options and self
  tests without a GPU.
- `example.bench_suite` runs the real `benchmarks/suite` through
  `bench --suite --device cpu` as a rehearsal, and requires the recorded results
  to equal the workloads its script lists for that device, and the diffusion
  program to report no workload there. `example.bench_suite.cuda`,
  `example.bench_suite.nerve` and `example.bench_suite.webgpu` do the same on
  the GPU with `--device cuda`, `nerve` and `webgpu`; the WebGPU list adds the
  Stable Diffusion step, whose process peaks at about 3.9 GB of host memory
  with the UNet's 3.4 GB of random weights, so the test takes one GPU slot and
  runs beside the others. None is registered on Windows,
  where `bench --suite` does not run.
- `tools.runner`, `tools.cuda_runner`: test artifact ownership, compiler
  routing, CUDA prerequisite routing, and failure/skip handling.
  `tools.fuzz_sweep`, registered on Linux
  only, runs `scripts/fuzz_sweep.py` against a fake fuzzer that fails unless
  it runs under the memory cap and the locks, and checks that a failing case,
  a failing pinned case, a skipped backend, a process that runs fewer cases
  than it was given or prints another backend's summary line, a hang and a
  fresh `.wanted` file each change the outcome. A fake `systemctl` stops the
  hung process's scope, and the hang's child, in a process group of its own,
  must be gone when the sweep returns. A GPU process waiting for the GPU lock
  must leave the quiet lock free ([fresh-seed sweeps](#fresh-seed-sweeps)).
  `tools.cli_harness` runs both CLI
  harnesses against a fake CLI to check that a sanitizer report fails a check
  that expects an ordinary error. `tools.suite_policy`,
  `tools.suite_policy_rules`, `tools.verify` and `tools.cmake_helpers` are
  described above (`tools.verify` tests `scripts/verify.py`'s path matching,
  CTest command building and lock protocol).
  `tools.benchmark_validator` runs the benchmark artifact validator's
  rejection cases in `tests/examples/test_cuda_bench.py` on synthetic CPU and
  CUDA artifacts, without an executable or GPU, so it runs with examples off.
  `tools.build_detection` configures small projects to check automatic
  toolchain and CUDA selection. `tools.classify_ci_changes` checks
  `tests/tools/classify_ci_changes.py` in temporary git repositories (including
  synthetic pull-request merge commits) so documentation-only changes get
  `docs` mode and code, workflow, build, `docs/testing.md`, verify-skill,
  invalid `benchmarks/`, and moved-file changes get `full` mode.
  `tools.clean_actions_caches` checks `tests/tools/clean_actions_caches.py`'s
  cache-pruning rules against branch, closed-PR, and superseded open-PR cache
  entries.

Assembly routing inspects a compiled object header. It does not assume the C
compiler targets the same platform as the C++ compiler:

| C compiler makes | asm-windows | asm-sysv | CLI neuron example via asm |
|---|---|---|---|
| COFF, x86-64 (MinGW) | run | run (through `sysv_abi`) | `--abi windows` |
| ELF, x86-64 (Linux, BSD) | skip: COFF-only directives | run | `--abi sysv` |
| Mach-O | skip | skip | skipped |
| any other architecture, or x32 | skip | skip | skipped |
| unrecognised object | skip | skip | skipped |

## Running pieces by hand

The Python checks take a scratch directory and need no build:

```sh
python tests/tools/test_runner.py build/scratch/runner
python tests/tools/test_cuda_runner.py build/scratch/cuda_runner
python tests/tools/test_suite_policy.py
python tests/tools/test_cmake_helpers.py build/scratch/cmake_helpers
```

`ctest --preset debug -R '^jit$' -V` prints the full command line of a test,
which can be rerun directly. `intellect_tests --deep CASE DEPTH` runs one deep
case; `tools/run_tests.py --help` describes the generated-kernel groups.
For a shorter CUDA loop, append `--schedule-only` to the `cuda.hardware` or
`cuda.compile` command line. It runs only their schedule cases.

## Compiler regression tests

`codegen.fuzz` generates 16 small graphs from consecutive seeds starting at
20261023. Each graph has eight operation steps, with at most 64 elements in
any tensor. It combines arithmetic, broadcasting, reductions, matmul,
reshape/transpose, ReLU, shared subexpressions, `less` and `equal` masks
under `where`, `maximum` and `minimum`, gather, scatter and scatter-add with
repeated and invalid ids, slices with a stride or a negative start, padding,
`stateless_uniform` draws, `nn::conv2d`, the math functions, `nn::softmax` and
`nn::log_softmax`, `pow` with a constant exponent, a sum of the tensor and 7
to 10 fresh inputs added one at a time, and attention,
`matmul(softmax(q k^T [* scale]), v)` over 64 query rows with keys from the
tensor. Attention raises the element budget to 64 times its keys, at least
128, for the rest of the graph. A convolution reshapes the tensor to
`[1, C, H, W]` and draws its kernel, stride, padding, dilation, bias and
depthwise groups. A math step draws `exp`, `log`, `tanh`, `erf`,
`sin`, `cos`, `sqrt`, `abs` or `pow` with a tensor exponent, and takes `abs`
first for `log`, `sqrt` and the `pow` base. Invalid gather ids give NaN rows,
which later steps carry. Inputs and graph choices come from the existing fixed integer
PRNG, so each seed can be rerun alone. The first operation cycles through the
21 families across consecutive seeds; later operations and operands are
randomized. The test prints how many graphs drew each family, and
`--require-families`, which the CTest command passes, fails the run when a
family was drawn by no graph, or when no graph's Default plan on C or LLVM
splits a sum. A budget smaller than the default can fail
those checks.

One extra case multiplies `[9,65]` by `[65,8]` with inputs seeded by `--seed`
to exercise an automatic output block of 8 lanes on C and LLVM. The seed also
draws a batch of 1, 2, 4 or 8 for the left operand and, for half of the
batched cases, the right one, so that a [GPU fuzzer](#gpu-graph-fuzzing)'s
moves can unroll the batch of a padded tile (#211; seed 69 found it). It keeps
the small random walks unchanged and writes its trace, sources and plans to
`blocked-matmul-seed-<seed>/` under the same work root. The largest input has
4,680 elements. The printed `--seed S --cases 1` command also reruns this case.

Each graph runs through C, native assembly and LLVM, with optimization on
and off and both Baseline and Default scheduling. Every result must match
the independent host reference bit for bit, with any NaN matching NaN. C and
assembly kernels are compared with a reference that computes `exp`, `log`,
`tanh`, `erf`, `sin` and `cos` with `intellect_math::Host`, the host
instance of the functions C kernels define (`src/render/math_functions.hpp`),
so it has their bits; a compiler that evaluates a call itself, where it knows
the argument, gets the same bits through the same arithmetic. For `pow`,
which C kernels take from the C library, and for every function in LLVM
kernels, the reference calls the test process's float math functions
(`std::exp(float)` calls `expf`), which the kernels also call, except where
the compiler knows the argument (below). Every sum,
mean and convolution in a graph is a choice point that records the id of the
Tensor whose sum it is, which the lowered IOp keeps. Where a stage of the
kernel's plan reassociates that reduction, the reference adds it in the
stage's order, `host_group_sum` over the stage's Group amounts, such as a
split CPU sum's partials ([CPU split sums](performance.md#cpu-split-sums)).
Every other sum stays sequential. So each sum has one order, the plan's: a
kernel that adds a split sum's terms in sequence fails
(`sequential-split`, 27 ulps from the plan's order), and so does a plan that
reorders a sum the graph has no choice point for. A quarter of the graphs
start from a row of 32 to 64 elements so that split sums occur; the test
prints how many graphs' Default plans split one, and how many sums are added
in a plan's order, counted per run. Inputs are
`k / 7 / 64` in float32 for integers `k` from -1000 to 1000, enough distinct
mantissa bits that adding in another order changes the result's bits. A size
mismatch fails. The assembly backend must reject an output that calls a math
library function, and runs the rest, `sqrt` and `abs` included.

`pow` with a constant exponent is the one result compared within 1 ulp. C
kernels write exponents 2, -1 and 0.5 as `x*x`, `1/x` and a square root, and
clang may compile LLVM's the same way, each correctly rounded, while the
reference's `powf` errs by less than 1 ulp, so the
two can differ by 1 ulp. It is a separate output of the graph, which later steps do not
read, so every other output stays bitwise. Distances count floats apart in
order, with -0 and +0 1 apart.

Clang, for an LLVM kernel or a C kernel's `pow`, `sqrt` or `abs`, and NVRTC
on CUDA and Nerve ([GPU graph fuzzing](#gpu-graph-fuzzing)), may evaluate a
math library call whose arguments a kernel knows. Which calls a compiler
evaluates, and to what value, differs by compiler and version: the device's
or library's own value, the correctly rounded one, or neither (case
3215969813 [below](#a-seed-that-finds-a-bug)). So the fuzzer assumes none of
them. On every backend it takes the value from a kernel that has each
argument as a literal, run as the backend under test runs kernels, one
kernel per math step for the arguments the case has not met before. The
test writes that kernel's source itself, C, LLVM IR or CUDA, with the call
the renderer emits and the argument's bits, so a renderer bug in a call of
constants cannot become its own reference. A fold point is a call whose
literal value differs from the one with its arguments read; a compiler that
never does that has none.

A kernel knows a value whose only leaves are constants, such as a constant or
a `stateless_uniform` draw from a constant seed, and a padding fill. On some
path it also knows any of these that a minimum, maximum or `where` picks, or that
a copy, slice, or min or max reduction over axes of length 1 moves, and the
result of arithmetic, a comparison or a math function whose operands it all
knows, such as `cos(sin(fill))` or `u / 2`. The
fuzzer follows each element through those picks with the reference's values,
so an element that a pick takes from a buffer is not known, even where it has
a constant's bits. A gather or scatter reads its operands from buffers an
earlier stage stored, so no value passes through one known. Each known
element also carries how the kernel knows it, since a compiler copies code,
peeling a loop's first iteration or unrolling it, and one copy may know what
another does not. A constant is the same literal in every copy. A padding
fill is known only where the code knows the index that puts the element
outside the source: NVRTC 12.8 evaluates the call of a padded row's first
term, in the loop's first iteration, and not of its last
([GPU graph fuzzing](#gpu-graph-fuzzing)). The elements of one cell of a
padding, those at the same index outside the source along every axis, share
the indices that decide it, so each cell is one way of knowing. An elementwise
result known through two such ways, in operand order, is known a way of its
own. A call that a combination leaves unfolded where its fold differs runs at
run time, so nothing computed from it is known in that combination. A draw depends on its
index too, so each draw element is one. So is a minimum or maximum whose
operands have the same bits but are known in different ways, or one known and
one not: it picks by its kernel's comparison, which a compiler that knows an
operand may rewrite. Where a
known element's call gives another value than the call with its arguments as
literals, the step, the arguments, both for `pow`, and how they are known are
a fold point, however many elements share them: a compiler evaluates a call
in code, not per element. The
reference is rebuilt for each combination of the call's value and the
literal one at every fold point, and the result must match one of them bit
for bit. A fold changes the arguments of later calls, so each combination
finds its own later fold points. A case with more than 12 fold points, 4096
combinations, fails as a limit of the fuzzer. So the generator gives a graph's
math steps 12 classes of known value in all: a class is a constant, a padding
cell, a draw element or an elementwise result of classes, each of one value in
any build. They are counted from the graph alone, never its values, with
either side of a pick, so every rebuild of a case draws the same graph; only
the tie of a minimum or maximum, which needs equal bits, goes uncounted. A
step whose argument would take more computes `abs` instead, which every
compiler evaluates exactly. Of 100,000 fresh graphs of 16 steps it changes 260
and no registered or pinned case; with every known call fed to fold to
another value, none exceeds 12 fold points, where 27 of 20,000 did without it. Fold points are tracked for
every library call: `pow` in C's references, every function in LLVM's, and
the GPU graphs'. None of the 16 graphs from seed 20261023 has one on C or
LLVM. The test prints the fold points it found in C's and LLVM's references.
A sum, matmul, convolution or softmax over known elements is not counted, so
a compiler that evaluated a call of its result would fail the test.

Before the graphs, the test runs a slightly wrong kernel for convolution,
the math functions, softmax and constant-exponent `pow` through the same
generation, JIT and poisoned run under Baseline. Each must fail the
comparison at its family's tolerance. A
convolution summed over two halves of its channels, as a split of its sum
would add, runs on C, assembly and LLVM. On C, `exp` and `softmax` run with
`intellect_expf` 1 ulp high, and `pow(x, 3)` with `powf` 2 ulps
high against its 1-ulp tolerance. `tanh` of an input runs with
`intellect_tanhf` 2 ulps high. As at a fold point, the test compares it with
two references, its own and one 1 ulp higher, and it must fail against the
closer one. LLVM is optional
locally and required by the CI presets. This covers small CPU graphs; existing numeric
cases retain coverage of empty tensors and special values.

Then `maximum(relu(x), x) - y` on one-element inputs runs on C and must match
its reference. GCC 13 at `-O2` once ran out of memory compiling that stage
(#148), so a regression fails at the compile timeout or the compile memory
limit, whichever it reaches first.

Then `tanh` of a max over one element runs on C, where the max takes
`minimum(relu(log_softmax(x) + u), u)` from case 632188619
([below](#a-seed-that-finds-a-bug)), and must match its reference bit for
bit. Default puts the max in the call's stage as a copy, and on the path where
the minimum is `u` GCC 13.3 evaluated a call of `tanhf(u)` itself, correctly
rounded, where glibc's `tanhf` differs by 1 ulp. A compiler that evaluates
`intellect_tanhf(u)` gets the kernel's bits.

Then the fold probe measures clang. Every function a C kernel takes from the
library and every function an LLVM kernel calls runs over the 2,001 values
`k / 7 / 64` for `k` from -1000 to 1000 that the generator draws its inputs
from, made positive where the function takes the absolute value first, with
1.5 as `pow`'s exponent: in a rendered kernel that reads them, which must
give the host library's values, and in written kernels that have them as
literals, 256 to a kernel. Each literal value must lie within the
function's bound of the host library's (`cuda_ulps`). The test prints how
many differ and how many of those are correctly rounded. Up to four
arguments run again in a rendered kernel of one call of constants, which must
give the written kernel's value or the read one's: a compiler may evaluate a
call in one kernel and not in another.
Where a function differs somewhere, `f(c)` of one constant, where clang's
value is not correctly rounded if there is such an argument, must match its
fold point's reference. A compiler that differs nowhere has nothing more to
check. Clang 21 with glibc 2.43 on anja differs only for `log` at 18
arguments, `sin` at 24 and `cos` at 30, all correctly rounded; glibc's own
`tanhf` and `erff` give the correctly rounded value at every argument there.
Clang 18 on user1pc gives `tanh` the correctly rounded value at every
argument, 482 of them other than its library's, and `erf` a value other than
the correctly rounded one.

Then the fold model is checked without a compiler. `tanh(c)` and a padded
row sum take `literal_call` from a compiler that never folds, one that folds
to the correctly rounded value and one that folds to a third value, with the
device's own value 1 ulp above the correctly rounded one. A compiler that
never folds gives one reference; the others give one fold point per way of
knowing `c`. A kernel of `tanh(c)` that folds as measured, or not at all,
must match a reference, and one that folds another way must not: with every
fold taken as correctly rounded, as before #184, the case fails.

Then three cases of `sin` at `-0.828125`, with folds fed as 1 ulp above the
library's value so they always differ. In `sin(where(m, x, c))`, the mask takes the input element
`x[0]`, which has the constant's bits, and the constant elsewhere: the
folded reference must change every element but the first. In
`sin(maximum(x, c))`, the input is `c - 1` except `x[0] = c`, a tie: that
element must fold apart from the others, so the case has two fold points.
In `sin(maximum(pad(x, c), c))` with every input below `c`, each end of the
padding ties with the constant and must stay a fold point of its own: three
in all. `log` of a padded row must have a fold point at each end of
the padding through the `abs` the step takes first, and so must `cos` in
`cos(sin(pad(x, c)))`. `cos(sin(c))` with different folds fed for each call
must give `cos` of the read or folded `sin` and the folded `cos` of the folded
`sin`, never the folded `cos` of the read one. `sin(p + transpose(p))`, for
`p` padded above and below, must keep its four corners apart: (top, bottom)
and (bottom, top) are different ways of knowing. `tanh` of 12 draws must fit
the graph's budget, and of 13 must take `abs`, as must `tanh(where(m, c, u))`
of 13 draws whichever side the mask picks, and `tanh` of six sums of three
ReLUs, whose classes would multiply to hundreds of millions: an element stops
counting at 13. The same sums times an input keep `tanh`.
Each LLVM kernel must also match one of the references built from clang's
measured folds. With elements keyed by bits, as before #184, the first case
fails. Last, `sin` of 64 rows padded with `c` at both ends and summed, over
67 and 202 terms, under Baseline and Default: where clang's literal value of
`sin(c)` differs, each end of the padding must be a fold point of its own,
and the LLVM kernel must match one of the references. Clang 21 folds both
ends.

Then cases 632188619 and 3201764462 run at 16 steps as
`pinned-seed-632188619` and `pinned-seed-3201764462`, whatever `--seed` and
`--steps` say, like any other graph ([below](#a-seed-that-finds-a-bug)).

The test prints the seed and backend variant before running it and writes
`graph.txt`, generated sources and plans to
`build/<preset>/fuzz-work/<configuration>/seed-<seed>/`. The graph trace
includes operation parameters, input values and reference results. Reproduce
a case with the arguments printed in `graph.txt`, for example on Linux:

```sh
build/ci-debug/tests/codegen/intellect_graph_fuzz_tests \
  --work-root build/ci-debug/fuzz-work/Debug \
  --cc clang-18 --clang clang-18 --require-llvm \
  --seed 20261023 --cases 1 --steps 8
```

Set `-DINTELLECT_FUZZ_CASES=N` and `-DINTELLECT_FUZZ_STEPS=N` when configuring
to adjust the CTest budget. The executable also accepts these as `--cases`
and `--steps`; the bounds are 1..128 cases and 1..16 steps. CTest limits the
run to 600 seconds, and each JIT compilation has a 20-second timeout.

### GPU graph fuzzing

`codegen.fuzz.cuda`, `codegen.fuzz.nerve` and `codegen.fuzz.webgpu` run the
same generator (`tests/codegen/graph_fuzz.hpp`) through
`intellect_graph_fuzz_gpu_tests --backend cuda|nerve|webgpu`, from the CPU
fuzzer's seed 20261023 plus the blocked matmul: 64 graphs of 16 steps on CUDA
and Nerve, and 128 graphs of 8 steps on WebGPU, where longer graphs almost
always draw an operation WGSL rounds its own way. Each exits 77
when its backend is unavailable, or fails with `--require`, which the CTest
commands pass when the matching `INTELLECT_REQUIRE_*_TESTS` option is on. The
`wide` and `attention` steps aim at planner paths the CPU lacks: the 7
buffers a WGSL stage may read, WGSL's fused attention, and CUDA's row groups.
Every kernel runs twice with its output poisoned. Dawn zero-fills buffers, so
on WebGPU the test turns on `webgpu_detail::test::upload_output_before_run`,
which uploads the poisoned span to the output buffer before each run.

CUDA and Nerve run each output under Baseline, Default, and Default with each
stage taken through 1 to 3 strict `schedule_moves` drawn from the case seed.
The moves reach shared and reduction tiles, which Default picks only for
large shapes. The reference takes every math function from the device,
including softmax's `exp` and `log` and `pow` with a constant exponent: the
same tensor op runs in a Baseline kernel over the reference's arguments. Each
of its values must lie within the function's bound of glibc's: `exp` 3 ulps,
`log` 2, `tanh` 4, `erf` 3, `sin` 3, `cos` 3, `sqrt` and `abs` 0, `pow` 5,
the sums of the maximum errors in NVIDIA's CUDA C++ Programming Guide and
glibc 2.39's `libm-test-ulps`. NVRTC compiles without fast math and with
`--fmad=false`, so a fused kernel computes the function with the same bits,
and every output is compared bit for bit. Where a plan reassociates a sum,
the reference takes the plan's order. Every sum, mean and convolution is a
choice point linked to its reduction, as in `codegen.fuzz`. The stage that
reassociates it gives its order, `host_group_sum` over its groups: a sum
tree's own Group amounts, or for a row group those of
`tree_reduction_schedule` of its threads. Two stages that add one sum in
different orders fail. The reference is rebuilt in those orders, reusing the
device's math values for arguments that did not change. A kernel that adds a
planned tree's 64 terms in sequence must fail. Each fold point ([Compiler regression tests](#compiler-regression-tests))
doubles the combinations on CUDA and Nerve, where the call's result is the
device's and the folded one is a kernel's with the arguments as literals,
also within the function's bound of glibc's. WebGPU compares every output after a math function within a bound,
so its graphs track no fold points. The test prints the choice
points and fold points, the references rebuilt, and the outputs whose bits
the plan's order or a fold changed.

WebGPU runs Baseline and Default, after the eleven pinned cases
[below](#a-seed-that-finds-a-bug). The generator records which kinds of
operation each output drew. Measured on Dawn with Vulkan on an RTX 3060 Ti,
WGSL computes minimum, maximum, ReLU, comparisons and `where`, gather,
scatter and scatter-add, slices, padding, reshapes, transposes, uniform
draws, sum, min and max reductions, and multiplication or division by a power
of two bit for bit. It computes addition and subtraction bit for bit too,
unless the operands compute from a common input or from constants of equal
value, which WGSL spells alike: the shader compiler cancels such terms within
a stage, folding `(x + y) - x` to `y`. It also adds terms it can compute
from constants alone first, such as two uniform draws of one element:
`(x + c1) + c2` becomes `x + (c1 + c2)`, so such an addition is not compared
bit for bit either. It was not seen to refold a sum of other independent
terms, and `x + x` and `x - x` are exact whatever it does. An
output that drew only these is compared bit for bit, in the plan's sum order
where a Default workgroup tree reassociates a sum, as on CUDA. An output
after an addition or subtraction that may cancel, a product, division, mean,
matmul, convolution, math function or softmax is compared within a bound
instead.

Beside each value's reference, the generator carries a bound per element: how
far from the reference WGSL's documented float behavior lets the device's
value lie, given its operands' bounds. Each rule lets the device and the host
round, contract or fold the operation differently, to first order in
`u = 2^-24`. A sum of n terms in any order, fused or not, lies within
`n u sum |term|` of the exact sum, so the bound holds for whatever order a
plan picks. With operands `a` and `b` and their bounds `Ea` and `Eb`:

- Inputs, constants, ids and uniform draws: 0.
- Reshapes, transposes, gathers, slices, padding and scatters: the same
  operation on the bounds.
- `a + b` and `a - b`: `Ea + Eb + 2u(|a| + |b|)`.
- `a * b`: `|a| Eb + |b| Ea + Ea Eb + 2u|ab|`.
- `a / b`: `(|a| Eb + |b| Ea) / (|b| (|b| - Eb)) + 6u|a/b|`, and infinite
  where `|b| <= Eb`. WGSL divides within 2.5 ulp, and an ulp is at most `2u`
  of the result.
- A matmul or convolution of n terms: `|A| Eb + Ea |B| + Ea Eb + 2nu |A||B|`.
  A convolution's bias is one more term.
- A sum or scatter-add of n terms: the sum of the bounds, plus `2nu` times the
  sum of the magnitudes. A mean: that over n, plus `6u` times the mean of the
  magnitudes.
- Minimum, maximum, ReLU, and min and max reductions: the largest operand
  bound.
- `a < b` and `a == b`: 0 where `|a - b| > Ea + Eb`, where both bounds are 0,
  or where `a` and `b` are the same value, else 1, since the comparison may
  come out the other way. `a - a`: 0.
- `where(m, c, o)`: the chosen side's bound where `m`'s is 0, else infinite.
  A finite bound that spans both operands would accept any value between
  them.
- `exp`, `log`, `tanh`, `erf`, `sqrt` and `pow`: the largest `|f(x') - f(x)|`
  for `x'` at `x - E`, at `x + E`, and at 0 if 0 lies between, plus
  `1e-6 + 1e-4 |f(x)|`. `sin` and `cos`: `min(E, 2) + 1e-6 + 1e-4 |f(x)|`.
  `abs`: `E`.
- `softmax`: `min(s (e^(2E) - 1), 1) + (1e-4 + 2nu) s`, with `E` the largest
  input bound on the axis and n its length. `log_softmax`:
  `2E + 2nu + 1e-6 + 1e-4 (|x - max| + |log sum|)`. `2nu` is the rounding of
  the sum over the axis, relative to the sum.

`1e-6 + 1e-4 |f(x)|` is the documented tolerance of a math function, and
needs its absolute part: WGSL bounds `log` absolutely on `[0.5, 2]`, and
`tanh` follows `sinh` and `cosh`. A bound of `0 x infinity` is infinite. An
element is compared within `1e-6` plus the larger of its bound and the
tolerance of [WebGPU's numerical behavior](webgpu.md#numerical-behavior):
relative `1e-5`, or `1e-4` after a math function or softmax. Where the output
does not cancel, the tolerance decides; where it cancels, as in a dot product
of large terms that sums near zero, the bound does. Default's fused attention
reorders its sums and stays within the bound. An element whose bound is
infinite, such as one divided by a value whose bound reaches zero or one
`where` chose after a comparison that may flip, is only checked to be
written, and the test prints how many there were. An output
after any non-finite value is only checked to be written, since WGSL may
assume no infinity or NaN.

The test prints graphs per family, plans per GPU path (row group, min/max
tree, sum tree, shared tile, reduction tile, CUDA scatter, WGSL read cap,
WGSL attention) and outputs per comparison class and variant. A WGSL plan
counts as split by the read cap when the C plan of the same output reads more
than 7 buffers in one stage. `--require-families` fails when a family went
undrawn, on CUDA and Nerve when no plan had a row group, a sum tree or a
shared tile, and on WebGPU when no plan split a stage for the read cap or
fused an attention. On every backend it also fails when no output was compared
bit for bit.

Rejection cases run first, and each prints its measured distance: a kernel
that returns at its start fails the poison check, and an exact output one ulp
high fails. On CUDA and Nerve, `exp` and softmax with `expf` 1 ulp off the
device's fail, the device's `exp` 4 ulps high fails its 3-ulp bound, and a
Default sum of 64 terms, which the tree rounds differently from the
sequential order, fails against the sequential reference alone and matches
the plan's order. On WebGPU a product, an `exp`, the blocked matmul and
`(x + y) - x` with `|x|` near 1000, each offset by 1.25 times its largest
allowance, fail. `(x + y) - x` first checks that its bound exceeds 10 times
the tolerance, so the bound, not the tolerance, is what catches it. Two
WebGPU checks need no device: `where` over `x < (x + y) - y` must give every
element whose comparison may flip an infinite bound, and `log_softmax` of the
row `[0, -17 x 63]`, whose sequential sum rounds the small terms away, must
allow the reference summed as a tree, `2.6e-6` from the sequential one.

Then CUDA and Nerve measure NVRTC's folds as `codegen.fuzz` measures
clang's ([Compiler regression tests](#compiler-regression-tests)): every
function over the generator's 2,001 values, read in a Baseline kernel and
as literals in written kernels, 64 to a kernel, each within the function's
bound of glibc's, with the counts printed and up to four arguments checked
against a rendered kernel of one call. Where a
function differs somewhere, `f(c)` of one constant, where NVRTC's value is
not correctly rounded if there is such an argument, must match its fold
point's reference, and the same kernel with the call moved up by the fewest
ulps that take either reference off both, must fail. Then `f` of 64 rows padded with
that constant at both ends and summed, over 67 and 202 terms, under Baseline
and Default: each end of the padding must be a fold point of its own, and
the kernel must match one of the four references. A function NVRTC never
evaluates to another value has nothing more to check. On the RTX 5070 with
NVRTC 12.8, `tanh` differs at 126 arguments, 66 of them correctly rounded,
and `erf` at 36, 14 of them, and no other function differs. On the RTX 3060
Ti with NVRTC 12.9, `tanh` differs at the same 126 and `erf` nowhere. The
constants are
`-964 / 7 / 64` for `tanh` and `-600 / 7 / 64` for `erf`, where NVRTC's
value is 1 ulp above the device's, which is correctly rounded. The Baseline
sum of `tanh` matches the reference that folds the first term of each row
and not the last: the loop's first iteration knows the index that puts the
term in the padding. With one fold point for both ends, as before #184, the
same sums of `tanh` at another such constant, `-986 / 7 / 64`, matched
neither reference, 4 and 2 ulps from the closer one.
Artifacts go to
`build/<preset>/fuzz-gpu-work/<configuration>/<backend>/seed-<seed>/`, and
`graph.txt` starts with the arguments that rerun the case.

`execution.function` replays `[1,16] * [16,N]` at N=3 and N=4 to cross the C
boundary between a scalar matmul and one in 4 lanes, and to revisit both
cached specializations.
`execution.program_numerical` checks both a single matmul-plus-bias root and a
shared matmul exported as a second root. Only the unshared matmul fuses its add,
in the same automatic CPU block.

`schedule.structure` checks explicit stage and scratch-byte budgets for
elementwise chains, matmul+bias, shared matmul, shared reduction, and the table
gradients of `scatter` and `gather`, which read their broadcast constants with
no buffer. It also
checks that shared producers are computed once and checks CUDA launch counts
without a toolkit or GPU, and the kernel a CUDA scatter takes on both sides of
each limit of the [walk's](performance.md#cuda-walks) and the
[ballot kernel's](performance.md#cuda-scatters) rules. These are upper bounds, so an optimization that
uses fewer stages or less scratch passes. The cases and budgets live in
`tests/schedule/compiler_structure_tests.cpp`. This measures planned scratch
storage, not runtime allocator calls or GPU speed. Cross-commit generated-code
replay is not implemented.

### Fresh-seed sweeps

The registered fuzz tests always start from seed 20261023, so every CTest run
replays the same graphs. That keeps the suite deterministic, but the fuzzer
bugs found so far came from other seeds. `scripts/fuzz_sweep.py` runs every
fuzz backend the build has from a fresh seed, with more cases:

```sh
export INTELLECT_DAWN=/path/to/libwebgpu_dawn.so
python3 scripts/fuzz_sweep.py build/debug           # quick
python3 scripts/fuzz_sweep.py build/debug --long    # for an idle machine
python3 scripts/fuzz_sweep.py build/debug --seed 1234567
python3 scripts/fuzz_sweep.py build/debug --rerun cuda:1234601
```

The first line it prints is the seed. The sweep reads the build's
`codegen.fuzz`, `codegen.fuzz.cuda`, `codegen.fuzz.nerve` and
`codegen.fuzz.webgpu` from `ctest --show-only=json-v1`, so it runs the
backends this build registers, with the compilers and `--require` flags CTest
passes. It changes only `--seed`, `--cases`, `--steps` and `--work-root`, and
drops `--require-families`, which a short run can fail by chance. Every
backend starts at the same seed, so a case seed is the same graph on each.
A registered backend that the budget table below does not name stops the
sweep before it starts.

| Backend | Steps | Quick | `--long` | Cases per process |
|---|---|---|---|---|
| cpu | 16 | 768 | 6144 | 64 |
| cuda | 16 | 256 | 2048 | 128 |
| nerve | 16 | 256 | 2048 | 128 |
| webgpu | 8 | 1024 | 8192 | 128 |

Run the quick sweep on each machine on the combined tree before a wave
merges. It takes about 15 minutes. Run `--long` on an idle machine; it takes
about two hours. Neither runs on a schedule.

The sweep fails when a case fails, when a backend is skipped (exit 77, or
"unavailable" under `--require`), when a process exits 0 without printing
every case it was given or its backend's summary line, and when a process
runs past 600 seconds. After a failing case, the process restarts at the next
case, up to 3 failures per backend in each lane. Every process runs the
backend's pinned cases first, so a failing pinned case stops its backend in
the lane; its key reruns it like any other case, and pinned cases do not count
toward the cases swept. The last line is the one to paste into a pull
request:

```text
fuzz sweep seed 1234567, quick: cpu 768, cuda 256, nerve 256, webgpu 1024 cases: pass
fuzz sweep seed 1234567, quick: cpu 768, cuda 256, nerve 256, webgpu 1024 cases: FAIL; rerun python3 scripts/fuzz_sweep.py build/debug --rerun cuda:1234601
```

`--rerun BACKEND:CASE` runs one case under the same limits. Above the last
line, each failure also prints the fuzzer command without them, for a
debugger, and the directory that keeps the case's `graph.txt`, sources and
plans.

The sweep shares the machine. It runs three CPU processes and one GPU process
at a time. Each process holds `/tmp/intellect-quiet.lock` shared, and a GPU
process also holds `/tmp/intellect-gpu.lock`; both are released between
processes, and each process covers at most 128 cases, under 10 minutes. No
process starts while `/tmp/intellect-quiet.wanted` is less than 45 minutes
old: a thread that wants the machine quiet for timings creates that file. A
GPU process waits for the GPU lock holding nothing, then only tries the quiet
lock, and gives the GPU lock back if it cannot have it, so such a thread need
not wait for the GPU.
Each process runs in a scope of its own, `systemd-run --user --scope
--unit=<name> -p MemoryMax=6G -p MemorySwapMax=0 -p OOMPolicy=continue`,
because GCC 13.3 once took 56 GB compiling one fuzz kernel (#148). The cap
kills only the compiler, and the fuzzer reports a compile failure. Without
`OOMPolicy=continue`, systemd's default policy stops the whole scope after the
kill, fuzzer included. The JIT's own `compile_memory_limit` (#162) does not
replace the scope: the fuzzer enforces it while it runs, so it ends with a
fuzzer the sweep kills, and four fuzzers may each reach its 16 GiB at once. A
plain `ulimit -v` would break CUDA, which reserves a large address range. The sweep refuses to run where `systemd-run` cannot start
a scope. After each process ends, times out or is interrupted, the sweep kills
what is left in its scope with `systemctl --user kill --signal=KILL` and waits
for `systemctl --user stop` before it releases the locks, because the native
JIT runs its compiler in a process group of its own, which a kill of the
fuzzer's group would miss.
Fresh kernels go to a JIT cache under `<build>/fuzz-sweep/<seed>/`, not the
shared one, and the sweep deletes that directory at the end except the
artifacts of failing cases.

#### A seed that finds a bug

Classify each failure as a bug in the library, a tolerance that is too
tight, or a bug in the fuzzer, with the evidence. Widen a tolerance only
after showing that the old bound was wrong. The fix's pull request then pins
the case in the suite that owns the fix, as a numeric case or a fixed seed,
and records the sweep seed that found it. CTest's fuzz seed stays 20261023.
The earlier finds show the pattern:

- Seed 849 drew `(sum(t - x, {0}, true) + t) - y`, whose plan `partition()`
  broke by inlining a boundary that a fused epilogue reads (PR #216). The
  numeric case `reduce_epilogue_rereads_terms_input` pins it.
- Seed 5020 made GCC 13.3 run out of memory compiling a C stage (#148, PR
  #260). `codegen.fuzz` compiles that stage, `maximum(relu(x), x) - y` with
  inputs from seed 5020, before its graphs.
- Seed 9001 took a CUDA output to 1.32 times the reordered-sum bound after
  `pow(attention, 3)` (PR #248). The bound holds for a sum but not for an
  output computed from it, so the fuzzer now follows each plan's sum order
  exactly, and the CUDA rejection case of a Default sum of 64 terms pins that
  model.
- Sweep seed 630263955 failed two WebGPU cases. Case 630264003 drew
  `(x + y) - x` in one WGSL stage, which Vulkan's shader compiler folded to
  `y`, 2 ulps from IEEE float32, after the fuzzer had compared outputs of
  additions bit for bit. Case 630264921 ended in a 39-term dot product whose
  terms add to 116.8 in magnitude and cancel to -0.00191, so a fused
  multiply-add chain landed `2e-6` from the sequential sum, outside the
  relative `1e-5`.
- Sweep seeds 3576538186 (cases 3576538741, 3576539150 and 3576539050) and
  4284220988 (cases 4284221184, 4284221648 and 4284221996) failed six more
  WebGPU cases. In four, one WGSL stage adds or subtracts a value from an
  expression that already holds it, such as `(x + y) - y`, `(x + y) + y` or
  `x / 2 - x`, and the compiler's rewrite landed 1 to 4 ulps from float32 or
  gave `-0` for `+0`. The other two take `sqrt` of the magnitude of a `log`
  or `log_softmax` near 0, where WGSL's absolute error of `log` near 1 is far
  beyond the relative `1e-4`. `codegen.fuzz.webgpu` runs all eight cases at
  8 steps before its graphs, as `pinned-seed-<seed>`, whatever its `--seed`.
  Since then an addition or subtraction whose operands share an input is not
  compared bit for bit, and each WebGPU element is compared within the larger
  of the tolerance and the bound propagated through the graph
  ([GPU graph fuzzing](#gpu-graph-fuzzing)), which the absolute error of
  `log` and the slope of `sqrt` near 0 widen.
- Sweep seed 2136108716 (case 2136109619) failed a WebGPU output by 7%.
  Vulkan folded `(x + y) - y` to `x`, so a later `x < v` came out false
  where float32's rounding made it true, and `where` took its other operand.
  A comparison whose operands lie within their bounds of each other may come
  out either way, so the elements `where` chose there are only checked to be
  written.
  `codegen.fuzz.webgpu` runs it as a ninth pinned case.
- Sweep seeds 3576538186, 2136108716 and 1517490953 failed CUDA and Nerve
  cases 3576538422, 2136108935 and 1517491126 before comparing anything:
  four softmax sums of one length, under a row group and a sum tree, offered
  81 combinations of sum orders, above the cap of 64 then. The cap only
  bounds the time spent rebuilding references, about 7 ms each, and with it
  lifted all three matched one of their orders, as did every output of 512
  fresh CUDA cases at 16 steps, where no plan offered more than 108. Each sum
  now takes only the order of the stage that adds it, so there is no cap, and
  `codegen.fuzz.cuda` and `codegen.fuzz.nerve` run the
  three cases at 16 steps before their graphs.
- Sweep seeds 3553937648 (case 3553938432) and 492975734 (case 492975747)
  failed WebGPU outputs by 1 ulp that were compared bit for bit. Each adds
  two uniform draws of one element, which the shader computes from
  constants, to a running sum, and Vulkan's compiler added the two draws
  first: the device's value is `x + (c1 + c2)`. Such an addition is now
  compared within the bound, and `codegen.fuzz.webgpu` pins both cases.
- Sweep seed 632188064 failed CPU case 632188619 at 16 steps on C. Its output,
  `tanh(minimum(relu(log_softmax(x) + u), u))` of one element, was
  `0x3ed00f16` where glibc's `tanhf` gives `0x3ed00f17`. `u` is a
  `stateless_uniform` draw from the constant seed 100, and `log_softmax` of one
  element is 0, so the minimum is `u`. GCC 13.3 gave the path where the
  minimum is `u` its own copy of the call and evaluated `tanhf(u)` at compile
  time, correctly rounded; with `-fno-builtin-tanhf` the kernel gives
  `0x3ed00f17`. `codegen.fuzz` runs the case at 16 steps before its graphs,
  as `pinned-seed-632188619`. Math results may differ from the host's by a
  few ulps ([Math and comparisons](operations.md#math-and-comparisons)), so
  this was a fuzzer bug: it expected glibc's bits where the compiler knows the
  argument. Since then each such call and argument is a fold point, whose
  reference is rebuilt with the correctly rounded value too
  ([Compiler regression tests](#compiler-regression-tests)). With glibc 2.39
  the case had one fold point; its four LLVM variants gave glibc's
  `0x3ed00f17`. On CUDA and Nerve the same graph has one fold point too, and
  every variant gives the device's `tanhf`, `0x3ed00f17`. C kernels now
  compute `intellect_tanhf`, so a compiler that evaluates the call gets the
  kernel's bits, and C's reference has no fold point.
- Sweep seed 3215969691 failed CUDA and Nerve case 3215969813 at 16 steps
  before comparing anything: "fuzzer exceeded its 12 fold points". Its
  `tanh(minimum(x, 0.70710677))` over a padded `[65, 4]` tensor takes the
  constant at 27 elements, where the device's `tanhf` gives `0x3f1bde36` and
  the correctly rounded value is `0x3f1bde35`, and the fuzzer counted each
  element as a fold point of its own: 2^27 references, about 11 days of
  rebuilds at 7 ms each. NVRTC 12.8, with
  intellect's flags on the RTX 5070, gave a kernel that knows the argument
  `0x3f1bde35`, and one that reads it `0x3f1bde36`; behind a select, a
  branch, a padding bound or four unrolled lanes, as generated kernels
  compute a minimum, it gave all 2,642 elements on the constant's path the
  library's `0x3f1bde36`. So the fuzzer counts one fold point per step and
  known argument. The case then has one, and the three CUDA and three Nerve
  variants of its output that calls `tanh` all give the device's `tanhf`. `codegen.fuzz.cuda` and
  `codegen.fuzz.nerve` run it as a fourth pinned case. NVRTC's value for a
  known argument is not always the correctly rounded one: over 2,000
  arguments, a kernel that knows them gave `tanhf` 91 results other than
  the read argument's, 42 of them correctly rounded, and `erff` 18, 12 of
  them correctly rounded; `expf`, `logf`, `sinf`, `cosf` and `powf(x, 3)`
  gave none. The fuzzer then took the correctly rounded value as the folded
  one, so a kernel that knew an argument where NVRTC's value is neither
  would have failed it. It now takes NVRTC's own value for the arguments as
  literals ([Compiler regression tests](#compiler-regression-tests)), and
  `codegen.fuzz.cuda` and `codegen.fuzz.nerve` measure it before their
  graphs ([GPU graph fuzzing](#gpu-graph-fuzzing)).
- Sweep seed 3201764051 failed CPU case 3201764462 at 16 steps on LLVM, on
  user1pc with clang 18 and on main as well as with #184's first fix. Its
  output is `cos(sin(pad(x, -1.5)))[0]`, which lies in the padding: the
  reference expected `0x3f0adb48`, the library's `cosf` of the library's
  `sinf(-1.5)`, and the kernel gave `0x3f0adb49`. Clang knew the fill, so it
  evaluated `sin(-1.5)` and then `cos` of that constant, and the fuzzer did
  not count a value computed from a known one. It reproduces on anja with
  clang 21: over the generator's 2,001 values, `cos(sin(c))` of a literal
  differs from the read chain at 34. The kernel is right and the fuzzer was
  wrong. Now the result of arithmetic, a comparison or a math function whose
  operands a kernel knows is known too ([Compiler regression
  tests](#compiler-regression-tests)), the case has one fold point in LLVM's
  reference, and `codegen.fuzz` runs it at 16 steps as
  `pinned-seed-3201764462`.

## Sanitizers

`-DINTELLECT_ENABLE_SANITIZERS=ON` (or the `sanitize` preset) builds the
library, the CLI and every test or example program that links
`intellect::intellect` with AddressSanitizer and UndefinedBehaviorSanitizer.
It needs GCC or Clang on Linux or macOS with the sanitizer runtime installed;
anything else, including Windows, MSVC and MinGW, is a configuration error
rather than a silently unsanitized build. UBSan is built with
`-fno-sanitize-recover=all`, so any report fails the test. The `sanitize` and
`ci-sanitize` configure presets compile `Debug` with `-g -O1` (keeping
assertions and stack traces without `-O0` sanitizer overhead), and their test
presets set `abort_on_error=1` in `ASAN_OPTIONS` and
`UBSAN_OPTIONS`, so a report ends the process with SIGABRT rather than exit
code 1, plus initialization-order checks and stack traces; LeakSanitizer stays
at its platform default, which is on for Linux. Some CLI checks expect exit
code 1 and `error:` on stderr, which a UBSan `runtime error:` would otherwise
match, so the CLI harnesses (`tools/run_tests.py cli` and `execution.cli`)
fail any check whose output holds a sanitizer report, with or without those
options. The option is off by default and adds nothing to the build or to
consumers' flags while off.

```sh
cmake --preset sanitize -G Ninja -DCMAKE_CXX_COMPILER=clang++
cmake --build --preset sanitize --parallel
ctest --preset sanitize --parallel 4
```

Not covered: kernels the JIT and the backend tests generate and compile at run
time are built by `INTELLECT_JIT_CLANG` or the JIT default compiler without
sanitizer flags, programs registered with `STANDALONE` (such
as the sleeper) are not instrumented, and nothing on the GPU is checked. On a
machine with Dawn and a GPU, LeakSanitizer reports allocations that the Vulkan
driver makes through `libdbus`, so `example.bench_suite.webgpu` fails in a sanitizer build
there. Hosted CI has no Dawn, so its sanitizer job skips those tests.

## Continuous integration

`.github/workflows/ci.yml` runs on Ubuntu 24.04 without a CUDA toolkit or GPU
on every pull request targeting `main`, once a week on `main` (Monday 06:00
UTC) to keep `main`'s ccache entries warm, and on manual dispatch (**Actions >
CI > Run workflow**). Pushes to `main` do not re-run the suite after a pull
request merges.

Each run starts two lightweight jobs in parallel:

- **Classify changes** (`changes`) checks out the pull request's merge commit
  (`fetch-depth: 2`) and runs `tests/tools/classify_ci_changes.py` to decide
  between `docs` and `full` mode (scheduled and manual runs always use `full`).
  A pull request that changes only documentation pages or assets under `docs/`
  (except `docs/testing.md`, which `tools.suite_policy` validates against the
  configured CTest inventory), root-level Markdown files, `zensical.toml`,
  `requirements-docs.txt`, `benchmarks/README.md`, or top-level
  `benchmarks/studies/*.md` gets `docs` mode and skips the C++ test matrix.
  Any other change — including code, tests, build files, workflows, scripts,
  `.claude/`, invalid paths under `benchmarks/`, scripts under `docs/`, files
  moved out of code into `docs/`, empty diffs, or git/shallow-checkout
  fallbacks — runs the full C++ matrix.
- **Check documentation** (`docs`) runs on every pull request and validates the
  site with `python -m zensical build --clean --strict`, plus
  `test_pytorch_state.check_docs()` so edits to `docs/api.md` cannot drift from
  the optimizer converter snippets tested by `nn.pytorch_state`.

When the mode is `full`, the **test** matrix runs on Ubuntu 24.04 across three
configurations (two shards each). Hosted CI covers Linux CPU, ASan/UBSan, and
documentation checks; nothing in hosted CI runs on Windows, macOS, MSVC, or a
GPU. For code changes touching GPU or local-only paths, the developer also runs
the full local suite with every prerequisite the machine has and its `REQUIRE`
switches on (recording `Full suite on <sha>: N tests, 0 failed`, the machine,
and any skipped tests in the pull request's Verification section;
`python3 scripts/verify.py` automates label selection, `--full`, and
shared-machine locking), along with an independent review of the final diff.

| Configuration | Preset | C++ compiler | JIT and test compiler |
|---|---|---|---|
| `gcc-13-debug` | `ci-debug` | `g++-13` | `clang-18` |
| `clang-18-release` | `ci-release` | `clang++-18` | `clang-18` |
| `clang-18-asan-ubsan` | `ci-sanitize` | `clang++-18` | `clang-18` |

The `ci-*` presets use Ninja and turn examples on. Each configuration runs the whole registered
suite, including `deep.*`, the examples, the CUDA source checks and the viewer's
Node.js tests (the job fails if Node.js is not found). CUDA hardware and NVRTC tests are not
registered without `INTELLECT_ENABLE_CUDA`, and `asm-windows` skips on Linux;
the [CUDA CI](#local-gpu-runner) workflow runs both. `clang-18-release` installs
CPU PyTorch 2.15, safetensors 0.8 and NumPy 2.5 in a virtual environment and configures
with `INTELLECT_REQUIRE_TORCH=ON`, so the `nn.pytorch*` tests run there and
cannot skip.
Test presets print output on failure and fail when no tests match.

The build compiles through ccache. Each job restores the newest
`ccache-<configuration>-*` cache from its pull request or `main`. Shard 2 saves a
new one after a successful build, even if tests fail later. The Build step's
log ends with the hit rate. `CCACHE_MAXSIZE` caps each cache at 200 MB. Only the
library and test programs go through ccache. The tests compile generated kernels
without it, and every numerical check runs.

`.github/workflows/clean-caches.yml` runs `tests/tools/clean_actions_caches.py`
every six hours (and as a dry run on pull requests that modify it) to delete
Actions cache entries belonging to closed or merged pull requests and older
superseded `ccache-<configuration>-<sha>` entries on open pull requests, while
keeping branch caches such as `main`'s so they are not evicted under GitHub's
10 GB repository cache limit.

Each backend group (`c`, `llvm`, `asm-*`, and their `schedule.` versions)
compiles its kernels as one joined source file, so the compiler starts once
per group rather than once per kernel. Users compile each kernel on its own,
so before joining, the runner fails any kernel that calls a function it does
not declare itself. Line markers keep C and assembly diagnostics pointing at
the kernel's own file. LLVM IR has none, so when a joined compile fails the
runner keeps the joined source in a `joined-*` directory next to the kernels
and names it in the failure.

The suite is split into four named groups:

- Numerical correctness and code generation, including neural-network tests,
  CUDA and WebGPU source checks, deep tests and graph fuzzing.
- JIT and execution.
- Scheduling, including structural regression checks.
- Tooling and visualization.

Each configuration runs as two jobs, `<configuration> (shard 1)` and
`<configuration> (shard 2)`. Both build, then each runs its shard's groups as
named steps. Shard 1 runs the codegen group, and shard 2 runs the other
three. `SHARDS` in `tests/tools/run_ci_group.py` defines the split. The
runners have two cores, which the tests keep busy, so a second job is the way
to run more tests at once.

The split rests on measured step times. In CI runs 41978357186 and
41980206803 (ubuntu-24.04, two cores, warm cache), the ASan codegen step took
497 and 484 s against 440 and 376 s for the other three groups together. The
Release and GCC Debug jobs' two shards finished within 60 s of each other. The extra build took 2 to
13 s with a warm cache. A cold build takes 104 to 306 s per job, and both
shards pay it in parallel. Those runs had examples off. Rebalance `SHARDS` when the step times in a run's job
summaries drift apart.

`tests/tools/run_ci_group.py` owns the label filters. Its `--check` mode asks
CTest for each group's actual inventory, including automatically selected
fixtures, and fails unless every registered test runs in exactly one group,
every group belongs to exactly one shard, and every suite label the filters
name has at least one test. `tools.ci_groups` also checks that the workflow
matrix lists each shard in `SHARDS` and that the filters name every suite in
`INTELLECT_TEST_SUITES`.
The configuration step runs this check, so a newly added suite cannot silently
lose CI coverage. Examples run in the execution group unless another of their
labels places them. `cuda` and `webgpu` tests belong to the codegen group,
except those with the `schedule` label, which the schedule group lists with
`--fixture-exclude-any ^cuda_driver$` so that `cuda.smoke`, which sets up the
CUDA driver fixture, counts once. `tools.suite_policy` runs the same check on
every local build, so configurations with GPU tests are checked as well. A
`--group` run refuses a group whose tests need a fixture it does not set up,
as the schedule group's do in a CUDA build: the groups are for the CPU
configurations above, and GPU tests run through `ctest` directly. Later groups
still run after a test failure, provided the build succeeded and the job was
not cancelled. Any failed group fails the job.

Every job uploads `test-results-<configuration>-<shard>` with separate JUnit reports, console logs
and CTest `LastTest*.log` files for each group under `ci-results/<group>/`,
plus `CMakeCache.txt` and the configure log, even when tests fail.
Failed jobs also upload `test-work-<configuration>-<shard>`: the generated kernels, drivers and
traces from the per-configuration work directories, including the fuzz cases,
without compiled programs. Configuring writes the list of work directories to
`test-work-dirs.txt` in the build directory, one for each `intellect_test_work_dir`
call, and the job uploads those.

The same commands run locally on Linux, with the compilers spelled out as in
the workflow:

```sh
cmake --preset ci-debug -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_C_COMPILER=gcc-13 \
  -DINTELLECT_JIT_CLANG=clang-18
cmake --build --preset ci-debug --parallel
ctest --preset ci-debug --parallel 4
```

To add a configuration, add its name to the matrix `name` list and an
`include` entry with its `preset`, `cxx`, `cc` and extra apt `packages`; a new
preset inherits the hidden `ci` preset. To change group membership, edit
`GROUPS` in `tests/tools/run_ci_group.py`; to change the split, edit `SHARDS`
and, if the count changes, the matrix `shard` list. Verify:

```sh
python tests/tools/run_ci_group.py --preset ci-debug --check
python tests/tools/test_ci_groups.py
python tests/tools/run_ci_group.py --preset ci-debug \
  --build-dir build/ci-debug --parallel 4 --group codegen
```

Keep every test assigned once. Avoid broadly excluding `cuda`, which would
also drop source checks that run without a GPU.

## Local GPU runner

`.github/workflows/cuda.yml` is a separate, manual-only workflow named
**CUDA CI**. It targets a Windows x64 runner with the custom label
`intellect-gpu`. CPU and sanitizer jobs continue to use GitHub-hosted Ubuntu.
The GPU workflow builds once with MSVC in Release, then runs CUDA source and
NVRTC compilation tests, followed by all tests labeled `hardware`, including
the execution API, scheduling and residency tests, and finally every
other test, labeled neither `cuda` nor `hardware`. The three selections
together run every registered test, including `asm-windows`, which only a
Windows C compiler can run. It uploads separate JUnit reports and logs as
`cuda-results-windows`.

The runner prerequisites do not include Dawn, so `webgpu.hardware`,
`webgpu.threads`, `webgpu.smollm_cache`, `webgpu.dawn_release` and `webgpu.browser` skip there
and on Ubuntu; no CI job runs them. Setting `INTELLECT_DAWN` in the runner
environment, and configuring `INTELLECT_CHROMIUM` for the browser test, would
let them run. Run them locally on a machine with Dawn and a GPU, as
[WebGPU](webgpu.md) describes.

The `ci-cuda` preset enables CUDA and `INTELLECT_REQUIRE_CUDA_TESTS`, so missing
hardware or runtime prerequisites fail instead of skipping. Examples are on,
so the CUDA example and benchmark tests run here.
CTest runs at most two hardware tests at once on the GPU's two slots, and
workflow concurrency allows one GPU run at a time across branches. The job has
a 90-minute timeout.

The runner application must be running for GitHub to dispatch work to it. If
the PC is asleep or the runner is stopped, the workflow stays queued. Start
the runner when needed, launch **Actions > CUDA CI > Run workflow**, and stop
the runner with Ctrl+C after the job finishes. This runs repository code with
the runner account's permissions; dispatch only code you trust.

### Machine prerequisites

Install Git, CMake with support for your Visual Studio version, MSVC x64,
Python 3.9+, Clang 15+, an NVIDIA driver, and CUDA
headers/import libraries plus NVRTC and its builtins library. A complete CUDA
toolkit works; this project uses NVRTC and the Driver API, so `nvcc` is not
required. The current machine uses the existing assembled CUDA 12.8.1 SDK,
copied outside the development checkout, rather than a full toolkit install.
Its `README-provenance.md` and `assembly.json` record the NVIDIA packages and
locally generated import libraries.

Set these environment variables before starting the runner:

- `INTELLECT_GPU_CUDA_ROOT`: CUDA SDK root containing `include`, `lib` and `bin`.
- `INTELLECT_GPU_CLANG`: path to clang, for the JIT and the tests.
- `INTELLECT_GPU_PYTHON`: path to the Python executable.
- `INTELLECT_GPU_GENERATOR`: installed Visual Studio CMake generator, such as
  `Visual Studio 18 2026`.

Put `cmake`, `ctest`, `git` and `nvidia-smi` on the runner's PATH. Register the
runner for this repository with the custom label `intellect-gpu` using
[GitHub's setup instructions](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/add-runners).
Keep the runner and its `_work` checkout outside your development checkout.
The workflow uses `persist-credentials: false` for checkout.

### This PC

The repository runner is `intellect-rtx3060ti`, installed in
`D:\actions-runner\intellect-gpu`, with an RTX 3060 Ti. Its prerequisites are
set in `runner-env.ps1` there, and its CUDA SDK is in `cuda-sdk`. There is no
Windows service or automatic startup task. Start it in a PowerShell terminal:

```powershell
powershell -NoProfile -File D:\actions-runner\intellect-gpu\Start-GpuRunner.ps1
```

Keep that terminal open while jobs run. Ctrl+C stops the listener. Do not commit
the runner directory, which contains its GitHub credentials. Check its online
status under **Settings > Actions > Runners**.

The equivalent local configure command, after loading the runner environment,
is:

```powershell
. D:\actions-runner\intellect-gpu\runner-env.ps1
cmake --preset ci-cuda -G "$env:INTELLECT_GPU_GENERATOR" -A x64 `
  "-DCUDAToolkit_ROOT=$env:INTELLECT_GPU_CUDA_ROOT" `
  "-DPython3_EXECUTABLE=$env:INTELLECT_GPU_PYTHON" `
  "-DINTELLECT_JIT_CLANG=$env:INTELLECT_GPU_CLANG"
cmake --build --preset ci-cuda --parallel 2
ctest --preset ci-cuda -L '^cuda$' -LE '^hardware$' --parallel 2
ctest --preset ci-cuda -L '^hardware$' --parallel 2
ctest --preset ci-cuda -LE '^(cuda|hardware)$' --parallel 2
```

[Documentation home](index.md)
