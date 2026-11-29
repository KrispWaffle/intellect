---
name: verify
description: Pick the CTest labels a change to intellect needs, run them safely on a machine other agents share, and write the pull request's Verification section. Use after changing code in this repository and before a commit, a review, or a pull request.
---

# Verify a change

Run the tests your change can break, run them without disturbing other agents
on the same machine, and write down what ran. `AGENTS.md` ("Build and check")
has the rules. This skill has the commands and the known traps.

## Pick the labels from the changed paths

List every path the branch changes, committed or not:

```sh
git diff --name-only --no-renames "$(git merge-base origin/main HEAD)"
git ls-files --others --exclude-standard
```

A changed path matches each row below whose path it starts with (a directory,
ending in `/`), equals (a file), or matches (a `*` pattern). Take the union of
the labels of every matching row. `tools.suite_policy` fails when this table
names a label that no test can carry, names a path that does not exist, or
leaves a directory under `src/` without its own row.

| Changed path | Labels |
| --- | --- |
| `src/intellect.hpp` | `unit` |
| `src/frontend/` | `unit`, `deep`, `nn` |
| `src/frontend/resident_training*` | `residency`, `hardware` |
| `src/compiler/` | `unit`, `backend`, `deep`, `fuzz`, `schedule`, `source` |
| `src/compiler/program_plan*` | `execution` |
| `src/render/` | `unit`, `backend`, `fuzz`, `execution` |
| `src/runtime/` | `jit`, `execution` |
| `src/runtime/schedule_search*` | `schedule` |
| `src/runtime/function*`, `src/runtime/placement*` | `cuda`, `nerve`, `webgpu`, `hardware` |
| `src/backends/cuda/` | `cuda`, `hardware` |
| `src/backends/nerve/` | `nerve`, `hardware` |
| `src/backends/webgpu/` | `webgpu`, `hardware` |
| `src/backends/webgpu/dawn/` | `webgpu`, `hardware` |
| `src/cli/` | `cli` |
| `src/cli/main.cpp` | `viz` |
| `src/cli/source_runner*` | `examples` |
| `src/viz/` | `viz` |
| `src/support/` | `jit`, `cli` |
| `src/support/mapped_file*`, `src/frontend/state_dict*` | `nn`, `execution`, `hardware` |
| `tests/support/` | `unit`, `backend`, `schedule`, `fuzz`, `jit` |
| `tests/support/cuda_*` | `cuda`, `hardware` |
| `tests/support/gpu_*` | `fuzz`, `webgpu`, `hardware` |
| `tests/codegen/` | `codegen` |
| `tests/codegen/graph_fuzz_gpu*` | `fuzz`, `hardware` |
| `tests/jit/` | `jit` |
| `tests/nn/` | `nn` |
| `tests/viz/` | `viz` |
| `tests/schedule/` | `schedule` |
| `tests/execution/` | `execution` |
| `tests/execution/*cuda*` | `execution`, `hardware` |
| `tests/execution/placement*` | `execution`, `nerve`, `hardware` |
| `tests/cuda/` | `cuda`, `hardware` |
| `tests/nerve/` | `nerve`, `hardware` |
| `tests/webgpu/` | `webgpu`, `hardware` |
| `examples/` | `examples` |
| `examples/basics/cuda*`, `tests/examples/test_cuda_bench.py` | `examples`, `hardware` |
| `examples/webgpu/` | `webgpu`, `hardware` |
| `examples/inkling/`, `tests/examples/inkling*` | `examples`, `hardware` |
| `tests/examples/`, `examples/benchmarks/` | `examples`, `tools` |
| `benchmarks/suite/` | `cli` |
| `tests/tools/`, `tools/`, `scripts/`, `cmake/`, `CMakeLists.txt`, `tests/CMakeLists.txt`, `CMakePresets.json`, `.github/workflows/`, `docs/testing.md`, `.claude/skills/verify/` | `tools` |
| `tools/run_tests.py`, `tools/neuron_driver.c` | `unit`, `backend`, `cli` |
| `tools/run_cuda_test.py` | `cuda`, `hardware` |
| `scripts/fetch_dawn.py` | `webgpu`, `hardware` |
| `tools/expect_output.py` | `examples` |

A `*` stays within one directory. Paths no row matches need no tests:

- For any change under `docs/`, `zensical.toml` or `requirements-docs.txt`,
  run the strict docs build. Install
  `requirements-docs.txt` into a Python first, then run
  `python -m zensical build --clean --strict`.
- Study writeups under `benchmarks/studies/*.md` and `benchmarks/README.md` need
  no tests. Do not commit raw captures or scripts under `benchmarks/`;
  `tools.suite_policy` rejects them.
- Other files at the repository root, such as `README.md` and `AGENTS.md`, need
  no tests.

Build, then run the union with anchored regular expressions. CTest selects a
test when any of its labels matches, so an unanchored `-L c` also selects every
label that contains a `c`.

```sh
flock -s /tmp/intellect-quiet.lock cmake --build --preset debug --parallel 3
flock -s /tmp/intellect-quiet.lock ctest --preset debug --parallel 4 --output-on-failure \
    -L '^(unit|backend|schedule)$' -LE '^hardware$'
```

`ctest` does not build, so build after every edit. Add `-N` to list the
selection without running it.

If the union contains `hardware`, leave `hardware` out of `-L`, drop
`-LE '^hardware$'`, and take the GPU lock as well:

```sh
flock -s /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock \
    ctest --preset debug --parallel 4 --output-on-failure -L '^(cuda|nerve)$'
```

A selected test's fixture setup runs even when the setup is not selected
(`unit` before `c`, `asm-*`, `llvm` and `cli`; `schedule.unit` before the
`schedule.*` backend groups; `cuda.smoke` before the tests that need the CUDA
driver fixture).

## Share the machine

Several agents build, test and time on the same machine.

- Before you start a build or a test run, look for `/tmp/intellect-quiet.wanted`.
  If `find /tmp/intellect-quiet.wanted -mmin -45` prints it, another agent is
  waiting to take timings. Wait until the file is gone.
- Hold `/tmp/intellect-quiet.lock` shared for every build and test run. When a
  run includes `hardware` tests, take `/tmp/intellect-gpu.lock` after it, for
  the whole run. CTest's GPU slots hold only within one `ctest` run, and on
  the RTX 3060 Ti and the RTX 5070 a run's GPU tests held the GPU for nearly
  all of it, so taking the lock per test did not finish two runs sooner
  (`docs/testing.md`, "The GPU lock").
- Unless you know the machine is yours alone, build with `--parallel 3` and
  test with `--parallel 4`.
- To time something, create `/tmp/intellect-quiet.wanted`, then take the quiet
  lock exclusive and the GPU lock after it. `flock` lets new shared holders in
  ahead of a waiting exclusive request, so without the file a timer can wait
  forever. If the file exists and is less than 45 minutes old, another timer
  owns it, so wait until it is gone. An older file is left over from a timer
  that died, so delete it. Remove your own file on exit, even after an
  interruption:

  ```sh
  (
    set -C; : > /tmp/intellect-quiet.wanted || exit 1
    trap 'rm -f /tmp/intellect-quiet.wanted' EXIT
    trap 'exit 1' INT TERM
    flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock ./time_it.sh
  )
  ```

  A `sh` script that traps nothing skips its EXIT trap when a signal ends it,
  and a trapped signal runs only after the current foreground command ends, so
  trap INT and TERM. A script that creates the file later, as the dated
  `run_passes.sh` scripts do after 30 minutes of waiting, writes its PID to a
  new file next to it and links that into place, then removes its own name
  (`echo $$ > FILE.$$ && ln FILE.$$ FILE; rm -f FILE.$$`). The request then
  appears whole, with a fresh time, or not at all, and the link fails if
  another timer's file is there. On exit it removes the file only if it still
  holds that PID.

  Wrap only a command that takes neither lock itself, or it waits on your own
  lock forever. `intellect bench --suite` on a Release build takes the
  quiet lock, and the GPU lock when it runs on CUDA. It exits 75 if another
  process holds one, and counts a lock it inherited as its own.

## Configure so missing prerequisites fail

A test that lacks a prerequisite exits 77, and CTest counts it as skipped, not
failed. Configure every prerequisite the machine has, and require it:

```sh
cmake --preset debug -DBUILD_TESTING=ON -DINTELLECT_ENABLE_CUDA=ON \
    -DINTELLECT_TORCH_PYTHON="$TORCH_PYTHON" -DINTELLECT_CHROMIUM="$CHROMIUM" \
    -DINTELLECT_REQUIRE_CUDA_TESTS=ON -DINTELLECT_REQUIRE_NERVE_TESTS=ON \
    -DINTELLECT_REQUIRE_WEBGPU_TESTS=ON -DINTELLECT_REQUIRE_TORCH=ON
export INTELLECT_DAWN="$DAWN"
```

- `TORCH_PYTHON` is a Python with torch 2.4 or later and safetensors. Without
  it, CMake uses the Python it found, which usually has no torch.
- `CHROMIUM` is a Chromium or Chrome binary, such as Playwright's
  `~/.cache/ms-playwright/chromium-<n>/chrome-linux/chrome`.
- `DAWN` is the Dawn library. `python scripts/fetch_dawn.py --output build/dawn`
  writes `build/dawn/libwebgpu_dawn.so`. Export `INTELLECT_DAWN` in the shell
  of every `ctest` run, because `webgpu.dawn_release` reads the environment, not
  the CMake cache.
- If CMake turns CUDA off because it found the toolkit's stub `libcuda.so`
  ("toolkit stubs cannot run programs"), add
  `-DCUDA_cuda_driver_LIBRARY=/usr/lib/x86_64-linux-gnu/libcuda.so`.
- Leave out a switch only for a prerequisite the machine lacks, and name it in
  the Verification section. The cache keeps every switch, so turn a switch off
  with `=OFF`, not by leaving it out. On a machine without CUDA, pass
  `-DINTELLECT_ENABLE_CUDA=OFF` and `-DINTELLECT_REQUIRE_CUDA_TESTS=OFF`. Clear
  a path such as `INTELLECT_TORCH_PYTHON` with `-U INTELLECT_TORCH_PYTHON`.
- Node.js on `PATH` registers `viz.layout`, `viz.profile`, `viz.download` and
  `viz.stages`. Without it they are missing, not skipped. Check that
  `ctest --preset debug -N -R '^viz\.'` lists them.

With all of them, a full run skips only `asm-windows` and
`schedule.asm-windows`, which need a Windows C compiler. A few tests skip for
reasons no switch covers, such as `jit.thread_limit` run as root. Read the list
under "The following tests did not run" before you call a run clean.

## Known traps

- If you edit a file under `src/` during a full run, the benchmark tests such
  as `example.cuda_bench` and `example.cpu_schedule_bench` fail with
  `stale benchmark binary`. Rebuild and rerun each test that says so. Nothing
  is broken.
- An edit made while `make` compiles that file can leave an object newer than
  the edit, so the next build skips it and the tests run the old code. If a
  failure contradicts the source, such as an inventory naming a case the
  source has, `touch` the file and rebuild before you debug.
- With `~/.nv/ComputeCache` empty, the CUDA driver compiles every kernel's PTX
  again, and the first CUDA runs are many times slower. On 2026-11-15,
  `examples/training/transformer.cpp --cuda --steps 20 --layers 1` took 51.7 s
  cold and 3.4 s warm. Deleting
  intellect's own cache does not empty it. Before you time CUDA compiles, run
  once to warm it, or report the cold and warm times separately.
- GCC 13 at `-O2` can use tens of gigabytes on one generated C kernel
  (`benchmarks/studies/2026-11-18-gcc13-vrp.md`: 54 GB after 90 s). The renderer avoids
  the known case, and the JIT stops a compiler that passes
  `JitOptions::compile_memory_limit` (by default half the machine's memory, at
  most 16 GiB) with an error that names the stage. A compiler you start
  yourself has no such limit. If it is GCC 13 and it compiles generated code,
  run it under one:
  `systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 <command>`.
- `cmake --preset debug` without `-DCMAKE_CXX_COMPILER` builds the library and
  the tests with the system's `c++`, which is GCC on Ubuntu, even where clang
  is installed. clang then compiles only the JIT's kernels. For a clang build,
  configure with `-DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++`, and
  name the compiler that built the tests in the Verification section, beside
  the JIT's. A GCC build and a clang build of the same commit can disagree
  where a test depends on unspecified behavior, such as the order in which a
  call's arguments draw random numbers.
- A test that fails and then passes on a rerun is flaky. `AGENTS.md` says what
  to do. The two traps above with a known cause and fix are not flakiness.

## Checks outside CTest

- **Examples through the CLI.** After a change to `src/cli/` or `src/runtime/`,
  run an example the way a user does. `simple.cpp` picks CUDA when it can, so
  hide the GPU for a CPU check:
  `CUDA_VISIBLE_DEVICES=-1 flock -s /tmp/intellect-quiet.lock build/debug/intellect examples/basics/simple.cpp`.
  The `example.*` tests run them all.
- **Fuzz seeds.** `codegen.fuzz` runs 16 graphs from seed 20261023. A failing
  graph prints the arguments that rerun it alone (`--seed S --cases 1`), and
  `ctest --preset debug -N -V -R '^codegen\.fuzz$'` prints the full command
  line. For more seeds, run that command with another `--seed` and up to
  `--cases 128`. Drop `--require-families` for a run of a few seeds, because it
  fails when the run draws too few kinds of operation.
  `python3 scripts/fuzz_sweep.py build/debug` draws a fresh seed, prints it,
  and runs every fuzz backend the build has with more cases, under the locks
  and a memory cap; `--long` is for an idle machine. Run the quick sweep once
  on each machine before a set of pull requests merges, and paste its last
  line into the pull request. A seed that finds a bug becomes a pinned case in
  the owning suite (`docs/testing.md`, "Fresh-seed sweeps"). The GPU fuzzers write each graph to
  `build/debug/fuzz-gpu-work/<config>/<backend>/seed-<seed>/graph.txt`, whose
  first line is the arguments that rerun it.
- **WebGPU pages in headless Chromium.** Use the flags in
  `tests/webgpu/test_browser.py` (`GPU_FLAGS` and the command in `browse`).
  Without them Linux Chromium gives only SwiftShader or no adapter. Retry
  `requestAdapter({ powerPreference: 'high-performance' })` every 250 ms, because
  the first request after Chromium starts can return null. Check that
  `isFallbackAdapter` is false.
- **Profiling.** If `perf` cannot open events (`perf_event_paranoid` above 2),
  run `build/release/intellect profile --format csv PROGRAM.cpp ARGS`. Per
  call, a `function` row's time minus its `program` row's time is host work
  such as uploads. `intellect emit PROGRAM.cpp ARGS` prints each kernel's
  source.
- **Windows code from Linux.** Zig's clang and MinGW headers type-check `_WIN32`
  paths. In a scratch venv, `pip install ziglang==0.13.0`, set
  `ZIG_GLOBAL_CACHE_DIR` and `ZIG_LOCAL_CACHE_DIR` to a scratch directory, and
  compile each file to an object (`-fsyntax-only` fails):

  ```sh
  python -m ziglang c++ -target x86_64-windows-gnu -std=c++20 -fexperimental-library -Wall \
      -I src -I tests -I build/debug/generated -DINTELLECT_VERSION='"0"' \
      -DINTELLECT_ENABLE_CUDA=0 -c -o "$SCRATCH/x.o" FILE.cpp
  ```

  This checks that the code compiles. Say in the pull request that MSVC and
  runtime behavior on Windows stay unverified.

## Write the Verification section

List what ran, on which commit and machine, and what it showed:

- One line for the final full suite, on the pull request's final head:
  `Full suite on <sha>: N tests, 0 failed`. Follow it with the machine (CPU,
  GPU, the C++ compiler that built the tests and the JIT's clang), the `REQUIRE` switches that were on, and each skipped test
  by name.
- For a change with no code, name the reason instead of a full suite, such
  as "Docs only: `zensical build --clean --strict` passes".
- The labels you ran on commits after the full suite, and why they cover the
  change.
- Each new check, and that it fails without the change.
- Any measurement, with the compiler, device, shapes and schedule, as
  `AGENTS.md` asks.
- What you could not run and why, such as no GPU or a Windows-only path.
