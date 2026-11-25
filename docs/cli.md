# Command line

Use `intellect program.cpp` to compile and run a C++ program. The CLI also
inspects, profiles, or generates kernel code.

Build it with the [quickstart](getting-started.md#1-build-the-cli). The commands
below assume the executable is on PATH. For a Release build, it is
`build/release/intellect`, or `build/release/Release/intellect.exe` with Visual
Studio. For other Windows generators, add `.exe`.

Run `intellect` or `intellect --help` for the command overview. Each command also
accepts `--help`, such as `intellect run --help`.
`intellect --version` prints the version, which is set in the `project()` call
of the top-level `CMakeLists.txt`. `doctor` prints it first.

## Run programs

```sh
intellect examples/basics/user_kernel.cpp
intellect examples/basics/basic.cpp
intellect run matmul
```

`intellect TARGET` is shorthand for `intellect run TARGET`. A target is a
`.cpp`, `.cc`, or `.cxx` file, or one of the built-in kernels `neuron`,
`mul-add`, `matmul`, `reduction`, and `broadcast`. Run an example from its
source file.

Put CLI options before the target, either before or after the command. Arguments
after a program target pass to it unchanged. For programs, `--` passes through
along with everything after it, including literal `--viz`. Kernel factories take
no arguments and reject trailing options or arguments.

`--viz` and `--no-viz` also work after the target and take no value. `--viz`
records the program's kernels and opens the viewer after a successful exit.
`--no-viz` disables tracing even when the inherited `VIZ` environment variable
enables it. The last flag wins if repeated. `VIZ_PATH`, `VIZ_PORT`,
`VIZ_BROWSER`, `VIZ_RELAY` and `VIZ_RELAY_KEY` still apply. On a remote machine, `intellect relay`
lets you open the viewer from your own browser by code; see
[view from another computer](viz.md#view-from-another-computer).

```sh
intellect examples/basics/simple.cpp --viz
intellect profile examples/basics/simple.cpp --viz
```

With `emit`, `bench`, `inspect`, or `profile`, `--viz` prints the command's output
before opening the viewer. Press Ctrl+C to stop it. Set `VIZ_PATH` to save the
trace to a file instead. Profiling opens the **Profiler** tab's **Timeline** view.
See [finding slow kernels](#finding-slow-kernels) and
[visualizing compilation](viz.md).

The benchmark workers in `examples/benchmarks/` are separate programs; see
[Benchmarks](benchmarks.md).

### Discover devices and saved runs

`intellect list` shows the available subjects. These commands inspect cached
builds, devices, and saved traces without running a user program:

```sh
intellect list cache
intellect list cache --cache-dir build/program-cache
intellect list devices
intellect list devices --probe
intellect list trace capture.html
intellect list trace capture.json --format csv
```

| Subject | Information |
| --- | --- |
| `cache` | Artifact directory, source, compiler, manifest, compiler flags, recorded-input validity, and disk usage in bytes. |
| `devices` | CPU backends and compiler discovery; CUDA device indices, names, total memory in bytes, and driver/NVRTC information when this build supports CUDA; WebGPU adapters as `webgpu:N`, with their backend and largest binding, or why Dawn did not load. |
| `trace FILE` | Recorded graph IDs, compiled kernel IDs, names, backends, output shapes, source locations, schedule modes, and stage schedules. |

Options may precede or follow the subject. `--format auto|table|csv` works for
every subject. `auto` selects tables in a terminal and CSV when piped. Put `--`
before a trace filename beginning with a dash. `--cache-dir DIR` applies only
to `list cache`.

Cache inspection reads existing artifacts without creating or deleting them.
The terminal view groups entries by source file, with shortened IDs, readable
sizes, status counts, and a summary of the listed size. Paths below the current
directory are relative. Reasons for stale or damaged entries appear below
their rows. Use `--format csv` for the complete IDs, paths, compiler
configuration, and flags. `valid` means the recorded source, manifest, and
dependency contents still match, and the linked libraries keep their recorded
size and modification time. It does not test the compiler or execute the cached
program. Changed inputs are `stale`, absent executables are `missing`, and
damaged indexes are `invalid`. Entries without build metadata are `unknown`.
An artifact whose inputs match but which no index selects is `unindexed`; the
next build removes it once it is an hour old, or sooner when the cache is over
its size limit. An absent cache is an empty list.

The terminal view of `list devices` puts each device's details beside its row,
or below it in a terminal too narrow for that. A GPU's name and memory lead its
details. Use `--format csv` for the memory in bytes and for the loader's error
when Dawn does not load, which `intellect doctor` prints too.

Both terminal views wrap to the terminal's width, or to `COLUMNS` when it is
set, between 40 and 100 columns.

Device discovery checks prerequisites without compiling a probe. The labels
`compiler found` and `device found` report what it found. Use `doctor` for
diagnostics.

Add `--probe` or `--p` to compile and run `x * 2 + 1` on a three-element input
with each discovered CPU backend, CUDA device, and WebGPU adapter, then check the output.
Rows show `probe passed`, `probe failed`, or `unavailable`. The command exits
with status 1 if any attempted probe fails or none passes, and 0 otherwise.
An unavailable optional backend alone does not fail the command. Both flags work
before or after `devices` and apply only to this subject.
Native probes use files in the system temporary directory and remove them after
the check. They always run the compiler and never read or fill the JIT
[module cache](api.md#module-cache). CUDA probes may populate the driver cache.

Trace inspection accepts raw JSON or the self-contained HTML saved with
**Download** or `VIZ_PATH`. It needs neither the original source nor a working
compiler, GPU, or build manifest. It reports only what the trace recorded.
Use `inspect program.cpp` to execute the program and capture a new inventory.

See [operations and backend restrictions](operations.md),
[gradients and training](api.md#gradients-and-training), and
[performance schedules](performance.md) for reference information.

### C++ files

A file with `main()` compiles and runs as an ordinary program. Its arguments,
standard streams, and exit status pass through. The program chooses its own
device and execution settings through the C++ API. Use `run` or the shorthand.
`emit` and `bench` also accept ordinary programs with no exported kernel hook:

```sh
intellect examples/basics/simple.cpp
intellect emit --output kernel.c examples/basics/simple.cpp
intellect bench --warmups 5 --samples 30 examples/basics/simple.cpp
```

For a program with `main()`, both commands execute the program, including
file writes and other side effects. `emit` captures source from each successful
kernel compilation. Unlike graph-only emission, this needs the program's runtime
compiler and, for CUDA programs, its GPU. Device and backend remain choices in
the program: `simple.cpp` uses CUDA when it is available, so on a GPU
machine the example above writes CUDA source. The CLI rejects graph override flags such as `--device` and `--emit`.
Program arguments go after the filename. Program stdout is redirected to stderr;
only captured source or the command's report goes to stdout, after a successful exit.
Nonzero exit codes pass through without publishing partial results.

### Reading reports

`inspect`, `profile`, and kernel `bench` show aligned tables when stdout is a
terminal. Program output has a separate label on stderr. Redirecting or piping
stdout produces CSV, without headings or explanatory text.
Choose explicitly with `--format table`, `--format csv`, or `--format auto`
before the target.

```sh
intellect inspect simple.cpp
intellect profile simple.cpp
intellect bench simple.cpp
intellect profile --format csv simple.cpp > profile.csv
intellect inspect --format table simple.cpp > inspection.txt
```

Inspection displays a scalar shape as `scalar` and an empty input list as `none`.
The profile table shows successful calls, failures, total time, and average time
in milliseconds, slowest first within each section. CSV keeps ID order and also
includes minimum and maximum times. Failed calls do not contribute to durations;
a row with only failures displays dashes and sorts last.
Program, resident, function, training step, and stage timings appear in
separate sections because their durations overlap.

Tables for C++ files show each kernel's source location, such as
`train.cpp:12`, and CSV adds it as a final `source` column. See
[source locations](#source-locations). Built-in graphs and `intellect_kernel()`
files have no source location; their tables omit the column and their CSV
leaves it empty.

The benchmark table shows warmup and sample counts with median, minimum, and
maximum times in milliseconds. A profile's first call can include setup and
tuning, while the benchmark measures repeated calls after warmup. Both include
synchronous CUDA transfers. Setup and tuning can cause the reported times
to differ.

`bench` samples each compiled `JitKernel`, `CudaJitKernel`, or `Kernel` on its
first successful main-thread `run()` or `run_into()` call. It runs that call
once for a reference, then performs the requested warmups and timed samples
with those inputs and device. It poisons the output before each repeat and checks
the result afterwards, both outside timing, so an unwritten result fails validation.
Later calls execute once with their current inputs, including after rebinding.
CSV contains one row per sampled kernel, with a `kernel_id` assigned in successful
compilation order. Moving a kernel preserves its ID and sampled state. Separate compilations get
separate rows even if their source and names match. Kernels that never run have
no benchmark row. Timing excludes compilation, program printing, and capture
file writes. CUDA timings include synchronous host transfers. Repeats can change diagnostic counters such as CUDA graph statistics.
Only the first successful call incurs warmups and samples.

### Inspection and kernel selection

`intellect inspect program.cpp` executes the program and lists its compiled
kernels. Its CSV output has columns
`kernel_id,kernel,backend,inputs,output,source`. Shapes use bracket notation, such as
`[2,3]`; multiple inputs are separated by semicolons. Scalars use `[]`.
Scratch arguments are omitted from the input shapes. Every successful compilation
gets an ID, including unused kernels and separate compilations of identical source.
Calls, moves, and input rebinding do not change it.

Use the ID to select one kernel:

```sh
intellect inspect train.cpp
intellect emit --kernel 2 --output selected.c train.cpp
intellect bench --kernel 2 --warmups 3 --samples 15 train.cpp
```

Selection still executes the whole program. Other kernels run normally.
The command emits or samples only the selected kernel. An unknown ID is an error.
Selecting a compiled kernel that never runs is also an error for `bench`.
IDs agree between commands when the program follows the same compilation order.
They are not persistent identifiers across source changes or different branches
of execution. `--kernel` is accepted only by `emit` and `bench`, before the target.
Each emitted kernel's header comment ends with its source location, as in
`// Captured kernel 2: kernel (train.cpp:12)`.

### Source locations

Reports name the line that called the public compile function:
`Kernel::compile`, `JitKernel::compile`, `CudaJitKernel::compile`,
`Optimizer::compile`, `nn::compile_resident`, or the call of a `jit()` function
that traced. Kernels compiled inside those functions report the same line.
For example, every stage or kernel of `optimizer.compile(loss)` reports that
line, and so do all stages of a resident training step. A file below the
working directory appears relative to it, with `/` separators; other files use
their absolute path.

Each of these functions takes a final `std::source_location` that defaults to
its caller. A helper that compiles on behalf of its callers can take one too and
pass it on, so its callers' lines appear instead of the helper's:

```cpp
Kernel compile_layer(const TensorPtr &out,
                     std::source_location where = std::source_location::current()) {
  return Kernel::compile(out, Device::cpu(), where);
}
```

Built-in graphs and `intellect_kernel()` factories have one kernel, ID 1.
Their `inspect` command generates the graph without compiling or executing its
kernel, including when inspecting CUDA source on a CPU-only build.
These commands accept built-in graphs and C++ files.

### Profiling normal execution

```sh
intellect profile train.cpp
intellect profile --compiler clang examples/basics/user_kernel.cpp
```

`profile` measures the calls the program makes, including stateful Program
and resident training execution. It does not add warmups, repeat calls, or
poison outputs. It accumulates call counts and durations instead of retaining
an event for each call. Full graph tracing remains off unless enabled separately.
Program stdout goes to stderr. The report is published only after a successful exit.

Profile times are host wall-clock durations in milliseconds, except the GPU
stage rows described below. Compilation is outside execution timing. Calls that
perform first-run tuning or synchronous transfers include those costs. These
are observations of the current run, not controlled benchmark samples.
`--warmups`, `--samples`, and `--kernel` do not apply to `profile`.

CSV columns are `kind,kernel_id,kernel,backend,calls,failures,total_ms,mean_ms,min_ms,max_ms,source`.
`kernel` rows summarize standalone calls; `stage` rows summarize Program
stages. A native stage row is host time. A CUDA or Nerve Program has stage rows
only when it turns on [stage timing](cuda.md#per-stage-timing); each row is then
the stage's GPU time, the sum of its launches' `stage_ms` entries. A Program
stage's name, in the `kernel` column of `profile` and `inspect` and in `emit`,
says what it computes:
`<name>_stage_<k>_<op>_<shape>`. `<name>` is the program's kernel name,
`kernel` by default, and `<k>` is the stage's index. `<op>` is its operation,
such as `matmul`, `exp`, `permute`, or `copy`, with a reduction written as
`reduce_sum`, `reduce_mean`, `reduce_max`, or `reduce_min`. `<shape>` is its
output shape with dimensions joined by `x`, or `scalar`. For example,
`kernel_stage_24_reduce_max_2x16x1` takes a maximum into a `[2,16,1]` output.
`program` rows time the executor, and `resident` rows include uploads,
execution, loss readback, and state commit. `function` rows cover a C or CUDA
`jit()` call, including CUDA uploads and downloads. `step` rows cover an
`Optimizer::compile` step call: uploads, execution, and downloads. C and CUDA
steps and resident steps run a `jit()` function, so each of their calls also
adds a `function` row. The last four use their first stage's or kernel's ID
and label the range. These
durations overlap, so do not sum different kinds. Profiling does not turn stage
timing on or change graph replay, so a GPU Program without stage timing reports
only its aggregate rows.
One `run_batched_into()` invocation counts as one host call, regardless of its
number of launches.
Successful calls contribute to the time statistics. Caught failures have their
own count. A row with only failures has empty time fields.
Clock reads and counter updates add per-call overhead, which matters most for
tiny kernels. Use `bench` or the existing benchmark targets for controlled
performance comparisons.

### Finding slow kernels

```sh
intellect profile train.cpp --viz
```

This prints the profile, then opens the viewer's **Profiler** tab on its
**Timeline** view. Switch to **Hotspots** for the ranking. Each section of the
profile becomes a table ranked by total time, with each row's
source location and share of that section's time. Click a kernel to see its
graph and shapes, or **code** for its generated source. The kernel details list
the same timings. The ranking uses the profile's aggregate counts, so it covers
every call even when the viewer's own event timeline reaches its limit.
With `VIZ_PATH`, the trace is written there instead, including the profile.
Recording the trace adds graph tracing to compilation, which profile timings
exclude. Program, resident, function and step rows also include recording each
stage's timeline event; kernel and stage rows do not.

Capture is currently limited to the main thread. Kernels a program calls from
its own worker threads are not recorded. A main-thread call is recorded whole,
even when its stages also run on intellect's [CPU threads](api.md#cpu-threads). `emit` includes the compiled stages of Program and resident training
execution on CPU and CUDA. `bench` rejects those stateful paths because repeating
them would change the program's state. C and CUDA `jit()` functions run as a
Program, so `bench` rejects them too, while `profile` reports each call as a `function`
row and its executor time as a `program` row. `Optimizer::compile` steps on
CPU/C and CUDA also run as a Program, so `bench` rejects them, while `profile`
reports each call as a `step` row. A CUDA `jit()` function whose
outputs are all its inputs or captured tensors compiles no stages, so capture
commands do not see its calls. Benchmarking CUDA device-buffer or batched execution is also
unsupported; the command reports an error after
the program exits without publishing partial results. A program that captures
no kernels causes an error. Comments separate emitted kernels, which may reuse
symbol names. Treat each as a separate source unit. CUDA capture records the
artifact at compilation, before any first-run autotuning changes. Ordinary `run` does not enable capture.
With `bench --kernel ID`, unrelated unsupported paths run normally. The selected
ID still needs a successful supported host call. Kernels compiled on worker
threads have no capture ID, even if later called on the main thread.

### Benchmark suite

`intellect bench --suite` answers "is intellect faster or slower than last time
on this machine?" It builds every program in `benchmarks/suite/`, runs each one
on every device it can (the CPU, CUDA, Nerve, then WebGPU), and each program checks its
workloads against host references before timing them. The command prints every
number with its change since this machine's previous run, records the run in a
history, and rewrites a stats page from every run there.
[Benchmarks](benchmarks.md#benchmark-suite) lists the workloads.

```sh
build/release/intellect bench --suite                  # anywhere inside a checkout
build/release/intellect bench --suite --device cuda    # one device: cpu, cuda, nerve or webgpu
build/release/intellect bench --suite ~/src/intellect/benchmarks/suite
```

Without a folder, `--suite` looks for `benchmarks/suite` in the current
directory and its parents, as git looks for `.git`. The folder's checkout, the
nearest parent holding `src/intellect.hpp`, must be the one the build compiles,
so the programs use the same headers as the libraries. `--suite` accepts
`--device`, `--config`, `--cache-dir` and `--verbose`, all before the folder.

```text
cpu   kernels.matmul-1024                   212.4 GFLOP/s    +1.3%  noise  (was 209.7, 3cfcecc, noise 2.1%)
cpu   training.mnist-step                   1.218 ms         +9.6%  worse  (was 1.111, 3cfcecc, noise 0.8%)
cpu   training.transformer-step             2.731 ms       new
```

Each line shows the device, the result, its value and unit, and the change
since the previous run of the same series that ran that device, with the
commit it is compared with. A result that run did not have shows `new`, and
the command then lists any result that run had and this one did not. Results
go to stdout and notes to stderr.

**Noise band.** Two runs of one series at one commit differ only by noise, so
the largest spread between such runs (the larger value over the smaller,
minus 1) is that result's noise band on that machine; runs with uncommitted
changes do not count. A change within the band prints `noise`, and one beyond
it `better` or `worse` from the result's direction, with the band after the
commit. A result with no band yet prints `better` or `worse` for any change
and no band, so run the suite twice at one commit to set it; later repeats
only widen it. The page labels its changes the same way.

**Release builds measure.** A build whose `intellect.toml` says `Release`
records a measurement only from a git checkout with no uncommitted changes to
tracked files, no untracked files in the suite folder or `src/` that git does
not ignore, and a build newer than every file in its `src/`; otherwise it lists
the reasons and exits 1. Before building the programs it takes
`/tmp/intellect-quiet.lock`, and `/tmp/intellect-gpu.lock` when a GPU device is
planned, the locks the dated `benchmarks/*/run_passes.sh` scripts take, without
waiting, so its own builds never disturb another holder's measurement. After
building, it checks that no compiler, build tool, test runner or `intellect_*`
test program is running, matching process names rather than command lines and
leaving out its own parents, and that no other process is using the GPU. It
checks again after the last program, before recording, since the locks do not
keep out a build started meanwhile. A held lock or a busy machine exits 75 and
records nothing, naming the lock or the busy processes. A lock this process
inherited counts as held by it, so
`flock /tmp/intellect-gpu.lock intellect bench --suite` runs.

**Other builds rehearse.** A Debug or any other non-Release build runs the same
programs and checks and records into the same history under its own series,
such as `anja (Debug)`. A series never shares a line or a change with another,
so rehearsal numbers never mix with Release numbers. Rehearsals take no locks
and report a busy machine without stopping.

**Devices.** Without `--device`, the suite runs on the CPU, CUDA, Nerve and
WebGPU (through Dawn, as `INTELLECT_DAWN` or the system loader finds it) and
skips an unavailable device with a note. With `--device` naming one, an
unavailable device exits 77 and records nothing, unless a program also failed,
which exits 1. A program with no workload for a device, such as the Stable
Diffusion step anywhere but WebGPU, is noted and skipped there.

**Failures.** A program that fails to build or check, crashes, or prints no
valid `result` line is reported with the end of its output, and nothing is
recorded for it on that device. The other programs still run and are recorded,
and the command exits 1. A program has no time limit; Ctrl+C stops it and the
command, which exits 130 and records nothing.

**History and page.** `INTELLECT_BENCH_HISTORY` names the history folder. It
defaults to `$XDG_DATA_HOME/intellect/bench` or `~/.local/share/intellect/bench`
(`~/Library/Application Support/intellect/bench` on macOS). Each run is one
JSON file in its `runs/` folder, named by time, machine, commit and, for a
rehearsal, build, and written once. Delete a file to drop a run. A file there
that does not parse stops the command with its name. Every recorded run
rewrites `index.html` in the history folder from all the runs, and
`intellect bench --page` rewrites it without running anything. It is one file
with its script and styles inline and loads nothing from the network: a row of
charts per program (LLMs, Stable Diffusion, Training, Kernels, Compile, then
others), one panel per result and device with one line per series, a slider
for the last N runs, details on hover with the change and its noise band, and
a System table of each series' CPU, GPU, compiler and last commit.

**Sharing the history.** Two machines never write the same run file, so one
history is shared by keeping it in the repository's orphan branch
`bench-history`. When the history folder is the top of a git work tree, every
recorded run first pulls it (`git pull --rebase` when its branch has an
upstream), then commits its own run file alone and pushes it, pulling once
more and retrying if the push is rejected. Sharing never fails a run: the
command says what it could not pull, commit or push, and the run stays
recorded. `bench --page` pulls the same way before it rewrites the page. Set
it up once:

```sh
# on the first machine, from a checkout of the repository (git 2.42 or newer)
git worktree add --orphan -b bench-history ~/intellect-bench-history
cd ~/intellect-bench-history && echo index.html > .gitignore && git add .gitignore
git commit -m "Start the benchmark history" && git push -u origin bench-history

# on each other machine, from a checkout
git fetch origin && git worktree add ~/intellect-bench-history bench-history

# on every machine, in your shell profile
export INTELLECT_BENCH_HISTORY=~/intellect-bench-history
```

The page is derived, so it stays out of the branch. Point a Debug build at
another folder to keep its rehearsals off the shared branch.

**Serving the page.** The page is one static file, so any file server works.
On the tailnet, one machine serves it with Tailscale until
`tailscale serve --https=8447 off`, and `bench --page` there picks up the other
machines' runs:

```sh
tailscale serve --bg --https=8447 ~/intellect-bench-history/index.html
```

**When to run it.** After each merge to `main`, on each machine, from a clean
checkout of `main` and a Release build of it. Whoever merges records it, an
agent included:

```sh
cmake --preset release -DINTELLECT_ENABLE_CUDA=ON
cmake --build --preset release --parallel 4
INTELLECT_BENCH_HISTORY=~/intellect-bench-history \
  INTELLECT_DAWN=$PWD/build/dawn/libwebgpu_dawn.so \
  flock /tmp/intellect-gpu.lock build/release/intellect bench --suite
```

Record `main` only. A run names its commit but not its branch, so a branch
head's run would sit on `main`'s line and the next run's change would be
measured from it. No job runs the suite: the machines that record are shared
with builds and tests most of the day, so a scheduled run would mostly find
the quiet lock held or the machine busy and record nothing.

| Exit | Meaning |
| --- | --- |
| 0 | Every program passed on every device that ran; the run is recorded |
| 1 | A program failed (the others that ran are recorded), or a Release run was refused |
| 2 | Usage: an unknown option or device, no suite folder, or a build of another checkout |
| 75 | A Release run with a lock held elsewhere, or a machine busy before or after the programs; nothing recorded |
| 77 | The device `--device` names is unavailable and no program failed; nothing recorded |

`--suite` runs on Linux and macOS. On Windows it exits 1.

### Kernel files

A kernel file defines a namespace-scope `TensorPtr intellect_kernel()`:

```cpp
#include "intellect.hpp"
#include "cli/kernel_entry.hpp"

TensorPtr intellect_kernel() {
    return tensor({3}, {1, 2, 3}) * tensor(2.0f);
}
```

`intellect kernel.cpp` prints `2 4 6`. `emit` prints its generated source.
`bench` compiles the kernel once, checks repeated outputs, and prints a report with
the median, minimum, and maximum whole-call latency in milliseconds.
Generation, compilation, warmups, and output checking are outside the timed
calls. CUDA calls include synchronous transfers. Repeated-output checks do
not provide an independent numerical reference for a user-supplied kernel.
Use the existing benchmark targets for controlled performance comparisons.

The CLI compiles a file the way the compiler would on its own, so a macro
defined before the first `#include`, such as `_GLIBCXX_DEBUG` or
`_USE_MATH_DEFINES`, takes effect. The CLI adds two pieces around the file:

- **Before the file**, it adds a capture bootstrap that includes no header.
  Capture therefore starts before the file's own static objects.
- **After the file**, it adds a check that includes no header. It rejects an
  `intellect_kernel` that the file defines without including
  `cli/kernel_entry.hpp`.

The CLI declares nothing for the file. A kernel file includes
`cli/kernel_entry.hpp`, which declares the hook and includes
`frontend/tensor.hpp` for `TensorPtr`. With that
header included, a hook with the wrong signature fails to compile. The CLI
reads the compiled object's symbol table to select the program or kernel path.
A file defining both uses `main()`.

`--device cpu`, `--device cuda`, and `--device cuda:N` select execution.
CUDA selects CUDA source generation as well. `emit --device cuda` works without
a GPU or CUDA-enabled build. The legacy numeric device spelling remains valid.

### Builds and the program cache

CMake writes `intellect.toml` beside the `intellect` executable, such as
`build/release/intellect.toml` or `build/release/Release/intellect.toml`. It
records the build type (the CMake configuration, such as `Release`), the C++
compiler identity, flags, headers, link inputs, CUDA runtime directories, and
JIT compiler defaults; CMake derives the headers, definitions,
and link inputs from the library targets. File execution uses that exact build's
library. An installed tree keeps the manifest in `lib/intellect` with paths
relative to it; see [installing the CLI](building.md#install-the-cli).

The CLI compiles with GCC, Clang, AppleClang, clang-cl, or MSVC. MSVC reports
dependencies with `/sourceDependencies`; the others write make rules. MSVC and
clang-cl compile in the recorded Developer Prompt environment, prepared only for
a cache miss. Programs run in the inherited environment with the recorded
compiler directory and CUDA runtime directories added to PATH.
The CLI starts the compiler directly, never through a shell, so on Windows it
must be an `.exe`. `cmd.exe` would parse a batch file's arguments again, and a
path holding `&` would split. The compiler gets only the standard streams. The
program you run also keeps, outside Windows, every other descriptor the CLI
inherited.

`--config FILE` selects a different generated manifest. `--cache-dir DIR`
overrides the cache directory: `%LOCALAPPDATA%\intellect\cache` on Windows,
`~/Library/Caches/intellect` on macOS, and `$XDG_CACHE_HOME/intellect` or
`~/.cache/intellect` elsewhere. Builds of different configurations share it
without colliding. `--verbose` reports cache hits and compiler commands on stderr.

`--compile-memory-limit SIZE`, such as `512M` or `8G`, bounds the memory each
compiler step (the scan, the compile and the link) may hold with everything it
starts, and sets the native JIT's
[`compile_memory_limit`](api.md#cpu-execution) for built-in kernels and kernel
files. It defaults to half the machine's memory, at most 16 GiB. A step over
the limit prints its log and fails with status 1:

```text
intellect: error: the compiler's compile step used more than its 8 GiB memory limit; raise it with --compile-memory-limit SIZE
```

Cache keys include the source file's path and contents, the manifest, and the
size and modification time of each linked library. A hit also checks the contents
of every file the compiler reported reading, so header changes invalidate it even
when their size and timestamp stay unchanged. GCC and Clang leave out headers in
system include directories, such as the standard library's, so changes there keep
the hit; run `intellect cache clean` after updating them. A hit launches the
cached executable without compiler setup or identity checks. A miss prepares the
toolchain, verifies its identity, and compiles. Reconfigure when changing the
toolchain or include search paths; hits validate the recorded dependencies rather
than resolving includes again.

Before compiling, the CLI runs the preprocessor and hashes every file it reports,
then hashes them again after compiling. If any changed in between, the build
fails with an error to rerun it rather than caching a mixed result. Published
executables are immutable, so concurrent invocations never overwrite a running
program. Ctrl+C during compilation stops the compiler, removes its work, and
exits with status 130; SIGTERM and SIGHUP do the same and exit with 143 and
129. A build cut short some other way leaves a `compile-*` directory that a
later build removes once it is an hour old.

Each new build of a file replaces the earlier builds of that file made with the
same manifest. Once the cache exceeds `INTELLECT_CACHE_MAX_MB` (default 2048;
`0` turns the limit off), each new build also removes the least recently used
programs. `intellect cache clean` removes every cached program; `--cache-dir DIR`
selects the cache to clean. Programs that are running stay until a later run.
Eviction and `cache clean` remove only names the CLI creates, so other files in
the cache directory stay.

The JIT's [module cache](api.md#module-cache) is the `jit` directory in the
default cache directory, whatever `--cache-dir` says. `intellect list cache`
does not show it and `intellect cache clean` leaves it; delete the directory to
clear it.

### Checking the setup

```sh
intellect doctor
intellect doctor --config build/debug/Debug/intellect.toml --cache-dir build/program-cache
```

`doctor` reports the executable's native JIT compiler selection, CUDA runtime
availability, and the Dawn library and adapters it found for WebGPU, then checks the selected manifest's source compiler identity,
recorded MSVC setup script, libraries, and include directories. It prints the
manifest and resolved cache paths. Missing optional CUDA or LLVM support does not
fail a working native C setup. Missing required tools or build files return exit
code 1, with the failed check and a repair hint.

The diagnostic reads files and asks the source compiler for its version. It does
not compile a probe, run `vcvarsall`, create the cache, or launch the viewer.
Finding the recorded prerequisites does not prove that a complete source build
will succeed. The config override selects the source runner's build; native JIT
and CUDA runtime diagnostics describe the `intellect` executable being invoked.

The manifest accepts the flat, JSON-compatible TOML values emitted by CMake.
It is a build artifact, not a general-purpose project configuration format.
Multiple user translation units and `.ix` capture are not supported.

On Windows, the CLI reads its arguments and file names as UTF-8, so neither
needs to fit the system code page. It passes arguments to programs unchanged;
a program reads them through its own code page unless it uses the wide
command line. Paths longer than 260 characters need Windows' long-path setting
(`LongPathsEnabled`); MSVC cannot open them without it either. Without the
setting, the CLI reports the limit instead of a missing file.

## Export a program

```sh
intellect export examples/codegen/emit_program.cpp -o build/normalize
intellect export examples/webgpu/gpt2_chat.cpp path/to/gpt2 -o examples/webgpu/out/gpt2-chat
```

`export` runs a program with `main()` in a fresh folder that the program reads
with `export_directory()` and fills with `export_c()`, `export_webgpu()` and
any files it copies, so the program chooses what it writes: C source and a
header ([C export](c-export.md)) or kernels and a page for the browser
([WebGPU export](webgpu.md#export-for-the-browser)). After a successful exit
the CLI copies the folder's files into `-o DIR`, replacing files with the same
names. A program that writes no files, or exits with an error, leaves `DIR`
unchanged and fails. `-o` and `--output` work before the target or after the
program's arguments; put `--` before arguments the program should receive
literally.

## Legacy kernel commands

The flag-only interface generates kernels for built-in examples. For example,
`intellect --example neuron` emits C source, and adding `--run` compiles and
executes it. Bare `intellect` shows help instead.

### Run a built-in kernel

```sh
intellect --example matmul --run --work-root build/jit-work
# 22 28 49 64
intellect --example reduction --run --work-root build/jit-work
# 6 15
intellect --example broadcast --run --work-root build/jit-work
# 11 12 13 21 22 23
```

Native execution needs clang, for every backend.
Pass `--compiler FILE` to select a clang executable and `--work-root DIR`
to choose where the JIT creates temporary files.

### Generate source

Without `--run`, legacy commands generate C for `neuron` by default. Use `--emit`
to choose another backend and `--output` to save the source to a file.
`--bindings` prints the function's arguments in call order on stderr.

This example generates a C function named `forward_pass` and links it with the
included caller:

```console
$ intellect --name forward_pass --bindings --output build/neuron.c
arg0 input x float32 shape=[3] bytes=12
arg1 input w float32 shape=[3] bytes=12
arg2 input b float32 shape=[3] bytes=12
arg3 output out float32 shape=[3] bytes=12
$ gcc -std=c11 tools/neuron_driver.c build/neuron.c -o build/neuron
$ ./build/neuron
0.85 0.3 -1.65
```

On Windows, run `./build/neuron.exe`. The same caller works with assembly or
LLVM IR. Keep the function name `forward_pass` and compile for the host's ABI:

```sh
intellect --emit asm --name forward_pass --output build/neuron.s
gcc tools/neuron_driver.c build/neuron.s -o build/neuron
intellect --emit llvm --name forward_pass --output build/neuron.ll
clang tools/neuron_driver.c build/neuron.ll -o build/neuron
```

### Legacy options

| Option | Effect |
| --- | --- |
| `--example NAME` | Select `neuron`, `mul-add`, `matmul`, `reduction`, or `broadcast`. The default is `neuron`. |
| `--emit KIND` | Generate `c`, `llvm`, `asm`, `cuda`, or `wgsl`. The default is `c`. With `--run`, `wgsl` runs on WebGPU adapter 0. |
| `--name SYMBOL` | Set the kernel function name. The default is `kernel`. |
| `--output FILE` | Write source to a file instead of stdout. Cannot be combined with `--run`. |
| `--bindings` | List the kernel arguments on stderr. |
| `--no-opt` | Skip graph optimization. |
| `--abi ABI` | Select `native`, `sysv`, or `windows` for `--emit asm`. The default is `native`. |
| `--run` | Compile the kernel and print output values instead of source. |
| `--compiler FILE` | Select the clang executable for native `--run`. |
| `--work-root DIR` | Set the temporary JIT directory for native `--run`. |
| `--compile-memory-limit SIZE` | Bound the memory of the native JIT's compile, such as `512M` or `8G`. |
| `--device INDEX` | Select a nonnegative device index for `--emit cuda --run`. The default is `0`. |
| `-h`, `--help` | Show usage. |

`--compiler` and `--work-root` require `--run` and cannot be used with CUDA.

The CLI exits with status 0 on success, 1 for generation, compilation, execution,
or file errors, and 2 for invalid usage.

## CUDA

```sh
intellect --emit cuda --example matmul --name forward --output build/forward.cu
intellect --emit cuda --example matmul --run --device 0
# 22 28 49 64
```

CUDA source generation needs no toolkit or GPU and works with
`INTELLECT_ENABLE_CUDA=OFF`. Generated functions are named `forward_stage_0`,
`forward_stage_1`, and so on. Each receives the full binding list. The C++ API
provides the launch plans.

CUDA execution needs a build with `INTELLECT_ENABLE_CUDA=ON`, NVRTC, the CUDA
driver, and a GPU. A disabled or unavailable runtime causes an error.
See [CUDA setup](cuda.md).

[Documentation home](index.md)
