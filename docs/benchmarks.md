# Benchmarks

## Kernel files and programs

The benchmark workers in this guide are separate programs in
`build/<preset>/examples`, built with strict floating-point options and their
numeric references. `matmul_bench_aot` also generates its C at build time.
`INTELLECT_BUILD_EXAMPLES=OFF` skips them.

`intellect bench` instead times the kernels of a C++ file. With a kernel file,
it reports synchronous whole-call latency after compilation and warmup. It
checks repeatability against the first result, not against an independent host
reference.

## Benchmark suite

`benchmarks/suite/` holds the programs that
[`intellect bench --suite`](cli.md#benchmark-suite) runs to answer "did
intellect get faster or slower since last week?" on each machine. Each times
its workloads with the Default schedule, on random data and weights seeded in
the program, so nothing is downloaded and every machine runs the same thing.
The page shows one row per program, in this order:

| Result | Unit | Workload | Checked on |
| --- | --- | --- | --- |
| `llm.gpt2-124m-decode` | tok/s | next-token probabilities of GPT-2 small (124M parameters, float32) over a 64-token context, recomputed for every token as `examples/webgpu/gpt2.cpp` does | 2 layers of width 128, 4 tokens, against a double host forward pass |
| `llm.smollm2-360m-decode` | tok/s | one token through SmolLM2-360M's key-value cache (bf16 weights, context 512), as `examples/webgpu/smollm_chat.cpp` decodes | 2 layers of width 64, 3 tokens through the cache, each against a double host forward pass, with bf16 weights and again with u4 weights in groups of 32 against the pass on their dequantized values |
| `diffusion.unet-step` | s | one denoising step of `examples/webgpu/stable_diffusion.cpp`: the Stable Diffusion 1.5 UNet (float32) on both contexts, guidance, and the update of a 64x64 latent; WebGPU only | the UNet with channels 32 to 64 on an 8x8 latent, against the CPU |
| `training.mnist-step` | ms | one Adam step of `mnist::mlp()` on a batch of 128 | batch 4 |
| `training.transformer-step` | ms | one Adam step of the example transformer's default `Config` on one window | `Config{4, 8, 2, 1}` |
| `kernels.matmul-1024` | GFLOP/s | 1024x1024 by 1024x1024 matmul | 64x64, against a host matmul |
| `kernels.sum-8192x8192-axis1` | GB/s read | row sums of 8192x8192 (256 MB, larger than a desktop last-level cache) | 64x128, against a double sum |
| `kernels.attention-1024x8` | ms | causal attention over [1024, 1024] in 8 heads, as `examples/benchmarks/kernel_analysis.cpp` builds it | n = 32 in 2 heads, against a double host attention |
| `compile.transformer-step` | s | compiling the example transformer's Adam step: gradients, planning, code generation and the device's compiler, with intellect's disk caches off | the compiled `Config{4, 8, 2, 1}` step's loss and update |

The models come from the examples' own headers, `examples/webgpu/gpt2.hpp`,
`smollm.hpp` and `stable_diffusion.hpp`, and `examples/training/mnist.hpp` and
`transformer.hpp`, so the suite runs the code the examples run. The random
tensors have the real models' names and shapes in the precision each example
loads: dense kernels do the same work whatever the values. The UNet's 686
tensors match the `stable-diffusion-v1-5` safetensors header name for name.

Stable Diffusion runs on WebGPU only. When the example last ran on CUDA
(2026-11-11, main `3b2750c`), compiling the step held 25 GB of host memory and
had not finished after 17 minutes on a 30 GB machine; on the CPU one step
would take minutes. Its process peaks
at about 3.9 GB of host memory with the 3.4 GB of weights
([measurement](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-webgpu-upload-memory.md)).

A Kernels result times the kernel alone. On CUDA and Nerve its inputs are
uploaded to device buffers once, and each timed call is one `run_device` into
a device output. CUDA's returns when the launches finish; Nerve's returns once
they are queued, so on Nerve the call ends with a one-float download from
another buffer, which waits for them. No compare or output download is inside
the timer. On WebGPU, which has no
device-buffer calls, each timed call is one `run_into`: it skips uploading the
unchanged inputs but reads the output back. On the CPU each timed call is one
host `run_into`, which has no transfers. The other results time whole calls as
the examples make them: a training step with its uploads, kernels, update and
the download of the loss and parameters; a decoded token from its upload to
its logits on the host; a denoising step from the latent's upload to the next
latent on the host. Each result is the median of 15 calls after 3 warmups,
except the compile, the median of 5 compiles after 1. On CUDA the warmup
compiles fill the driver's own cache (`~/.nv/ComputeCache`), so the compile
result measures a warm driver cache. A training step's check compares the
loss it returns, which comes from the weights before its update, with a
double-precision host forward pass, and requires the update to change every
parameter and leave it finite. The full-size step passes the same parameter
check after its last timed call.

Run a program by hand with `intellect benchmarks/suite/kernels.cpp --device cpu`
(or `cuda`, `nerve`, `webgpu`). It prints one line per number on stdout:

```text
result kernels.matmul-1024 GFLOP/s 212.4 higher
```

The fields are the result name, the unit, the value, and whether `higher` or
`lower` is better. A name is the file's stem, a dot, and the workload, in
lowercase letters, digits, `.` and `-`. A program with no workload for the
device prints the single line `skip STEM` instead.

### Writing a suite program

A suite program is a table of workloads handed to `bench::main` from
`benchmarks/suite/bench.hpp`. Each workload checks a small instance against a
host reference with `run.check` (or `run.compare` for values a call already
returned), times the full-size work with `run.kernel_seconds` (a training
step with `run.step_seconds`, a whole call with `run.seconds`, or a call such
as a compile whose result is read afterwards with the four-argument
`run.seconds`), and returns its number. `bench::main` fails a workload that
never checks or never times. `run.check` runs the call into two differently
poisoned outputs while `bench::PoisonedOutputs` poisons fresh CUDA memory and
makes WebGPU upload the poisoned output before each run, so a call that writes
nothing fails. Both timers poison the output before every timed call, outside
the timer, and fail a call that leaves any of it unwritten;
`run.kernel_seconds` on CUDA and Nerve poisons the device output and downloads
it after the call. `run.step_seconds` checks the loss each step returns the same
way, and after the timed steps requires every parameter it was given to be
finite and changed, so a step whose update writes nothing fails. A small
instance's step checks its update with `bench::snapshot` and
`bench::require_updated`. A workload's last field names the one device it runs
on, as `"webgpu"` does for Stable Diffusion; `bench::main` skips it elsewhere.
`bench::main` exits 77 when the device is unavailable and 2 for a device it does
not know. A new `.cpp` in the folder joins the suite with no other
registration; `example.bench_suite` then needs its result names.

## Compare with PyTorch

`examples/benchmarks/compare_pytorch.py` compares intellect with **eager PyTorch** on the
same float32 inputs. Build its native worker:

```sh
cmake -S . -B build/comparison -DCMAKE_BUILD_TYPE=Release -DINTELLECT_ENABLE_CUDA=ON
cmake --build build/comparison --config Release --target example_pytorch_bench --parallel 4
```

Put clang on PATH for the CPU JIT, or configure `INTELLECT_JIT_CLANG` / pass
`--compiler /path/to/clang`. On Windows, use the local
Visual Studio generator and CUDA configuration described in [testing](testing.md#local-gpu-runner).
The executable is `build/comparison/examples/pytorch_bench` for single-configuration
generators, or `build/comparison/examples/Release/pytorch_bench.exe` for Visual Studio.
For a CPU-only build, set `-DINTELLECT_ENABLE_CUDA=OFF` and run with `--devices cpu`.

PyTorch is an **optional Python dependency**. Install a wheel appropriate for
your Python version and device using the [PyTorch installer](https://pytorch.org/get-started/locally/),
preferably in a virtual environment. For example, a CUDA 13.0 wheel on a compatible
NVIDIA driver can be installed with:

```sh
python -m venv build/pytorch-venv
# Activate that environment, then:
python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
python examples/benchmarks/compare_pytorch.py --exe build/comparison/examples/pytorch_bench \
  --devices cpu cuda --warmups 3 --samples 15 --batch-calls 10 --output build/pytorch-results
```

The C++ build and all CTest tests need no PyTorch installation. The driver's
`--help` and `--list` also work without importing PyTorch. A CPU smoke selection:

```sh
python examples/benchmarks/compare_pytorch.py --exe build/comparison/examples/pytorch_bench \
  --devices cpu --case matmul-7x13x11 --case mlp-32x64x128x10 --samples 3
```

The default suite runs both CPU and CUDA, covering these workloads:

| Workload | Shapes / operation |
|---|---|
| Matmul | M/K/N = 256/256/256, 512/512/512, 1024/1024/1024 |
| Existing odd matmuls | 7/13/11, 9/21/13, 63/127/95, 63/257/65, 192/257/160, 127/129/65 |
| Softmax | 64 x 256, last axis; intellect `nn::softmax(x)` versus PyTorch `torch.softmax(x)` |
| Cross-entropy | 64 x 256 logits, 64 class labels, stable mean sparse categorical loss |
| Layernorm | 64 x 256, last axis, affine gain/bias, population variance, epsilon 1e-5 |
| MLP training step | Batch 32, 64 inputs, 128 ReLU hidden units, 10 classes; mean cross-entropy; SGD learning rate 0.01, no momentum or weight decay |

The odd shapes come from `cpu_schedule_bench` and `cuda_bench`. The worker reuses
`kernel_analysis`'s `Kernel::run_into` / resident `run_device` execution paths,
normalization expression, and nearest-rank percentile convention. Training uses
the public `nn::compile_resident` API for a shared forward/backward/update graph.
No changes to the library or existing benchmarks are needed.

### What the numbers measure

- Both engines read identical deterministic input and initial parameter bytes.
  All arithmetic tensors are float32. Class IDs are stored as float32 by intellect
  and converted to PyTorch's required int64 outside timing. TF32 is disabled;
  PyTorch uses IEEE float32 matmul. Autocast, `torch.compile`, and CUDA graphs are off.
- The CPU comparison is **intellect's generated C compiled by clang with `-O2
  -march=native -fno-unroll-loops`, versus PyTorch's MKL/oneDNN
  implementations** in the tested wheel. Intellect also uses
  `-fno-fast-math -ffp-contract=off -fno-math-errno`; the Python
  report records PyTorch's actual build configuration because other wheels can use different
  backends. This is the current default C JIT, not a CPU kernel tuned to match MKL.
  Both engines use **one** thread. The intellect worker calls `set_cpu_threads(1)`,
  and PyTorch intra-op/inter-op threads and the BLAS/OpenMP environment are fixed
  at one. This measures single-thread latency, unlike `matmul_bench`'s parallel
  independent-call throughput.
- Each engine gets the same warmup batches and measured batches. Engine order
  alternates each measured round. `--batch-calls N` (default **10**, range
  1–100000) times **N back-to-back calls inside one timer**, then divides elapsed
  time by N. A pipe round trip occurs once per native batch, outside that timer,
  amortizing process wakeup and initial cold-call effects across the batch.
  Subprocess startup, graph construction, compilation, input creation/transfers,
  and correctness checks are excluded. Python loop/call dispatch remains included.
- PyTorch selects each operation as a closure during setup. For inference cases,
  `torch.inference_mode()` is entered once around setup, warmup and sampling,
  outside the timers. MLP training retains autograd.
- CUDA inference keeps inputs and outputs resident. Intellect's `run_device`
  synchronizes internally on **every call**. PyTorch synchronizes before a batch
  and after **every call** within it, matching that completion boundary. Timings
  are **synchronous host wall latency**, including dispatch and completion, not
  CUDA-event kernel-only timings or asynchronous batched throughput.
- Training includes forward, backward, gradient clearing/production, and SGD.
  Both engines advance the same parameters for every call in every warmup and
  measured batch: `(warmups + samples) * batch_calls` training steps in total.
  Both return the pre-update loss to the host (`loss.item()` on PyTorch).
  Input batches and parameters stay on-device; parameter checkpoint downloads
  happen only during untimed checks.
- Intellect uses the Default schedule and persistent output storage; its runtime
  scratch allocation remains included. PyTorch matmul and softmax use `out=`
  with preallocated outputs. PyTorch cross-entropy and layernorm do not expose
  `out=` and still allocate outputs through the caching allocator. Training also
  retains each engine's normal intermediate/gradient allocation behavior. This
  remaining **output allocation asymmetry** is part of the measured application
  calls. These are not isolated identical kernel algorithms.
- Full outputs and every updated MLP parameter are compared after warmup and
  sampling. Nonfinite values fail. Tolerances are `rtol=2e-4, atol=2e-4`, with
  the tighter `atol=2e-6` for MLP parameters. No speed threshold is a correctness check.

Output includes PyTorch/Python/CUDA versions, CPU/GPU identity, actual PyTorch
thread counts, worker settings, calls per batch, median milliseconds and
nearest-rank p10/p90 spread of the **batch mean per-call latencies**. These
percentiles describe variation between batches, not individual-call tail latency.
When the two p10–p90 ranges overlap (including touching endpoints), the result is
marked **inconclusive** and its ratio/conclusion is omitted. For non-overlapping
ranges, the ratio is **intellect median / PyTorch median** (greater than one means
intellect is slower). This overlap rule is a conservative reporting filter, not a
statistical significance test. Use the same batch size when comparing captures.
`--output` writes `report.md` and `report.json` (including raw samples and errors)
to a **new** directory. Omit it to print only the Markdown report. Any unavailable
device, failed workload, or correctness error is reported without a ratio and
returns a nonzero exit code; explicit `--devices cpu` is a successful CPU-only run.
Keep raw captures under ignored `build/`. Record a study's summary, hardware,
commands and tables in one Markdown file under
`benchmarks/studies/<date>-<topic>.md`; do not commit CSVs, logs, generated
sources or runner scripts (`tools.suite_policy` enforces this).

### Avoiding contention

Run on an otherwise idle machine, outside other GPU benchmark jobs and CUDA
CI. The script records `nvidia-smi` snapshots before a CUDA case and around its
sampling. It refuses initially busy GPUs (at least 20% utilization or another
compute-only process), and withholds a case if an external GPU process starts
during setup/sampling. Its own driver and worker PIDs are excluded. Windows WDDM
also labels idle desktop processes `C+G`; their presence alone is not rejected.
Snapshots cannot rule out intermittent activity or an already-running graphics
process becoming busy. Missing or malformed telemetry **refuses the case** and is
recorded as a failed row; it is never interpreted as an idle GPU. Inspect the
process list and use `--contention-note` to record known activity;
CPU affinity and GPU clocks are not pinned. Do not compare contaminated runs.

## Record a performance run

The [benchmark suite](#benchmark-suite) records Default-schedule numbers per
machine and commit. The last capture of the retired recorder (`benchmarks/2026-10-17/`,
from a tree that predates today's schedules) is archived on the
[`bench-archive-2026-11`](https://github.com/KrispWaffle/intellect/tree/bench-archive-2026-11/benchmarks/2026-10-17)
tag.

## JIT benchmark

`matmul_bench` uses one worker per logical CPU processor by default. Each worker
compiles a square float32 matmul and checks the results of three warm-up runs.
It then runs continuously with its own input and output buffers. Reports show
combined FLOP/s, GFLOP/s and completed matmuls across all workers. Each output
is filled with NaN after warm-up. When the workers stop, the benchmark checks
the last timed result of every worker that completed a call. It then prints
`Timed results verified.`, or exits with 1 on an incorrect result.
Stop with Ctrl+C, or use `--reports N` to exit after N reports.

```sh
cmake --preset release
cmake --build --preset release --target example_matmul_bench --parallel
build/release/examples/matmul_bench --size 256
# Finite run, useful for a quick check:
build/release/examples/matmul_bench --size 64 --reports 2 --threads 2
```

On Windows, add `.exe`; multi-configuration builds also need `Release/` before
the executable name. The default size is 256. Each report covers about one
second of completed calls, counting `2*N^3` floating-point operations per
matmul. Use `--threads N` to override the worker count, or `--threads 1` for
single-thread measurements. Timing includes `JitKernel::run_into` overhead and
worker scheduling; it excludes compilation and warm-up. Workers keep running
while the main thread prints reports. The benchmark uses the C backend and the JIT's default compiler settings.
Each worker reuses the same inputs for every call. It does not measure peak hardware throughput.
Use `--compiler FILE` to select the clang executable and `--work-root DIR`
to change the default artifact directory, `build/matmul-bench-jit`.

`--kernel-threads N` calls `set_cpu_threads(N)`, so each call may split across
N threads, or every CPU the process may run on when there are fewer; 0 uses the library's default, every CPU the process may run on. The benchmark
defaults to 1, so each call runs on its worker's thread and the commands and
captures above keep measuring independent single-threaded calls. Use
`--threads 1 --kernel-threads 0` to measure one call split across the machine.

On 2026-11-07 the Intel Core i7-12700 (8 performance cores with two threads
each, 4 efficiency cores, 20 logical processors) ran Linux 6.8 with the
`powersave` governor. The library and JIT used GCC 13.3, Release, `Baseline`.
Each entry is the median of three runs, each the median of five one-second
reports, with runs alternating between binaries; ranges span the three runs.
"Before" is the binary built just before CPU threads. Another process held
about one logical processor throughout.

| Size | Workers | Before | `--kernel-threads 1` | `--kernel-threads 0` |
|---:|---:|---:|---:|---:|
| 256 | 1 | 3.87 (3.83-3.87) | 3.81 (3.80-3.83) | 28.06 (27.98-28.08) |
| 512 | 1 | 2.40 (2.14-2.40) | 2.40 (2.40-2.67) | 22.97 (22.48-23.57) |
| 256 | 20 | - | 20.81 (20.81-20.88) | 20.91 (20.84-20.98) |

Values are GFLOP/s. A 512 call takes about 0.1 s on one thread, so its
one-second reports count whole calls and step by about 0.27 GFLOP/s. At 256
with one kernel thread, the new binary measured 1.5% below the old one, with
ranges that meet at 3.83. Other single-thread runs of the same matmul that day
measured 3.64 to 3.99, so this is within run-to-run variation. With 20 workers,
splitting each call made no measurable difference. Most calls find the workers
busy and run on their own thread. One split call was faster than
20 independent calls at 256, probably because the 20 calls each read their own
inputs while one split call shares them; this was not profiled.
[CPU threads](performance.md#cpu-threads) explains what limits the split call.

## Matmul without the JIT

`matmul_bench_aot` runs the library's generated C kernel compiled at build time
and linked directly into the executable. It needs no runtime compiler or JIT
module. Both benchmarks use the same worker loop, inputs, warm-up verification,
and FLOPS calculation, with all logical CPU processors enabled by default.
The AOT loop calls the generated function directly and omits `run_into`'s
validation and argument setup.

```sh
cmake --preset release
cmake --build --preset release --target example_matmul_bench_aot example_matmul_bench --parallel
# Run separately so the benchmarks do not compete for CPU time:
build/release/examples/matmul_bench_aot --threads 4 --reports 5
build/release/examples/matmul_bench --size 256 --threads 4 --reports 5
```

On this project's Visual Studio build, the executables are under
`build/release/examples/Release/` and end in `.exe`.
The AOT size defaults to 256 and is fixed at build time. To change it, configure
with `cmake --preset release -DINTELLECT_MATMUL_BENCH_SIZE=512`, then rebuild
`example_matmul_bench_aot`. Use the matching `--size 512` for the JIT comparison.

CMake's C compiler compiles the AOT kernel with `-O2 -fno-fast-math
-ffp-contract=off -fno-math-errno`, or `/O2 /fp:strict` for MSVC (`/fp:strict`
alone in Debug, where `/O2` conflicts with `/RTC1`). The build fails if these
options do not reach the kernel. The JIT uses clang with
`-fno-unroll-loops -mllvm -slp-vectorize-hor=false` besides those flags, and
`-march=native` on x86-64, with `-mtune=generic` without AVX-512. Thus the default Visual
Studio build compares MSVC AOT code with clang JIT code, including compiler
differences. To compare using the same compiler, configure a separate CMake
build using clang for C and clang++ for C++; the JIT's target flags still
differ.
Neither benchmark includes compilation time in its throughput measurement.

## Continuous CUDA matmul

`cuda_matmul_bench` repeatedly runs a square float32 matmul on one GPU. It
compiles once with NVRTC, verifies three warm-up runs, each launched into a
poisoned device output so a run that writes nothing fails, then prints throughput
about once per second until Ctrl+C. Use `--reports N` for a finite run.

```sh
cmake -S . -B build/cuda-msvc -DINTELLECT_ENABLE_CUDA=ON
cmake --build build/cuda-msvc --config Release --target example_cuda_matmul_bench --parallel
build/cuda-msvc/examples/Release/cuda_matmul_bench.exe --size 256 --reports 5
# A larger workload for the GPU:
build/cuda-msvc/examples/Release/cuda_matmul_bench.exe --size 1024
```

These paths match a Windows Visual Studio build. Single-configuration builds
omit `Release/`, and non-Windows executables omit `.exe`.
The defaults are `--size 256`, `--device 0`, and unlimited reports. CUDA handles
parallel execution within each matmul; there is no CPU `--threads` option.

Both throughput figures count `2*N^3` FLOPs per completed matmul:

- **End-to-end** includes checking each input's `version`, execution, downloads, synchronization and API overhead. The inputs do not
  change, so they upload only during warm-up. Use this for comparisons with the
  CPU benchmarks at the same matrix size.
- **GPU execution** uses the sum of the backend's synchronized CUDA-event
  timings, excluding host transfers and host-side overhead.

Compilation, warm-up, output verification and printing are outside the timed
intervals. Before each interval, the benchmark fills the host output with NaN.
After it, the benchmark checks the last timed result, so an interval whose calls
write nothing fails. Device buffers are reused, the unchanged inputs stay on the
device, and the API downloads the output on every call. The generated kernel uses the default
`Default` schedule, which tiles large matmuls ([strict tiled matmul](performance.md#strict-tiled-matmul)). It does not call cuBLAS. This measures
library throughput, not peak GPU capacity.
Without CUDA support or an available device, the program exits with 77;
`--require` changes that to an error exit of 1.

## Finite CPU schedule latency benchmark

`example_cpu_schedule_bench` is a finite public-API latency benchmark,
separate from the continuous throughput examples above. It needs clang for the JIT
compiler, but no CUDA toolkit or GPU:

```sh
cmake --build --preset release --target example_cpu_schedule_bench --parallel 4
build/release/examples/cpu_schedule_bench --self-test
build/release/examples/cpu_schedule_bench --cc /usr/bin/clang --clang /usr/bin/clang --output-dir build/cpu-schedule-results
```

On Windows, add `.exe`; multi-configuration builds also need `Release/` before
the executable name.

- `--backend c|llvm|both` defaults to `both`. Each backend compares `scalar`,
  `block4` and `block8`, output blocks of 4 and 8 lanes (`unroll_flat`);
  there is no CPU `--schedule` option. Every policy starts from `Baseline`.
  `block4` and `block8` force the block on every 2D matmul stage with positive
  K and at least as many outputs as lanes, and record why each other stage
  stays scalar. A block policy that blocks no stage, such as every policy on a
  reduction, renders the scalar source, so its plan is recorded but only
  `scalar` is timed. These forced policies bypass the
  [automatic CPU matmul rule](performance.md#cpu-matmul-selection).
- The representative suite has 15 workloads covering wide, tall, odd, tiny and
  batched matmul, and suffix, prefix, middle and nonadjacent-axis reductions.
  `--suite smoke` selects 7 smaller workloads; `--case NAME` selects one.
- `--matmul MxKxN` replaces the measured workloads with one positive 2D shape
  and forces all three variants, each with its own CSV rows and generated
  source. It cannot be combined with `--case`; `--suite` still selects the
  untimed special-value checks.
- Defaults are 3 warmups, 15 rotating samples and `--batch-ms 10`. Calibration
  chooses a common batch size from scalar timing, capped at 4096 calls, for all
  schedules of the case and backend. Each sample reports milliseconds per public
  `JitKernel::run_into` call, including validation, per-call scratch allocation
  and the native call. It is not kernel-only time or concurrent throughput.
- Output checking occurs outside each timed batch. Untimed special-value checks
  cover tails, ordered recurrences, separate rounding, subnormals, infinities,
  NaNs and signed zeros. Min and max also compare exact bits with scalar.
  `--verify-corpus` adds applicable shared cases with both optimize settings.
- `config.json` uses CPU schema version 2 and records policies, plans and
  compiler arguments. Generated `.c` and `.ll` sources, `summary.csv`,
  `samples.csv` and `special.csv` are kept, plus `corpus.csv` when requested.
  Reference, code generation, compilation and first-call costs are separate
  from steady per-call latency. Pass explicit `--cc` and `--clang` paths for
  provenance.

```sh
build/release/examples/cpu_schedule_bench --matmul 64x256x512 --backend both --output-dir build/cpu-matmul-64x256x512
```

## CUDA schedules and buffer reuse

`example_cuda_bench` is a finite NVRTC and driver benchmark. Schedules are a
separate axis from `--mode`, explicit allocation against default buffer
reuse. No native JIT is needed:

```sh
cmake --build build/cuda-msvc --config Release --target example_cuda_bench --parallel 4
build/cuda-msvc/examples/Release/cuda_bench.exe --self-test
build/cuda-msvc/examples/Release/cuda_bench.exe --require --schedule all --output-dir build/bench-results
build/cuda-msvc/examples/Release/cuda_bench.exe --require --schedule reductions --output-dir build/reduction-results
```

- `--schedule baseline|default|tile16|scalar-reduction|all|reductions|LIST`
  defaults to `baseline`, so an unqualified run measures the scalar schedule.
  `LIST` is comma-separated. Unknown, duplicate or empty names exit 2.
  `all` means `baseline,default,tile16`; use `reductions` for
  `default,scalar-reduction`.
- `--mode both|allocate|reuse` defaults to `both`. `allocate` sets
  `reuse_device_buffers=false` and uploads every input on every run. `reuse`
  is the API default: the inputs do not change, so it uploads them only on the
  first run, and later runs skip them because their `version` does not move (see
  [unchanged inputs](cuda.md#unchanged-inputs)). Reuse keeps each instance's
  device allocations until destruction, so idle kernels still hold device
  memory.
- `default` is `ScheduleMode::Default`. `tile16` starts from the `Default`
  plan and forces 16x16x16, `shared_tile(stage, 1)`, on every legal matmul
  stage: rank >= 2 operands, K > 0 and a nonempty output of at least 2 rows
  and 2 columns. That includes batched and broadcast matmuls below the
  [size threshold](performance.md#the-tile-size-threshold), which `Default`
  leaves scalar. Illegal stages stay scalar and their reason gains
  `; tile16 not legal: ...`.
- `scalar-reduction` starts from `Default`, leaving partitioning and matmul
  choices unchanged, and forces every REDUCE stage to the 256-thread scalar
  path, which supports every shape, fused prologues and empty domains. Its
  sums keep `Baseline`'s order. An unexpected renderer rejection fails the
  benchmark instead of silently relabelling a fallback. `baseline` also
  changes fusion, so for an isolated launch comparison use
  `--schedule reductions`.
- The representative suite has 42 workloads: elementwise, broadcast,
  reduction, composed and matmul cases, among them strict 256³ to 1024³,
  batched and broadcast matmuls, long rows, many outputs, prefix and middle
  layouts, min, mean and max. `mse-4194304-all` (`mean((p-t)*(p-t))`) and
  `product-sum-64x65536-axis1` (`sum(r*r2,{1})`) track the cost of moving
  elementwise work into reductions with few outputs. Matmul references keep
  the host reference's order and rounding. `--suite smoke` also runs all 42
  and is recorded in `config.json`; `--case NAME` selects one.
- The defaults are 3 warmups and 15 samples per case, mode and schedule.
- Each schedule compiles and takes one checked first call. Warmups and samples
  then rotate, so sample i runs schedule (i+p) mod S at position p. Outputs are
  NaN-poisoned before every call and checked outside timing against the strict
  host reference: bit for bit, or, for a variant whose plan reorders a sum,
  within `2 n u` of the larger of the element and the output's largest
  magnitude, with n the most terms of a reordered sum and u = 2^-24. Reused
  device buffers keep the previous output, so after the timed calls each
  schedule and mode runs one more checked call whose device output starts
  poisoned; corpus checks run poisoned throughout. No schedule enables FMA or
  fast math.
- Every variant asserts that each nonempty stage maps to a launch with the same
  destination, reads, kind and tile, so a tile label cannot hide a scalar
  fallback. The saved plan records which stages use each variant and why a
  forced layout is illegal.
- Timed rows keep graph optimization on. `--verify-corpus` adds untimed checks
  of every numeric test case for each schedule, both optimize settings and
  both modes.
- `--self-test` needs no GPU. It checks the matmul reference bitwise, the
  reordered-sum check with cases it must reject, and the selection, legality
  and canonical geometry of all four policies.

No policy forces the
[reduction tile](performance.md#explicit-cuda-reduction-schedules);
`Default` picks it, a tree, or 32-thread blocks by
[launch selection](performance.md#cuda-reduction-launch-selection). To time a
tree of your own, assign `tree_reduction_schedule(threads, blocks)` to the
stage and regenerate with `generate_cuda`; tree sums and means reorder
additions, so compare them within the rounding bound, as the benchmark does.

CSV columns are in milliseconds:

| Column | Measures |
|---|---|
| NVRTC, module load | One compile cost each. |
| Allocation | Median; excludes cleanup. Reused allocations are paid before sampling. |
| Upload | Median; synchronous pageable-host copies. Allocation samples copy every input; reuse samples copy only inputs whose tensor `version` moved, so warmed reuse samples copy nothing. |
| Download | Median; synchronous pageable-host copy. |
| Execution | GPU events around stage launches only. |
| Wall | Median whole `run_into`, including validation, synchronization and cleanup; need not equal the sum of the components. |

Components other than execution use monotonic host timers. Do not compare GPU
event time alone with CPU end-to-end time. The benchmark compares this
library's modes and schedules, not peak throughput.

Without CUDA the benchmark exits 77, or 1 with `--require`. Run GPU benchmarks
serially with no other GPU or build work active, and record GPU, driver,
toolkit, build configuration and sample counts.

### PTX cache

`--cache-dir DIR` keeps NVRTC's PTX for later processes; `CUDA_CACHE_PATH`
controls the driver's own cache. A cache hit skips NVRTC compilation; context
creation and module loading still happen in each process. The PTX key
contains the complete generated source, compiler options including architecture,
NVRTC version, and the host/toolkit build fingerprint. Entries share the CPU
[module cache](api.md#module-cache) format: each is named by the SHA-256 of its
key and checks a SHA-256 of its PTX. A damaged entry compiles again, and a
failed write never fails a compile. The trim that keeps the directory within
512 MiB also deletes the `<16 hex digits>.ptx-cache` files and stale `.tmp-`
directories that the PTX cache wrote before it used this format. The cache is opt-in through
`CudaJitOptions::compile_cache_directory`, or `cuda.compile_cache_directory` in
`CompileOptions`. Reconfigure and rebuild after a
toolkit upgrade; replacing runtime libraries after the build is unsupported.
`summary.csv` records `nvrtc_cache_hit`; `nvrtc_ms` is zero on a hit.

A CUDA program, such as a `jit()` function's or a training step's, compiles
its stages as one NVRTC translation unit and loads one module, so its entry
covers the whole program and a change to any stage compiles every stage again.
A stage with a hand-written [`cuda_op`](cuda.md#hand-written-operations) keeps
its own module and entry. The driver's cache keys that module the same way. On an RTX 3060 Ti one
module made a 305-stage training step compile 3.6 times faster on an empty
driver cache and 11 times faster on a warm one
([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-cuda-program-compile.md)).
NVRTC 12.9 compiles a kernel it compiled before about 3 times faster when
`CUDA_CACHE_PATH` names the same directory, in the same process or a later
one, so time a first compile in a fresh process with an empty
`CUDA_CACHE_PATH`.

## Resident CUDA benchmark

`example_cuda_residency_bench` is a separate finite executable. Its default run
uses 1 warmup and 3 samples. Use 3 warmups and 15 samples for a longer comparison:

```sh
cmake --build build/cuda-msvc --config Release --target example_cuda_residency_bench --parallel 4
build/cuda-msvc/examples/Release/cuda_residency_bench.exe --self-test --smoke
build/cuda-msvc/examples/Release/cuda_residency_bench.exe --require --warmups 3 --samples 15 --output-dir build/residency-run1 --label RTX3060Ti-driver617.42-NVRTC12.8.93-MSVC-Release
```

The label describes one machine. The executable does not query the device, so
write an accurate label. Where the CUDA runtime libraries are not deployed,
`tools/run_cuda_test.py --bin-dir DIR --cache DIR -- COMMAND` puts a toolkit's
`bin` directory on `PATH` for one command. Single-configuration builds omit
`Release/`, and non-Windows builds omit `.exe`. Run with no concurrent GPU work.
CTest's wrapped smoke test may share the GPU with one other GPU test, so its
timings are not measurements.

The cases are finite and deterministic:

| Case | Normal input shapes | Policies |
|---|---|---|
| `elementwise` | Three arrays of 65537 elements | Baseline scalar `a*b+bias`, with signed zero, subnormal, NaN and separate-rounding probes |
| `matmul-bias` | 65x129 by 129x81, bias 81 | Separate Baseline stages, fused scalar, explicit strict tile16 plus fused bias |
| `row-sum` | 257x513 | Baseline scalar and the explicit [reduction tile](performance.md#explicit-cuda-reduction-schedules) (`reduction-tile`) |
| `nested-sums` | 17x19x23x29 | Baseline, three nested suffix sums followed by multiplication |
| `device-chain` | 257x513 and broadcast multiplier 513 | Two separately compiled Baseline kernels, elementwise then row sum |

`--smoke` uses smaller shapes but retains all cases, policies and allocation
combinations. `--case NAME` selects one case. `--seed N`, `--device N`, `--warmups N`
and `--samples N` set bounded explicit values. `--output-dir` must be new or empty;
without it the executable creates `build/cuda-residency-<timestamp>`. Unavailable
prerequisites return 77, or 1 with `--require`. Invalid CLI values return 2.
`--self-test` checks the exact-bit checker and case plans without NVRTC or a GPU.

Each policy compares all four combinations of `reuse_device_buffers=false/true`
and `reuse_scratch=false/true`. For each combination, the *same compiled kernels*
run through both APIs in the *same explicit context* with identical inputs and
schedules. Host/resident order rotates by sample. Policy and allocation-combination
order is fixed, so this does not isolate every clock/cache effect. Baseline versus
fused scalar isolates fusion, fused scalar versus tile16 isolates tiling, and
scalar versus the reduction tile isolates the reduction schedule. Residency and scratch
sharing each have their own explicit false baseline.

The host chain binds its second kernel to the actual host output of the first
kernel. It therefore pays the intermediate download on every iteration. With
either setting it also re-uploads the intermediate, because a borrowed span has no
`version` that would let a retained kernel skip it.
The resident chain instead passes the caller-owned intermediate device output to
the second kernel. Inputs upload once per case/policy and remain alive across all
allocation combinations. The benchmark checks every stage output against
`tests/support/reference.hpp`, not a generated scalar kernel. Every non-NaN result
must have identical bits, including signed zero and subnormals; any NaN matches
any NaN. Input readbacks also check that kernels did not change external inputs.

`nested-sums` has scratch lifetimes with a last-read strictly before a later
producer. The benchmark reconstructs and records closed producer/read intervals
from emitted launches and fails if no such pair exists. It requires exact source
verification and a reduction in both physical scratch bytes and slot count when
sharing is enabled. It reports `scratch_info` per kernel, including logical and
physical bytes/slots and `verified_access`. These are planned scratch quantities,
not retained-memory telemetry or counts of driver calls.

The standalone artifact format is `intellect-cuda-residency-1`. It is deliberately
separate from the CUDA and CPU benchmarks' `config.json` schema and validator:

- `config.txt` records argv, seed, device ordinal, label, host compiler/build,
  strict math flags, pairing and timing scope. Record GPU name/UUID, driver and
  NVRTC version in the label or alongside the run; the executable does not query
  these through the public runtime. For a reproducible capture, also save the git
  revision/status and hashes of sources, core library and executable. Rebuild
  after source changes and refuse results if sources change during a capture.
- Generated `.cu` and `.plan.txt` files retain schedules, launch geometry, bindings,
  shapes and per-input FNV-1a fingerprints. The seed regenerates nonconstant
  values. Fingerprints identify inputs, not artifact integrity.
- `summary.csv` reports compile wall/NVRTC/module-load costs separately from the
  checked first call and steady medians. A paired host/resident row repeats the
  same one-time pipeline compilation costs; do not add them twice.
- `samples.csv` retains each timed call and its position. Allocation, upload,
  GPU execution, download and public-call wall time are separate milliseconds.
  Chain GPU time is the sum of per-kernel event intervals, not one GPU event
  spanning the public calls. Wall time includes synchronous public API boundaries.
- `setup.csv` reports independent host-reference generation, code generation,
  caller-owned buffer allocation, one-time input upload bytes/time and final input
  readback/check costs. Buffer allocation can include lazy physical context
  creation. The context-owner creation wall time is in `config.txt`.
- Correctness work stays outside resident call timing. Before each call, output
  poison uploads prevent stale data from passing. After it, every stage output
  downloads and is checked. `check_prepare_ms`, `check_download_ms` and `compare_ms`
  report those costs separately. Host outputs are also poisoned and checked, but
  their ordinary downloads are already in public-call time. The host path's reused
  device outputs keep the previous result, so one more untimed host call starts
  from poisoned device memory and must write every output. These check transfers
  are benchmark overhead, not transfers performed by `run_device`.
- `scratch.csv` reports per-kernel allocation plans for each combination;
  `lifetimes.csv` records the producer/last-read evidence for logical scratch.

The checked first call is not a controlled cold-cache measurement. Alternating
host/device calls share retained private scratch and the driver cache. Resident
wall time is useful for repeated public calls on already uploaded data, but it is
not a transfer-free end-to-end application cost. Include setup uploads, required
final downloads, compilation and application work when comparing end-to-end use.
Do not add component medians and call the sum a measured wall time.

See [device-resident execution](cuda.md#device-resident-execution) for the complete
API example, owner identity, readiness, moves and synchronous boundaries, and
[scratch sharing](cuda.md#scratch-sharing-versus-allocation-retention) for source
verification and manual-source fallback. This resident benchmark times the
plans `generate` gives; the [schedule search](performance.md#schedule-search)
measures other schedules.

## Artifacts and validation

`--output-dir` must be new or empty. The CUDA benchmark writes
`config.json`, one generated `.cu` source per case and schedule,
`summary.csv`, `samples.csv` and optionally
`corpus.csv`. `config.json` has its own `schema_version`:

- Version 1 (older captures) has one `schedule` and a single plan per case.
- Version 2 adds `schedules`, policy and pairing descriptions, and per case a
  `reference` and `plans{policy}` with the source file, launch count, logical
  scratch bytes, tiled and fused counts, bindings, stage records (shapes,
  fusion, schedule, tile, reads, reason) and launch records (tile, operands,
  shared bytes). `summary.csv` appends `stage_schedules,tiled_stages,fused_stages`,
  `samples.csv` appends `order`, `corpus.csv` adds `schedule` and
  `tiled_stages`. The `path` column now names the schedule.
- Version 3 adds reduction kind, input shape and axes to stage records,
  `output_block` and `reduction_chunk` to stages and launches, and
  `reduction_stages` counts to plans, summary and corpus rows. It retains the
  existing tiling, fusion and pairing records.
- Version 4 has `+epilogue` instead of `+bias` as a fused stage's
  `stage_schedules` suffix, and a fused matmul stage's value may be any
  [matmul epilogue](performance.md#matmul-epilogues) operation.
- Version 5 has the policies `baseline`, `default`, `tile16`,
  `scalar-reduction` and `staged32-reduction`. A `Default` plan may hold tree
  sums and 32-thread blocks, and `comparison` records the tolerance of a
  variant that reorders a sum.
- Version 6 has the policies `baseline`, `default`, `tile16` and
  `scalar-reduction`; no stage has a `cuda_reduction` schedule, and plans,
  summary and corpus rows have no `reduction_stages` count.
- Version 7 is the current CUDA format. It names a tree reduction `cuda_tree`
  and a shared-memory matmul tile `shared_tile`, the library's names for those
  layouts, instead of `cuda_tree_reduction` and `cuda_matmul`. CPU results use
  their separate schema version 2, which names an output block `unroll_flat`
  instead of `cpu_output_block` and times only the schedules that block a
  stage.

`validate()` in `tests/examples/test_cuda_bench.py` accepts only CUDA version 7,
the format the benchmark writes.
`validate_cpu()` checks CPU results. Schedule-aware records check policy
legality from recorded shapes, stage/launch identity, counts and rotation order. The
`example.cuda_bench` test runs all four policies on the smoke suite with 0
warmups and 2 samples and checks that the suite covers every workload.
`example.cpu_schedule_bench` checks CPU CLI behavior and smoke
artifacts. `example.cpu_schedule_bench.corpus` runs a `--verify-corpus` smoke
capture and checks its rows against the hand-written inventory in
`expected_cpu_checks()`, so a corpus case that starts or stops blocking fails
until that inventory is updated. `tools.benchmark_validator` runs the artifact controls
without a GPU, as `python tests/examples/test_cuda_bench.py --unit-tests --work-dir DIR`.
The CUDA corpus must cover every name in `tests/support/numeric_case_names.txt`,
not just the names its own rows contain.

These tests refuse a stale benchmark binary: one not newer than its own source,
`tests/support/numeric_cases.cpp` and every library source under `src/` outside
`src/cli/`. `tools.benchmark_validator` checks that the `.cpp` files in that list
match the `intellect_core` target in `CMakeLists.txt`.

[Documentation home](index.md)
