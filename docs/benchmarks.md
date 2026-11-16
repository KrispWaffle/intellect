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

## Adaptive CUDA comparisons

`examples/benchmarks/adaptive_cuda_bench.py` compares a candidate with a baseline using
fresh processes. The audit of `cffc13c` found that most noise was between
processes. Increasing the number of samples inside one process cannot measure
that variation. One repetition here launches a baseline process and a candidate
process sequentially, in a seeded randomized order. Each contributes one median
per buffer mode and timing metric. Inner samples are never pooled across processes.

Build `example_cuda_bench` as described below. For a schedule comparison using
one executable:

```sh
python examples/benchmarks/adaptive_cuda_bench.py --exe build/comparison/examples/cuda_bench \
  --baseline-schedule baseline --schedule default \
  --config benchmarks/adaptive-defaults.json --output-dir build/adaptive-results
```

Use the `Release/` subdirectory and `.exe` suffix for Visual Studio builds.
For a revision comparison, add `--baseline-exe PATH` and select the **same
schedule** on both sides, for example `--baseline-schedule default --schedule default`.
Both executables must contain this worker's `--list` and `--cache-dir` protocol.
An unmodified executable from `cffc13c` cannot be used directly. Build the same
measurement code around each revision in separate worktrees. Keep the toolchain,
device, input seed, and measurement settings fixed. The driver checks input
shapes, expression, reference type, and case seed across all repetitions.

`--list` inventories cases without CUDA execution. The default compares all
listed cases and both `allocate` and `reuse` modes. `--mode` selects one mode;
repeat `--case NAME` to request an explicit subset. The report records that
selection. Cases missing from either executable get an explicit unresolvable row.
`--smoke` reduces the configured sampling and repetition budgets and **retains
every case**. Native `cuda_bench --suite smoke` also retains the complete catalog;
its warmups and samples remain controlled by the native flags. Large cases can
therefore reach a smoke time cap, and still appear as unresolvable. Exhausting
the suite budget also writes an unresolvable row for every remaining case.

### Stopping rule

The driver uses a small set of checkpoints fixed before collection, with a
Bonferroni error allocation across those looks. It does not repeatedly inspect
an ordinary 95% interval. Each case's configured `error_rate` is divided by
`number_of_checkpoints * number_of_metrics * 2`. The last factor covers baseline
and candidate uncertainty. Each buffer mode contributes two metrics, GPU-event
time and whole-call wall time. With both modes, there are four metrics.

For each arm, sort its `n` process medians. Choose the largest one-based rank `r`
such that `2 * P(Binomial(n, 0.5) < r)` fits that interval's error allocation.
The interval is `[X[r], X[n-r+1]]`. If no rank fits, use `[0, infinity]`.
These are exact order-statistic intervals for a positive population median;
ties make coverage conservative. See
[Stark's treatment of population-percentile intervals](https://www.stat.berkeley.edu/pub/users/stark/SticiGui/Text/confidenceIntervals.htm).
The candidate/baseline ratio interval is
`[candidate_low / baseline_high, candidate_high / baseline_low]`.
The union bound covers all configured looks and metrics for that case, so early
stopping does not increase the allocated error rate. This is a **per-case**
guarantee, not a guarantee across the whole suite.

At a checkpoint, a metric is `equivalent` only when its entire ratio interval
lies strictly inside `[0.95, 1.05]` with the placeholder 5% band. An interval
strictly below the band is `faster`; one strictly above is `slower`. Touching a
boundary is unresolved. A resolved metric keeps its decision and checkpoint.
A demonstrated slowdown stops the case immediately. Otherwise the runner stops
when every eligible metric resolves, so a GPU improvement cannot hide a wall-time
regression. Metrics that have not resolved at a repetition cap, time cap, worker
timeout, or another metric's slowdown are explicitly `unresolvable`. An invalid
or incorrect worker result is `failed` and invalidates the case's decisions.
An incomplete pair of processes contributes no observations.

The provisional `metric_floor_ms` is 0.020 ms. At a checkpoint, an unresolved metric
whose baseline median of process medians is below this floor becomes
`unresolvable`. This is a conservative eligibility policy, not an inference that
all short kernels are unstable. The error allocation still counts every metric.
GPU and wall eligibility are independent, so a short GPU event does not suppress
its wall result. The supplied table includes sub-20us baseline GPU medians for
`elementwise-256`, `elementwise-65537`, `matmul-7x13x11`, and
`broadcast-31x47`, among others; their GPU results default to unresolvable when
the new run also measures them below the floor. Set the floor to zero to disable
this policy. Pilot-derived `unresolvable_metrics` entries can also exclude exact
case/mode/metric/schedule combinations before launch. All excluded rows remain
in the report and prevent a success exit for that case.

The population being estimated is the median of **per-process medians**, not
the mean latency or a tail percentile. Within each executable, process medians
must be independent observations from the same distribution. Separate processes
do not remove drift, thermal changes, or contention. Run on an idle machine with
stable conditions; the statistical guarantee does not cover contaminated runs.
Cross-metric or cross-executable independence is not needed by the union bound.

### Configuration and caps

Every adaptive runtime default remains provisional. The measured A/A floors
below are advisory; they do not calibrate the adaptive
stopping policy. The fixed-checkpoint A/A pilot described below still needs to
run on lyrica. Copy `benchmarks/adaptive-defaults.json`, choose values before measuring,
and pass `--config FILE`. Do not retune checkpoints or thresholds after looking
at the data. Unknown keys, duplicate JSON keys, and invalid limits are errors.
The `smoke` object overrides the normal profile; its stopping object is complete.

| Config key | Placeholder default | Smoke override | Meaning |
|---|---:|---:|---|
| `stopping.relative_band` | 0.05 | 0.05 | Relative equivalence half-width |
| `stopping.error_rate` | 0.05 | 0.05 | Total error budget per case |
| `stopping.min_reps` | 10 | 10 | Earliest permitted checkpoint |
| `stopping.max_reps` | 20 | 10 | Maximum process observations per executable |
| `stopping.checkpoints` | `[10, 20]` | `[10]` | Only permitted decision looks; last must equal maximum |
| `case_time_cap_s` | 40.08 | 20.04 | Elapsed seconds for one workload across all modes and both executables |
| `suite_time_cap_s` | 1545.4 | 772.7 | Total collection budget, including catalog calls |
| `process_timeout_s` | 20.04 | inherited | Maximum child lifetime, clipped to case and suite budgets |
| `listing_timeout_s` | 20.04 | inherited | Timeout for GPU-free worker catalog calls |
| `metric_floor_ms` | 0.020 | inherited | Baseline timings below this floor are unresolvable; zero disables |
| `unresolvable_metrics` | `[]` | inherited | Explicit pilot-derived exclusions, with reasons and schedule identities |
| `warmups` | 3 | 1 | Checked warmup calls in each process |
| `samples` | 15 | 3 | Checked inner calls whose median is one process observation |
| `order_seed` | 20261029 | inherited | Reproducible randomized baseline/candidate order |
| `driver_cache_max_bytes` | 1073741824 | inherited | CUDA driver cache capacity |

The evidence summary is saved in `benchmarks/lyrica-provisional.json`. It records
the user-supplied `cffc13c` versus `05829a9` scout digest on an RTX 5070,
Ryzen 7 7800X3D, CUDA 13.3, with unpinned clocks. Its 702 rows used 10 independent
process repetitions per side, except throughput's 5. The reported spreads are
min..max ranges of process medians, **not confidence intervals**. Their overlap
does not establish equivalence. That comparison had no baseline for the new #19
reduction cases or #20 PyTorch cases; the latter were listed, not measured.

These defaults are budget choices with explicit derivations:

- Ten minimum reps retains the scout's observation count; the second checkpoint
  and ceiling at twenty are a provisional doubling allowance. Neither is a
  sample-size estimate from the reported ranges. With two looks, four metrics,
  and two arms, the 0.05 error budget permits a finite exact median interval at
  ten samples because `2 / 2^10 <= 0.05 / (2 * 4 * 2)`.
- The 20.04-second process timeout uses the largest reported duration among the
  timed full-suite isolation processes. The case cap is twice that, 40.08
  seconds, and the listing timeout reuses 20.04. These are provisional limits,
  **not predictions** of individual CUDA case costs. Only the last 35 processes
  had wall timings; the single-case confirmation median was 9.36 seconds, and
  other per-case wall medians are unknown. Per-call kernel medians cannot fill
  that gap. Some cases may hit their cap before reaching the first checkpoint.
- The suite budget is `3090.8 / 2 = 1545.4` seconds, half the scout's observed
  51m31s total. Smoke halves that budget again and permits only the first look.
  This bounds collection rather than promising a measured speedup. Cleanup and
  final report writing can extend elapsed time beyond the deadline.
- The 0.020-ms floor comes from the supplied short-timing category, which
  contained 205 of 702 baseline rows across all families. It is a provisional
  guard, not a calibrated resolution limit.
- The 5% band is the requested decision band. The 0.05 error rate is an explicit
  statistical policy, not an estimate of noise. Warmups and inner samples retain
  the native defaults of 3/15 and the shorter smoke settings of 1/3. The fixed
  order seed and cache capacity are reproducibility/storage settings, not
  quantities inferred from the scout data.

The time cap includes process startup, input/reference construction, compilation,
warmups, sampling, artifact validation, and logging. A running worker is killed
and reaped at its deadline. Cleanup and report writing can finish after that
deadline, but no further repetition starts. The driver never adds an unplanned
statistical look when a time cap interrupts a checkpoint interval.

### Measured A/A advisory floors

The current [floor file](../benchmarks/calibration/2026-10-29-aa2-ef53906c-noise-floors.json)
replaces the first-run CUDA advisory and the residency/CPU-schedule placeholders.
It contains 504 normal CUDA metric rows, 12 batched per-launch CUDA metric rows,
90 CPU-schedule wall-time-per-call rows named `call_ms`, and 128 residency metric
rows. Its CUDA floors cover the `baseline`, `default` and `tile16` paths. The
supplied rows for the removed `scalar32-reduction` and `staged32-reduction`
policies are left out, and `scalar-reduction` has no floor until an A/A run
measures it. GPU-event and wall floors remain separate. Every row has `status: advisory`,
`active: false`, and `gates_pass_fail: false`.

[`examples/benchmarks/aa_noise_advisory.py`](../examples/benchmarks/aa_noise_advisory.py) generates the
file from the [supplied rounded values](../benchmarks/calibration/2026-10-29-aa2-ef53906c-supplied-floors.txt).
It validates complete coverage and pins the input's UTF-8/LF SHA256. Loading also
checks every floor and provenance field against that source, rejecting invented
medians or changed values under the historical identity. These commands only
import/check data; they do not launch a benchmark:

```sh
python examples/benchmarks/aa_noise_advisory.py
python examples/benchmarks/aa_noise_advisory.py --check
```

Each threshold is exactly the supplied `ci_frac`: the full width of the pooled
A+B median bootstrap 95% CI divided by the pooled median of per-process medians.
The bootstrap used 10,000 resamples and seed 20261029. There is no `|A-B|` term,
multiplier, clipping, or conversion to a half-width. These are descriptive floors,
not repeated-look confidence intervals or certified regression tolerances.
Floors above 5% are retained with `above_5_percent_band: true`; they do not cause
an exclusion or performance verdict. The adaptive stopping rule, caps, error
allocation, and its separate placeholder eligibility policy remain unchanged.

Provenance in the file records:

- Second A/A run on lyrica, October 29, 2026, in
  `C:\junk\intellect-perf\2026-10-29-aa2-ef53906c`, at commit
  `ef53906c6974c9e743a897910ea49fd79ca39c1e`.
- Eight balanced AB/BA pairs, original pairs 1-6 plus two recovery pairs.
  Original B7 stalled, so both B7 and its partner A7 were excluded. Each rep was
  a separate process pinned to core 2, with 15 samples, 3 warmups, and 100 launches
  for the batched measurement.
- Residency and CPU-schedule came from a short rerun with four AB/BA pairs per
  suite, also pinned to core 2. **Both families are flagged noisy.** The launcher
  pinned its `nvidia-smi` logger to that same core. Its log had 132 nonzero `0x4`
  throttle-mask samples, all aligned to CPU-schedule processes. Alignment alone
  does not establish a cause.

The six tiny `elementwise-256/*/reuse` and `matmul-7x13x11/*/reuse` cases are
measurable in this artifact and have no `unresolvable` exclusion. Their batched
floors come only from the supplied `B:` rows. Their normal pinned single-call
floors come only from the normal rows. Reports show and check both forms under
distinct labels, so flat batched results cannot hide a single-call launch-overhead
change. Batching still applies to those two explicit workloads; no size cutoff
or default-metric switch was added. Late copies remain diagnostic only and have
no supplied floor.

The headline counts cases with **absolute A/B median difference above 5%**
(`abs(pct_diff) > 5`), not floors above 5%. Recomputed from the full `per-case.csv`
and `short-per-case.csv` in the run directory, they agree with `analysis-final.md`:

| Suite / metric | Cases | `abs(pct_diff) > 5` | Median `ci_frac` | `ci_frac > 0.05` |
|---|---:|---:|---:|---:|
| CUDA normal GPU-event | 420 | 16 | 0.016551746 | 51 |
| CUDA normal wall | 420 | 3 | 0.018318792 | 21 |
| Residency GPU-event | 64 | 7 | 0.044707749 | 30 |
| Residency wall | 64 | 6 | 0.033987339 | 25 |
| CPU-schedule wall | 90 | 3 | 0.011190182 | 10 |

The apparent discrepancy counted different statistics. The generated
`over_5_percent` values under `summary_from_supplied_rows` count `ci_frac > 0.05`.
All 1,078 supplied floors match the full CSV values rounded to four decimals,
so no threshold correction is needed. Rounded floors give medians of 0.01655
and 0.0183 for CUDA GPU-event and wall; the full CSV medians round to 0.0166
and 0.0183. The bootstrap was not rerun. Missing wall/residency medians and other
columns omitted from the committed rounded input remain absent or null.

The roughly 20-us setting is the adaptive driver's configurable
`metric_floor_ms: 0.020` in [`benchmarks/adaptive-defaults.json`](../benchmarks/adaptive-defaults.json);
zero disables it. It is an eligibility floor, not a latency cutoff that selects
batching. A/A batch diagnostics select the two explicit workloads above, across
every `cuda_bench` policy in reuse mode; `--batch-launches` configures the batch
length. Both single-call and batched per-launch GPU/wall rows remain visible for
each of those cases.

PyTorch floors remain placeholders: torch was not installed
(`ModuleNotFoundError`), so no PyTorch A/A data exists. The first-run
[CSV](../benchmarks/calibration/2026-10-29-aa-cffc13cc54-cuda-provisional-noise-floor.csv)
is retained as historical evidence, explicitly superseded by this file.
Its old tiny-case exclusions and possibly-too-loose thresholds are not current
policy.

### A/A sampling diagnostics

The subsequent lyrica diagnosis found that both labels visit fast and slow
states in the ten tiny reuse cases. Their samples split between roughly 7-8 us
and 27-32 us. Clocks did not explain the split; host/driver launch timing is the
current hypothesis. The second pinned run supplies the advisory floors above;
the launch-timing hypothesis remains unconfirmed.

[`benchmarks/aa/run.py`](../benchmarks/aa/run.py) collects this diagnosis without
performance gates. It accepts one existing `--exe` path and never builds a
binary. Both labels use that canonical path, and its SHA256 is checked before
and after each process. Process pairs alternate `ab, ba, ab, ...`. Each label
has its own driver cache under `--cache-dir`; a separate prewarm process for A
and for B must complete before A1 starts. Prewarm observations are labelled
separately and excluded from the measured repetitions. NVRTC's content-checked
cache remains shared across labels and repetitions.

Perf scout owns collection. Set the repetition count and process timeout
explicitly before running this command on the measurement machine:

```powershell
python benchmarks/aa/run.py --exe PATH/TO/cuda_bench.exe `
  --output-dir build/aa-diagnostics --reps $reps --timeout-s $timeoutSeconds
```

`--reps` counts process pairs. `--timeout-s` also applies to the prewarm
processes. Defaults are every `cuda_bench` policy, both allocation modes, 15 samples and
3 warmups; `--case` selects one workload explicitly. `--smoke` retains the full
catalog. The output directory must be new. The script records operational
completion or failure, never a performance pass/fail decision. A worker error,
bad artifact, or timeout still fails collection.

The worker's `--aa-diagnostics` mode preserves normal `samples.csv` and
`summary.csv`. After all normal cases it repeats the selected `elementwise-256`
and `matmul-7x13x11` workloads in the same process, writing `late-samples.csv`
and `late-summary.csv`. The normal and late positions remain separate in the
report. Both retain the existing numerical, plan, source, and sample checks.
For each tiny reuse case/path/position, the diagnostic report gives per-rep
fast, intermediate, and slow sample counts. It also keeps separately labelled
single-call process medians for advisory A/B comparison; those medians do not
replace the occupancy report.
`--fast-max-us` defaults to 8 and `--slow-min-us` to 27, using the reported state
edges as provisional classification choices. Samples at or below the first
edge are fast, at or above the second are slow, and the gap is intermediate.
The state label comes from each sample's GPU-event time; GPU and wall medians
within each state are reported separately. These edges are not regression
thresholds. The original summary medians remain available in the raw artifacts.

After both single-call positions, `batch-samples.csv` records a supplementary
`after_late` measurement for the tiny reuse cases. `--batch-launches` defaults
to 100, matching the second A/A run's batched measurement.
One batch uploads its changed inputs once, repeats the complete direct launch sequence inside one
CUDA-event pair without synchronizing between repetitions, and downloads once.
Each batch's output is checked. Total GPU-event and wall times and their values
per repetition are recorded separately. This measurement never replaces the
existing single-call metric or uses its fast/slow classification. The backend
rejects graphs, per-stage timing, and autotuning for this diagnostic API.

The report uses `--advisory-floors` to select a validated copy of the floor file,
defaulting to the second-run artifact above. A new calibration requires updating
the importer's pinned source and provenance. Single-call and batched per-launch A/B comparisons
have independent GPU and wall floors. A descriptive `exceeds_floor` flag compares
the absolute relative change in process medians with that row's floor. It never
changes exit status or asserts statistical significance. Reports record whether
core, sample count, warmups, and batch size match the calibration settings; a
mismatch is explicit. Late rows and missing floor identities remain uncalibrated.

`--cpu-core N` optionally pins the worker process and launch thread to one plain
core index. It is off by default. Windows uses `SetProcessAffinityMask` and
`SetThreadAffinityMask`; Linux uses `sched_setaffinity`. The worker checks the
requested index against its available affinity mask. There is no core-type
selection or topology-based remapping. `aa-runtime.json` records the requested
core and actual core sampled at rep start/end. `aa-events.jsonl` records UTC,
monotonic timestamps, and actual core at every case start/end, including late
and batched positions. `aa-case-spans.jsonl` adds the full workload/path/mode
identity, from the first checked call to the final sample. Those spans can
overlap because schedule samples rotate. These core samples show where
execution was observed, not continuous CPU residency.

Every rep also records a background CPU-load sample over its worker interval.
The estimate subtracts this process's CPU time from system busy CPU time and
reports logical-core equivalents plus utilization as a fraction of the machine.
Windows uses `GetSystemTimes` and `GetProcessTimes`. It is descriptive and does
not gate or filter observations. Each process log records the effective
benchmark-related environment, all environment names, and explicitly identifies
redacted or omitted values. Driver cache paths are included. The report retains
the native timestamps/load samples and links them to the label and repetition.

### Same-SHA A/A calibration

Run this fixed-checkpoint pilot later on lyrica with one executable used for both
arms and the same schedule. It has not been run yet; the advisory bootstrap
summary above does not replace it. Each arm still starts a separate process. The revision flag is an
operator-declared source label; identical executable SHA256 hashes enforce A/A
artifact identity. It does not substitute for matching build provenance.

```sh
python examples/benchmarks/adaptive_cuda_bench.py --exe PATH/TO/cuda_bench \
  --schedule default --calibrate --calibration-source-revision cffc13c \
  --config benchmarks/adaptive-defaults.json \
  --output-dir build/lyrica-aa --write-config build/lyrica-aa-defaults.json
```

Calibration collects through the configured maximum, regardless of early
equivalence, faster/slower decisions, the timing floor, or existing exclusions.
Every checkpoint records all metrics. Time caps still apply; increase them in
a separate calibration config when necessary to obtain complete pilot data.
The normal short budget may leave expensive cases uncalibrated. Mismatched
executables or schedules are rejected before timing.

`--write-config` emits a new config with A/A provenance, observed coverage,
recommended checkpoints, and explicit unresolved-metric policies. It leaves the
band, error rate, maximum reps, and runtime caps fixed. It does not extrapolate
unknown per-case costs from kernel medians. The recommendations use independent
process medians and are **pilot-derived**, not certified performance thresholds.
Incomplete or noisy cases remain explicitly unresolved. Use the emitted config
for a **fresh independent run**; selecting defaults with the pilot does not turn
that same pilot into confirmatory evidence. No GPU timing or fixed-checkpoint
A/A pilot ran on rita for this change. The advisory JSON above only transforms
the supplied lyrica summaries.

### Caches and output

`--cache-dir` defaults to `build/benchmark-cache`. Every process receives the
same `CUDA_CACHE_PATH` under that directory, with driver caching enabled, and
the same native `--cache-dir` for NVRTC PTX. A cache hit skips NVRTC compilation;
context creation and module loading still happen in each process. The PTX key
contains the complete generated source, compiler options including architecture,
NVRTC version, and the host/toolkit build fingerprint. Entries share the CPU
[module cache](api.md#module-cache) format: each is named by the SHA-256 of its
key and checks a SHA-256 of its PTX. A damaged entry compiles again, and a
failed write never fails a compile. The cache is opt-in through
`CudaJitOptions::compile_cache_directory`, or `cuda.compile_cache_directory` in
`CompileOptions`. Reconfigure and rebuild after a
toolkit upgrade; replacing runtime libraries after the build is unsupported.

`report.json` records effective configuration, executable and measurement-script
hashes, case coverage, process order, process medians, checkpoint history, final
intervals, and stop reasons. Unbounded endpoints use JSON `null`. `report.md`
shows GPU and wall results separately. Each process directory retains its native
config, raw samples, summary, generated sources, stdout/stderr, PID, command,
exit status, artifact hashes, and elapsed wall seconds. Native summaries record
`nvrtc_cache_hit`; `nvrtc_ms` is zero on a hit. Compilation and startup are not
included in `gpu_ms` or `wall_ms`:

- `gpu_ms` is CUDA-event execution time, excluding host transfers.
- `wall_ms` is the whole checked call's wall latency, including transfers and
  runtime overhead, with correctness checking outside the timer.
- Per-process and per-case `elapsed_s` include setup and bookkeeping.

Every completed repetition passes the existing benchmark artifact validator,
including numerical correctness, raw-sample coverage, median consistency, and
plan checks. A worker crash or missing GPU fails the case. Other cases still run
within the suite budget and remain in the report. Exit code 0 requires all metrics to resolve without a
slowdown; 1 means a failure or demonstrated slowdown; 2 means an unresolvable
case with no failure or slowdown. No unresolved result is a pass.

The older capture scripts and PyTorch comparison remain descriptive measurements.
In particular, PyTorch's within-process p10/p90 overlap rule is not this
sequential stopping test and must not be used to stop repeated comparisons.
CTest registers the synthetic stopping/process tests even with examples and
CUDA disabled, plus a CPU-only PTX cache key test. No GPU timing is required for them.

## Compare with PyTorch

`examples/benchmarks/compare_pytorch.py` compares intellect with **eager PyTorch** on the
same float32 inputs. Build its native worker:

```sh
cmake -S . -B build/comparison -DCMAKE_BUILD_TYPE=Release -DINTELLECT_ENABLE_CUDA=ON
cmake --build build/comparison --config Release --target example_pytorch_bench --parallel 4
```

Use a GCC-compatible compiler on PATH for the CPU C JIT, or configure
`INTELLECT_JIT_CC` / pass `--compiler /path/to/clang`. On Windows, use the local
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
- The CPU comparison is **intellect's generated C compiled with `-O2`, without
  `-march`, versus PyTorch's MKL/oneDNN implementations** in the tested wheel.
  Intellect also uses `-fno-fast-math -ffp-contract=off -fno-math-errno`; the Python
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
Keep results under ignored `build/`, or deliberately use the existing
`benchmarks/<date>/` convention. Do not commit ordinary captures or binaries.

### Avoiding contention

Run on an otherwise idle machine, outside other GPU benchmark jobs, and serialize
nightly invocations with CUDA CI/the existing `intellect-cuda` workflow concurrency
group. The script records `nvidia-smi` snapshots before a CUDA case and around its
sampling. It refuses initially busy GPUs (at least 20% utilization or another
compute-only process), and withholds a case if an external GPU process starts
during setup/sampling. Its own driver and worker PIDs are excluded. Windows WDDM
also labels idle desktop processes `C+G`; their presence alone is not rejected.
Snapshots cannot rule out intermittent activity or an already-running graphics
process becoming busy. Missing or malformed telemetry **refuses the case** and is
recorded as a failed row; it is never interpreted as an idle GPU. Inspect the
process list and use `--contention-note` to record known activity;
CPU affinity and GPU clocks are not pinned. Do not compare contaminated runs.

## Manual local workflow

Read the latest report and previous runs on the
[benchmark results page](https://github.com/KrispWaffle/intellect/tree/benchmark-results).
Each successful run updates that branch's README and retains its summary,
measurements and capture manifests under `runs/<run-id>-<attempt>/`. Results
stay in this private repository and do not add commits to the source branch.
An Ubuntu job publishes these small reports after the local measurements finish;
only that publishing job receives repository write permission. Failed runs stay
in Actions and do not replace the last successful report.

**Actions > Benchmarks > Run workflow** runs CPU and CUDA benchmarks on the
local Windows `intellect-gpu` runner. Start the runner first using the command
in [Local GPU runner](testing.md#this-pc), and stop it with Ctrl+C when finished.
The workflow has no push, pull request or scheduled trigger. It shares the
`intellect-cuda` concurrency group with CUDA CI, so the two workflows cannot
measure and test on the GPU at the same time. Other programs on the PC can
still affect timings; close heavy applications before measuring.

Choose `representative` for the full workload set. CPU `smoke` selects its
documented smaller suite; CUDA `smoke` retains every workload. Choose
and 15, 30 or 60 samples after three warmups. Both use a fixed seed of 20261023.
The Release build compiles only the two benchmark targets, with tests and
sanitizers off. The jobs run sequentially:

- CPU C and LLVM JIT, with scalar, block4 and block8 schedules.
- CUDA baseline, default, tile16 and scalar-reduction,
  each with fresh allocation and buffer reuse.

Every measured result is checked against the reference implementation. The
capture tool verifies fresh binaries and records source, compiler and device
provenance. The report also validates raw samples, plan metadata and artifact
hashes. GPU absence, incorrect results or invalid captures fail the workflow.
The full numerical corpus remains in CUDA CI.

The job summary shows call times and timing changes. The `benchmarks-windows`
artifact retains `measurements.csv`, `summary.md`, machine details and both
captures for 90 days. Captures include raw samples, generated sources, plans,
logs and build provenance. Compiled JIT binaries and driver caches are excluded.
CPU timings include validation and scratch allocation. CUDA reports GPU event
time and whole-call time separately. Compile times are single observations,
kept in the CSV; they are not medians of the repeated execution samples.

To compare runs, enter an earlier **Benchmarks run ID**, the number at the end
of its Actions URL, in `baseline_run_id`. Its artifact must still be available.
Use the same suite, sample count, machine and toolchain. The report withholds
percentages when those settings differ and lists added or removed measurements.
Positive percentages mean slower. Source changes and stage/scratch counts are
reported for review. Timing regressions do not fail the job.

`scripts/report_benchmarks.py CAPTURE [--baseline EARLIER_CAPTURE]` can regenerate
the report from downloaded artifacts without executing their binaries. The
capture directory contains `machine.json`, `cpu/` and `cuda/`. The `benchmark`
CMake preset and `.github/scripts/configure_local_cuda.ps1 -Preset benchmark`
also support running the workflow commands directly in PowerShell after loading
the runner environment. Use a new output directory for each capture.

## Record a performance run

`scripts/record_performance.py` records CPU matmul throughput and the full
representative CUDA suite in a new directory. Build the executables first:

```sh
cmake --build build/cuda-msvc --config Release --target example_matmul_bench example_matmul_bench_aot example_cuda_bench --parallel 4
python scripts/record_performance.py --bin-dir build/cuda-msvc/examples/Release --output-dir benchmarks/my-run
```

The defaults measure 256 and 512 square matmuls with one CPU thread and
all logical processors, plus the AOT executable's compiled size. Each CPU
configuration produces three roughly one-second throughput reports. CUDA runs
33 workloads with buffer reuse, three warmups and fifteen samples, once in
Baseline/Default order and once in reverse order. All programs run sequentially.
Use `--threads`, `--sizes`, `--reports` and `--samples` to adjust the capture.

The directory contains CPU sample CSVs, a matmul summary, raw program logs,
CUDA sample CSVs and generated sources, and a manifest with hardware details,
commands, source and executable hashes, and Git state. CUDA results pass the
existing artifact validator before the run is marked complete. An existing
output directory is never overwritten.

The [2026-10-17 capture](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/2026-10-17/matmul-summary.csv) records this
machine's measured rates. Its [manifest](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/2026-10-17/manifest.json)
identifies the working tree used, including uncommitted changes. CPU rows are
medians of throughput reports. CUDA rows convert median per-call latency to
GFLOP/s; GPU-only timings exclude transfers. These statistics and input values
differ, so comparisons describe these workloads rather than a controlled
backend speedup. Compilation and warm-up are excluded. Clocks are not pinned.
CPU captures reject zero-completion intervals: large matmuls can outlast the
CPU benchmark's one-second reporting window, making its median misleading.


### Recorded speeds on 2026-10-17

Intel Core i7-12700 (12 cores, 20 logical processors), RTX 3060 Ti,
driver 617.42, Windows 11, MSVC Release host build. CPU JIT uses the configured
GCC compiler; AOT uses MSVC, so this is not a compiler-controlled comparison.
The throughput table reports **GFLOP/s (billions of floating-point operations
per second), not milliseconds**. Higher throughput is better.
CPU medians and ranges use three reporting windows;
CUDA ranges span two schedule-order runs, each using median latency from 15
samples. These ranges are observations, not confidence intervals.

| Backend | Square size | Mode | CPU median (GFLOP/s) | End-to-end throughput range (GFLOP/s) | GPU-only throughput range (GFLOP/s) |
|---|---:|---|---:|---:|---:|
| JIT CPU | 256 | 1 thread | 3.51 | 3.50-3.53 | - |
| JIT CPU | 256 | 20 threads | 30.85 | 29.32-31.63 | - |
| JIT CPU | 512 | 1 thread | 2.65 | 2.38-2.68 | - |
| JIT CPU | 512 | 20 threads | 19.93 | 16.70-21.56 | - |
| AOT CPU | 256 | 1 thread | 3.02 | 2.92-3.04 | - |
| AOT CPU | 256 | 20 threads | 15.83 | 15.52-19.91 | - |
| CUDA | 256 | baseline | - | 127.0-138.5 | 744.7-744.7 |
| CUDA | 256 | default | - | 135.9-141.0 | 744.7-762.0 |
| CUDA | 512 | baseline | - | 274.2-381.5 | 953.3-960.2 |
| CUDA | 512 | default | - | 284.4-454.4 | 1432.5-1440.4 |
| CUDA | 1024 | baseline | - | 356.3-372.0 | 565.4-597.1 |
| CUDA | 1024 | default | - | 524.1-573.8 | 1289.0-1333.2 |

### Time per matrix multiplication

These completion times use CUDA's `Default` schedule. All values are
**milliseconds (ms)**; lower time is better. Each range spans the two runs'
median per-call times, with 15 samples per run.

| Matrix size | End-to-end time (ms) | GPU execution time (ms) |
|---|---:|---:|
| 256 x 256 | 0.238-0.247 | 0.044-0.045 |
| 512 x 512 | 0.591-0.944 | 0.186-0.187 |
| 1024 x 1024 | 3.74-4.10 | 1.61-1.67 |

End-to-end time includes input uploads, GPU execution, result downloads and
runtime overhead. GPU execution time excludes transfers. Neither includes
compilation or warm-up. The 20-thread CPU throughput above measures concurrent
independent matmuls, not the latency of one matmul.

The full capture includes 18 CPU samples and 1,980 checked CUDA samples across
33 workloads, two schedules and two orders. All CUDA results passed bitwise
checks and artifact validation. Source files `src/cuda_jit.cpp` and
`src/schedule.hpp` changed during the capture; executable hashes did not.
These numbers describe the recorded binaries built before those edits, not
the latest working tree. The capture also predates the schedules `Default`
gives matmuls today ([the default recipe](performance.md#the-default-recipe)),
so it does not measure them. See the manifest for hashes and commands.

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
Use `--compiler FILE` to select a GCC-compatible compiler and `--work-root DIR`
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
options do not reach the kernel. The JIT uses
its configured GCC-compatible compiler. Thus the default Visual Studio build compares MSVC
AOT code with GCC JIT code, including compiler differences. To compare using
the same compiler, configure a separate CMake build using GCC for C and G++
for C++, and pass that GCC executable to the JIT's `--compiler` option.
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

- **End-to-end** includes comparing the inputs with their last upload,
  execution, downloads, synchronization and API overhead. The inputs do not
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

`example_cpu_schedule_bench` is separate from the continuous throughput examples
above. It compares `scalar`, `block4` and `block8` for both C and LLVM across
15 representative matmul/reduction workloads. The block policies start from
`Baseline` and force an output block (`unroll_flat`) only on unfused ordinary 2D matmul
stages that hold one. Reductions and other shapes stay scalar with a reason.
ASM and fused CPU blocks are unsupported. These forced policies bypass the
automatic CPU matmul thresholds.

```sh
cmake --build build/ninja-gcc --target example_cpu_schedule_bench --parallel 4
build/ninja-gcc/examples/cpu_schedule_bench.exe --cc C:/msys64/ucrt64/bin/gcc.exe --clang C:/Users/ijwu3/AppData/Local/Programs/LLVM/bin/clang.exe --output-dir build/cpu-schedule-results
```

These are the development Windows compiler paths. Use your own paths elsewhere,
add `Release/` for multi-configuration builds, and omit `.exe` off Windows.
`--backend c|llvm|both` defaults to `both`. Each backend times `scalar` and each
block schedule that blocks a stage; a schedule that blocks nothing renders the
scalar source, so only its plan is recorded. There is no CPU `--schedule` flag. `--suite smoke` runs 7 smaller
workloads; `--verify-corpus` adds untimed applicable shared cases. No CUDA toolkit
or GPU is needed.

Use `--matmul MxKxN` to replace the measured workloads with an arbitrary positive
2D shape. The command forces **all three variants**, regardless of the automatic
thresholds. `scalar` is unblocked, `block4` forces four lanes, and `block8`
forces eight. Each variant gets its own CSV rows and generated source:

```sh
build/release/examples/Release/cpu_schedule_bench.exe --matmul 64x256x512 --backend both --output-dir build/cpu-matmul-64x256x512
```

Use `--cc FILE` and `--clang FILE` to select the native compilers. Single-config
builds omit `Release/`. `--matmul` cannot be combined with `--case`; `--suite`
still chooses the untimed special-value checks. This is a local experiment,
separate from the official nightly benchmark. The
[automatic CPU rule](performance.md#cpu-matmul-selection) comes from a later
sweep of lanes; the calibration below measured the block kernels that lanes
replaced.

Defaults are three warmups, fifteen rotating paired samples and a scalar-calibrated
batch targeting 10 ms, capped at 4096 calls. Reported milliseconds are per public
`JitKernel::run_into` call, including validation, per-call scratch allocation
and native call overhead. This is neither kernel-only time nor multi-worker
throughput. Results are checked after every batch; special-value tests run
untimed. Code generation, compilation, first-call and warm latency have separate
columns. CPU `config.json` schema version 2, generated C/LLVM, summary/raw CSVs
and special/corpus checks preserve the actual plans and reasons.

For capture provenance and the measured wide LLVM win alongside tiny/odd
regressions, see the [performance guide](performance.md#step-5-measurements).
Those recorded measurements predate the final helper guards. Fresh confirmation
captures used identical generated source and preserved the reported performance
directions. Final CPU and CUDA code checks passed.

### CPU matmul calibration on lyrica

The October 29 and 30, 2026 sweep calibrated a table of minimum M, K and N
per backend for the handwritten block4 and block8 kernels. Lanes replaced the
kernels, and [one rule](performance.md#when-a-matmul-takes-lanes) the tables.
The sweep compared forced scalar,
block4, and block8 plans with `Default` at PR25 head
`3cb8440b7c13cc2920f0db98e8485e4b4cd21b2f`. These are calibration measurements
of that revision. The new automatic policy implementation was not timed.

The host was lyrica, a Windows Ryzen 7 7800X3D with 8 cores and 16 logical
processors. The driver used MSVC 19.44.35229 Release with `/O2 /fp:strict`.
Both generated C and LLVM used clang 23.1.4 with `-O2 -fno-fast-math
-ffp-contract=off`. Process and thread affinity selected logical core 2.
The power plan was Balanced, NVIDIA Overlay remained active, and clocks were
not pinned. Builds and timing were serialized, and the backends ran separately.

CPU coverage was 111 cases per backend, comprising 102 plain matmul shapes and
nine bias shapes. The 222 backend cases produced 888 variant rows and 31,080
measured batches. Coverage included the old threshold boundaries, square shapes
through 512, skinny dimensions through 2048, and small-N and small-K controls.
An interrupted extra `1024x1024x1024` exploration was excluded. All required
cases completed. Shapes here use MxKxN for `[M,K] * [K,N]`.

Each case used five warmups and 35 rotating samples. Scalar calibration targeted
5 ms per batch, capped at 4096 calls. Eighteen CPU cases have seven process runs
each, comprising the original and six fresh repeats. Warm latency covers public
`JitKernel::run_into`, including validation, scratch allocation, native execution,
and the separate add where present. Compilation and output checks are outside
the timed region. This is not kernel-only latency or a whole-model benchmark.

The following bias results are medians of seven process medians, in milliseconds
per public call. Brackets contain pointwise 95% bootstrap confidence intervals
from 10,000 resamples. The old `Default` fused scalar matmul and bias. Forced
block8 used a blocked matmul plus a separate add, including its scratch cost.

| Backend | MxKxN with bias | Old fused `Default` ms [95% CI] | Forced block8 plus add ms [95% CI] |
|---|---|---|---|
| C | 32x128x64 | 0.126942 [0.126767, 0.128142] | 0.109222 [0.109142, 0.109866] |
| LLVM | 32x128x64 | 0.111646 [0.111539, 0.111783] | 0.027233 [0.026987, 0.028543] |
| C | 64x256x512 | 14.264900 [14.145200, 14.631000] | 3.463900 [3.462700, 3.464300] |
| LLVM | 64x256x512 | 14.208000 [13.958700, 14.312100] | 1.087400 [1.086200, 1.093700] |

The C policy selects block4 at `32x128x64`. Its repeated forced-block4 median
with the separate add was 0.109589 ms [0.109513, 0.109817]. These measurements
supported giving eligible blocks priority over scalar bias fusion. They do not
show that fusion is slower at every shape. `Default` now runs the bias add in
each block lane instead, which these runs did not measure.

Every variant passed exact host-reference and scalar-bit checks before timing,
and the output was checked after every timed batch. The driver also asserted
that `9x21x13` stayed scalar on both backends. The checker self-test passed,
and an injected wrong result exited with code 1. Inputs were random finite
values, so these checks do not replace NaN and signed-zero conformance tests.

Broad-sweep intervals use 4,000 bootstrap resamples of seven contiguous
five-sample blocks. Both analyses use seed 20261029 and pointwise 95% intervals,
without familywise correction. Overlapping intervals count as inconclusive.
Among CPU results, 37 variant rows had a maximum/minimum ratio above 1.5,
and 70 identical-source pairs had non-overlapping intervals. Such differences
are noise or code-placement effects, not evidence for a schedule improvement.

Separate CPU profiles reached about one logical core of process activity, but
included compilation, reference computation, and verification. They did not
isolate the warm kernel's dependency, cache, or register bottleneck. Hardware
limiter and cross-machine conclusions remain inconclusive. Applying the
candidate rules to the measured forced modes found no median regression above
5% on the 102 plain shapes per backend. That is an in-sample comparison, not
held-out validation or a timing result for this implementation.

The local evidence bundle is
`C:/junk/intellect-perf/2026-10-29-sweep-pr25-pr26/`. It contains `summary.md`,
`sweep-manifest.json`, raw samples and plans under `A/`, `sweep-analysis.json`,
`replicate-analysis.json` with process medians and ranges, `profiles/`, and
the external `drivers/`. These artifacts are not checked into this repository.
The bundle's `crossover-map.md` covers CUDA only and is outside PR25's CPU scope.
The CPU policy leaves `Baseline`, CUDA selection, and explicit plan legality
unchanged.

## CUDA schedules and buffer reuse

`example_cuda_bench` builds a separate finite NVRTC/driver benchmark with 42
representative workloads, including strict 256³ to 1024³, batched and broadcast
matmuls and reduction cases. The nightly representative suite includes
`mse-4194304-all` (`mean((p-t)*(p-t))`) and
`product-sum-64x65536-axis1` (`sum(r*r2,{1})`) to track the cost of moving
elementwise work into reductions with few outputs. It measures two independent axes:

- `--schedule baseline|default|tile16|scalar-reduction|all|reductions|LIST`
  selects plans. `baseline` remains the default. `all` means
  `baseline,default,tile16`; `reductions` means
  `default,scalar-reduction`. `LIST` is comma-separated.
  `scalar-reduction` keeps `Default` partitioning and matmul choices, then
  forces every reduction to the 256-thread scalar block. Scalar updates
  stay sequential, so those stages keep `Baseline`'s bits; a `default` plan
  reorders sums and is checked
  within the rounding bound of the reordered sum instead of bit for bit.
- `--mode both|allocate|reuse` compares explicit `reuse_device_buffers=false`
  with the default true mode. Allocate mode uploads every input on every run.
  The inputs do not change, so reuse mode uploads them only on the first run;
  later runs compare them with a host copy instead (see
  [unchanged inputs](cuda.md#unchanged-inputs)). Default reuse retains each
  instance's device allocations until destruction, so idle kernels still
  consume device memory.

```sh
cmake --build build/cuda-msvc --config Release --target example_cuda_bench --parallel 4
build/cuda-msvc/examples/Release/cuda_bench.exe --require --schedule reductions --output-dir build/cuda-reduction-results
```

Explicit tile16 covers batched and broadcast matmuls of any size with at
least 2 output rows and 2 columns;
`Default` tiles them from the
[size threshold](performance.md#the-tile-size-threshold). The
[reduction tile](performance.md#explicit-cuda-reduction-schedules) is an
explicit plan choice, which no policy here forces. `Default` reduces 32 or more terms as a
tree where its lanes pay, such as `mse-4194304-all`, whose fused producer runs
in a tree of 1024 lanes split over 32 blocks, and keeps other sums and means
on the scalar path, in 32-thread blocks for few outputs; see
[launch selection](performance.md#cuda-reduction-launch-selection) for the
rule and its measurements.

For an isolated launch comparison, use `--schedule reductions`. `baseline`
also changes fusion, so it is not an isolated scalar launch control. The saved
plan records which stages use each variant and why a forced layout is illegal.
To force a tree in a custom scout, assign
`tree_reduction_schedule(threads, blocks)` to the stage and regenerate with
`generate_cuda`; tree sums and means reorder additions, so compare them within
the rounding bound, as the benchmark does.

No schedule enables FMA or fast math, and every result is checked against an
independent strict host reference outside the timed call: bit for bit, or
within the rounding bound of the reordered sum for a plan that reorders one.
Reused device buffers keep the previous output, so after the timed calls each
schedule and mode runs one more checked call whose device output starts
poisoned; corpus checks run poisoned throughout.
The benchmark prints NVRTC, module load, allocation, upload, GPU-event
execution, download and whole-call timings. CUDA result format 5 is current;
formats 1 and 2 still validate, and formats 3 and 4, which recorded the strict
`Default` reduction layouts, are rejected. Saved
captures enforce their parent manifest's artifact hashes; bare results without
a manifest receive structural checks only. Use `require_manifest=True` for
saved captures, as shown in [capture validation](performance.md#saved-captures-and-bare-results).
See the [performance guide](performance.md#representative-cuda-benchmark) for paired
schedule order, artifacts, fresh captures and measured results, and the
[CUDA benchmark protocol](cuda.md#timings-and-finite-benchmark) for timing
fields. GPU events exclude copies; whole-call wall includes transfers and
runtime overhead. Compile costs are separate from both. The continuous CPU/CUDA
matmul examples above are unchanged. Device residency and autotuning remain
pending.

[Documentation home](index.md)
