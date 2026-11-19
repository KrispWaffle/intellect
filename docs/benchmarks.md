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
its workloads with the Default schedule, on random data seeded in the program:

| Result | Unit | Workload | Checked on |
| --- | --- | --- | --- |
| `kernels.matmul-1024` | GFLOP/s | 1024x1024 by 1024x1024 matmul | 64x64, against a host matmul |
| `kernels.sum-8192x8192-axis1` | GB/s read | row sums of 8192x8192 (256 MB, larger than a desktop last-level cache) | 64x128, against a double sum |
| `kernels.attention-1024x8` | ms | causal attention over [1024, 1024] in 8 heads, as `examples/benchmarks/kernel_analysis.cpp` builds it | n = 32 in 2 heads, against a double host attention |
| `training.mnist-step` | ms | one Adam step of `mnist::mlp()` on a batch of 128 | batch 4 |
| `training.transformer-step` | ms | one Adam step of the example transformer's default `Config` on one window | `Config{4, 8, 2, 1}` |

A Kernels result times the kernel alone. On CUDA its inputs are uploaded to
device buffers once, and each timed call is one `run_device` into a device
output, so no host copy, compare or download is inside the timer. On the CPU
each timed call is one host `run_into`, which has no transfers. A Training
result times one full optimizer step end to end, as a training loop calls it:
uploads, the forward and backward kernels, the update, and the download of the
loss and parameters. Each result is the median of 15 calls after 3 warmups. A
training step's check compares the loss it returns, which comes from the
weights before its update, with a double-precision host forward pass, and
requires the update to change every parameter and leave it finite. The
full-size step passes the same parameter check after its last timed call. The
models come from `examples/training/mnist.hpp` and `transformer.hpp`, which the
examples also use.

Run a program by hand with `intellect benchmarks/suite/kernels.cpp --device cpu`
(or `cuda`). It prints one line per number on stdout:

```text
result kernels.matmul-1024 GFLOP/s 212.4 higher
```

The fields are the result name, the unit, the value, and whether `higher` or
`lower` is better. A name is the file's stem, a dot, and the workload, in
lowercase letters, digits, `.` and `-`.

### Writing a suite program

A suite program is a table of workloads handed to `bench::main` from
`benchmarks/suite/bench.hpp`. Each workload checks a small instance against a
host reference with `run.check` (or `run.compare` for values a step already
returned), times the full-size kernel with `run.kernel_seconds` (a training
step with `run.step_seconds`, or a whole call with `run.seconds`), and returns
its number. `bench::main` fails a
workload that never checks or never times. `run.check` runs the call into two
differently poisoned outputs, with CUDA device memory poisoned as well, so a
call that writes nothing fails. Both timers poison the output before every
timed call, outside the timer, and fail a call that leaves any of it unwritten;
`run.kernel_seconds` on CUDA poisons the device output and downloads it after
the call. `run.step_seconds` checks the loss each step returns the same way,
and after the timed steps requires every parameter it was given to be finite
and changed, so a step whose update writes nothing fails. A small instance's
step checks its update with `bench::snapshot` and `bench::require_updated`.
`bench::main` exits 77 when the device is unavailable and 2 for a device it does
not know. A new `.cpp` in the folder joins the suite with no other
registration.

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
does not establish equivalence. That comparison had no baseline for the
reduction cases of PR #19 or the PyTorch cases of PR #20; the latter were
listed, not measured.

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

The current [floor file](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/calibration/2026-10-29-aa2-ef53906c-noise-floors.json)
replaces the first-run CUDA advisory and the residency/CPU-schedule placeholders.
It contains 504 normal CUDA metric rows, 12 batched per-launch CUDA metric rows,
90 CPU-schedule wall-time-per-call rows named `call_ms`, and 128 residency metric
rows. Its CUDA floors cover the `baseline`, `default` and `tile16` paths. The
supplied rows for the removed `scalar32-reduction` and `staged32-reduction`
policies are left out, and `scalar-reduction` has no floor until an A/A run
measures it. GPU-event and wall floors remain separate. Every row has `status: advisory`,
`active: false`, and `gates_pass_fail: false`.

[`examples/benchmarks/aa_noise_advisory.py`](https://github.com/KrispWaffle/intellect/blob/main/examples/benchmarks/aa_noise_advisory.py) generates the
file from the [supplied rounded values](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/calibration/2026-10-29-aa2-ef53906c-supplied-floors.txt).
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
`metric_floor_ms: 0.020` in [`benchmarks/adaptive-defaults.json`](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/adaptive-defaults.json);
zero disables it. It is an eligibility floor, not a latency cutoff that selects
batching. A/A batch diagnostics select the two explicit workloads above, across
every `cuda_bench` policy in reuse mode; `--batch-launches` configures the batch
length. Both single-call and batched per-launch GPU/wall rows remain visible for
each of those cases.

PyTorch floors remain placeholders: torch was not installed
(`ModuleNotFoundError`), so no PyTorch A/A data exists. The first-run
[CSV](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/calibration/2026-10-29-aa-cffc13cc54-cuda-provisional-noise-floor.csv)
is retained as historical evidence, explicitly superseded by this file.
Its old tiny-case exclusions and possibly-too-loose thresholds are not current
policy.

### A/A sampling diagnostics

The subsequent lyrica diagnosis found that both labels visit fast and slow
states in the ten tiny reuse cases. Their samples split between roughly 7-8 us
and 27-32 us. Clocks did not explain the split; host/driver launch timing is the
current hypothesis. The second pinned run supplies the advisory floors above;
the launch-timing hypothesis remains unconfirmed.

[`benchmarks/aa/run.py`](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/aa/run.py) collects this diagnosis without
performance gates. It accepts one existing `--exe` path and never builds a
binary. Both labels use that canonical path, and its SHA256 is checked before
and after each process. Process pairs alternate `ab, ba, ab, ...`. Each label
has its own driver cache under `--cache-dir`; a separate prewarm process for A
and for B must complete before A1 starts. Prewarm observations are labelled
separately and excluded from the measured repetitions. NVRTC's content-checked
cache remains shared across labels and repetitions.

Set the repetition count and process timeout explicitly before running
this command on the measurement machine:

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

This fixed-checkpoint pilot uses one executable for both arms and the same
schedule. The repository holds no result of it, and the advisory bootstrap
summary above does not replace one. Each arm still starts a separate process. The revision flag is an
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
that same pilot into confirmatory evidence. The advisory JSON above only
transforms the supplied lyrica summaries.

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

Run on an otherwise idle machine, outside other GPU benchmark jobs, CUDA CI
and the Benchmarks workflow. The script records `nvidia-smi` snapshots before a CUDA case and around its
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
documented smaller suite; CUDA `smoke` retains every workload. Choose 15,
30 or 60 samples, taken after three warmups. Both use a fixed seed of 20261023.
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
the 42 representative workloads with buffer reuse, three warmups and fifteen
samples, once in Baseline/Default order and once in reverse order. All
programs run sequentially.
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
separate from the continuous throughput examples above. It needs a native JIT
compiler, but no CUDA toolkit or GPU:

```sh
cmake --build --preset release --target example_cpu_schedule_bench --parallel 4
build/release/examples/cpu_schedule_bench --self-test
build/release/examples/cpu_schedule_bench --cc /usr/bin/gcc --clang /usr/bin/clang --output-dir build/cpu-schedule-results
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
toolkit, build configuration and sample counts;
[`capture_cuda_bench.py`](#captures-artifacts-and-freshness) records them and
refuses stale builds.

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
separate from the existing CUDA/CPU benchmark manifest schema and validator:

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
verification and manual-source fallback. This resident benchmark does not enable
tuning; the separate [finite tuning example](cuda.md#optional-autotuning) does.

## Captures, artifacts and freshness

`examples/benchmarks/capture_cuda_bench.py` wraps a run with build provenance. It owns
`--output-dir`, which must be inside the project and new or empty. It puts the
CUDA build's `bin` directory on `PATH` and uses a fresh `CUDA_CACHE_PATH` inside
the capture directory. `--target cpu_schedule_bench` captures the CPU benchmark
instead and requires explicit paths for the selected JIT compilers:

```sh
python examples/benchmarks/capture_cuda_bench.py --build-dir build/cuda-msvc --output-dir build/captures/run1 -- --require --verify-corpus --schedule reductions
python examples/benchmarks/capture_cuda_bench.py --build-dir build/cuda-msvc --target cpu_schedule_bench --output-dir build/captures/cpu1 -- --cc /usr/bin/gcc --clang /usr/bin/clang --verify-corpus
```

Before running, it refuses a stale build: the binary and core library must be
newer than compiled-source, CMake and toolchain inputs, the binary newer than the
library, and objects older than what they were linked into. If a
configuration-only change trips this, rebuild with
`cmake --build build/cuda-msvc --config Release --target example_cuda_bench --clean-first`.
After the run, it rejects the capture if sources, binary or build inputs
changed. `capture.json` records the command, git state, hashes, compiler,
device, driver, NVRTC version and flags. Run it with no other build or GPU work
active, and rebuild before capturing after any source or CMake change.

The benchmark writes `results/` inside the capture directory with
`config.json`, one generated `.cu` source per case and schedule,
`summary.csv`, `samples.csv` and optionally
`corpus.csv`. `config.json` has its own `schema_version`, separate from
`capture.json`:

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
  stage. The outer capture manifest remains version 1.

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
until that inventory is updated. `tools.benchmark_validator` runs the artifact and freshness controls
without a GPU, as `python tests/examples/test_cuda_bench.py --unit-tests --work-dir DIR`.
The CUDA corpus must cover every name in `tests/support/numeric_case_names.txt`,
not just the names its own rows contain.

### Saved captures and bare results

`validate(directory, *, require_manifest=False)` and `validate_cpu` automatically
enforce an existing parent `capture.json`. The shared
`verify_capture_artifacts` in `examples/benchmarks/capture_cuda_bench.py` checks every
results file's SHA256 and byte count, exact file coverage and contained,
canonical, unique paths. Missing files, duplicate manifest keys, malformed
records and aliased or escaping paths reject. An invalid existing manifest
never falls back to bare-results validation. Successful capture assembly also
requires manifest verification after writing `capture.json`.

For a saved capture, use `require_manifest=True` so a missing manifest is an
error too. Run this Python example from the repository root after the two
capture commands above:

```python
from pathlib import Path
import sys

sys.path.insert(0, "tests/examples")
from test_cuda_bench import validate, validate_cpu

validate(Path("build/captures/run1/results"), require_manifest=True)
validate_cpu(Path("build/captures/cpu1/results"), require_manifest=True)
```

Only when no parent `capture.json` exists does default validation accept bare
executable results or a pre-manifest assembly directory with structural,
timing and source-length checks. That legacy path does not establish content
integrity and can accept a same-size source edit. Empty directories are not
hashed, but an existing manifest must cover every results file, including
nested or unreferenced files. Saved byte hashes are checked against their own
manifest, not today's source/build files. Copies with different modification
times still validate when their bytes match. The separate pre/post build
freshness checks establish what a new capture measured; saved-artifact
verification does not establish that an old capture measures current code.

[Documentation home](index.md)
