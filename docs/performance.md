# Performance schedules and benchmarks

This guide covers the first performance milestone: stage plans, the `Default`
schedule with direct matmul bias fusion, the strict 16x16x16 CUDA matmul tile,
and the schedule-aware CUDA benchmark. Everything here keeps the strict float32
contract described in [CUDA execution](cuda.md#stages-and-numerical-behavior).

Roadmap steps 5 to 7 are **not** implemented yet:

- strict reduction schedules and tiled CPU schedules;
- device-resident buffers and lifetime-aware scratch allocation (today every
  CUDA run uploads its inputs and downloads its output, even with buffer reuse);
- bounded optional autotuning.

FMA, Tensor Cores, reassociated reductions and tile sizes other than 16x16x16
are outside this work.

## Graph optimization versus schedules

`GenerateOptions` has two independent settings:

- `optimize` (default `true`) rewrites the graph before planning, for example
  constant folding. It changes which operations exist.
- `schedule` (default `ScheduleMode::Baseline`) decides how the remaining
  stages execute. It never changes graph semantics.

All four combinations are valid. The CUDA runtime's `reuse_device_buffers`
setting is a third, separate axis: it changes allocation, never the plan. The
schedule modes are:

- `Baseline`: one stage per matmul, axis reduction and the output, every stage
  scalar and nothing fused. This is the public default.
- `Default`: fuses a direct matmul bias epilogue on every backend. On CUDA only,
  it also selects the strict tile for large ordinary 2D matmuls. C, LLVM and
  assembly stay scalar.

```cpp
GenerateOptions options{genType::CUDA};
options.schedule = ScheduleMode::Default;
GeneratedKernel k = generate(matmul(a, b) + bias, options);
std::cout << pretty_print_plan(k.plan);
```

The `intellect` command line has no schedule option and always uses `Baseline`.

## Inspecting a plan

`GeneratedKernel::plan` is the `KernelPlan` that produced the source. To see
plans without generating code, call `plan_stages(root, backend, mode)` on a
lowered graph, as [examples/ir.cpp](../examples/ir.cpp) does for both modes and
for C and CUDA. Run `build/ninja-gcc/examples/ir.exe` or
`build/cuda-msvc/examples/Release/ir.exe`; it needs no GPU.

`pretty_print_plan` prints one line per stage. For a 1024x1024x1024 matmul
plus bias on CUDA:

```text
Baseline:
stage 0 -> buffer 3 MATMUL %6 [1024,1024] schedule=scalar reads=[0,1] baseline scalar schedule
stage 1 -> buffer 4 ADD %7 [1024,1024] schedule=scalar reads=[2,3] baseline scalar schedule
Default:
stage 0 -> buffer 3 ADD %7 [1024,1024] schedule=cuda_matmul tile=16x16x16 compute=%6 reads=[0,1,2] strict 16x16x16 matmul; fused matmul bias
```

Each `StagePlan` holds the stored `value`, the `compute` matmul or reduction
(different from `value` only when fused), the destination buffer, the exact
sorted buffers it reads, its `StageSchedule` and a `reason`. The reason says
why a stage is scalar:

| Reason | Meaning |
|---|---|
| `baseline scalar schedule` | `Baseline` mode |
| `scalar elementwise or reduction stage` | not a matmul stage |
| `scalar backend` | C, LLVM or assembly |
| `vector matmul uses scalar promotion` | a rank-1 operand |
| `empty output or zero K` | nothing to tile |
| `batched matmul awaits measured tile crossover` | rank > 2 operands |
| `matmul below measured conservative tile threshold` | ordinary 2D, too small |
| `strict 16x16x16 matmul` | tiled automatically |

A `; fused matmul bias` suffix marks a fused stage.

Empty stages stay in the plan but emit no code or launch. CUDA launches match
the nonempty stages one to one, in order. Scalar launches have zero tile
fields, `lhs_buffer`, `rhs_buffer` and `shared_bytes`. Tiled launches use a
logical 16x16 tile with a physical block of `(256,1,1)` threads,
`shared_bytes = 2048` and a grid of `batches * ceil(M/16) * ceil(N/16)` blocks,
and name their operand buffers.

## Direct bias fusion

`Default` fuses `ADD(matmul, bias)` or `ADD(bias, matmul)` only when all of the
following hold:

- the ADD has the matmul's output shape, so the bias broadcasts into it;
- the matmul has no other consumer in the graph;
- the bias is a leaf (input or scalar constant) or a value the `Baseline` plan
  already materializes.

The fused stage computes the complete matmul (seeded with +0, ascending K),
then performs one rounded add in the original operand order. Chained
epilogues, reduction epilogues and bias expressions that would need
recomputing are not fused. Non-leaf matmul operands remain materialized. A
fused stage removes one launch and one scratch buffer.

## Strict tiled matmul

`Default` tiles a CUDA matmul stage automatically only when both operands are
ordinary 2D matrices with M >= 16, N >= 16, K >= 128 and M*N*K >= 2^27.
Smaller, batched and broadcast matmuls stay scalar with a reason.

You can request the tile explicitly on any matmul stage with rank >= 2
operands, K > 0 and a nonempty output, including batched and broadcast inputs
below the threshold. Edit the plan, then regenerate the source and launches
together with `generate_cuda` (declared in `render/cuda.hpp`):

```cpp
#include "render/cuda.hpp" // not included by intellect.hpp

GeneratedKernel k = generate(output, options);
for (auto &stage : k.plan.stages)
  if (stage.compute && stage.compute->op == Op::MATMUL)
    stage.schedule = {ScheduleKind::CudaMatmul, 16, 16, 16};
CudaCode code = generate_cuda(k.plan, k.kernel_name);
k.source = std::move(code.source);
k.launches = std::move(code.launches);
auto kernel = CudaJitKernel::compile(std::move(k));
```

Never compute launches yourself. `generate_cuda` validates the plan and throws
for illegal tiles: rank-1 operands, K = 0, empty outputs and any tile other
than 16x16x16. `CudaJitKernel::compile` checks that plan, launches and
bindings agree and that the shared memory fits the device. The edited
`reason` is not updated for you; the benchmark rewrites it when it forces a
tile.

Each thread accumulates one output from +0 in ascending K with separate
`__fmul_rn` and `__fadd_rn`. Zero-padded tile elements are loaded but never
added. The arithmetic order is the scalar schedule's, so results match it
bit for bit. The CUDA hardware tests compare forced-tile and fused plans
bitwise against the same host references as the scalar schedule.

## Representative CUDA benchmark

`example_cuda_bench` is a finite NVRTC/driver benchmark. Schedules are a
separate axis from `--mode` (explicit allocation versus default buffer reuse):

```sh
cmake --build build/cuda-msvc --config Release --target example_cuda_bench --parallel 4
build/cuda-msvc/examples/Release/cuda_bench.exe --self-test
build/cuda-msvc/examples/Release/cuda_bench.exe --require --schedule all --output-dir build/bench-results
```

- `--schedule baseline|default|tile16|all|a,b,...` defaults to `baseline`, so
  an unqualified run measures the scalar schedule. Unknown, duplicate or empty
  names exit 2.
- `--mode both|allocate|reuse` defaults to `both`. `allocate` sets
  `reuse_device_buffers=false`; `reuse` is the API default.
- `default` is `ScheduleMode::Default`. `tile16` starts from the `Default`
  plan and forces 16x16x16 on every legal matmul stage. Illegal stages stay
  scalar and their reason gains `; tile16 not legal: ...`.
- The representative suite has 33 workloads: the original 24 plus 9 strict
  matmul workloads (127x129x65, 256³, 512³ with and without bias, 1024³ with
  and without bias, batched 4x256³, broadcast and broadcast+bias). Matmul
  references use the same order and rounding as the host reference.
- The defaults are 3 warmups and 15 samples per case, mode and schedule.
  `--suite smoke` runs the first 8 workloads and `--case NAME` selects one.
- Each schedule compiles and takes one checked first call. Warmups and samples
  then rotate, so sample i runs schedule (i+p) mod S at position p. Outputs are
  NaN-poisoned before every call and checked bitwise outside timing.
- Every variant asserts that each nonempty stage maps to a launch with the same
  destination, reads, kind and tile, so a tile label cannot hide a scalar
  fallback.
- Timed rows keep graph optimization on. `--verify-corpus` adds untimed checks
  of every numeric test case for each schedule, both optimize settings and
  both modes.
- `--self-test` needs no GPU. It checks the matmul reference bitwise and the
  schedule selection for baseline, default and tile16.

Without CUDA the benchmark exits 77, or 1 with `--require`. Run it with no
other GPU or build work active.

## Captures, artifacts and freshness

`examples/capture_cuda_bench.py` wraps a run with build provenance. It owns
`--output-dir`, which must be inside the project and new or empty. It puts the
build's CUDA `bin` directory on `PATH` and uses a fresh `CUDA_CACHE_PATH` inside
the capture directory:

```sh
python examples/capture_cuda_bench.py --build-dir build/cuda-msvc --output-dir build/captures/run1 -- --require --verify-corpus --schedule all
```

Before running, it refuses a stale build: the binary and core library must be
newer than every source, CMake and toolchain input, the binary newer than the
library, and objects older than what they were linked into. If a
configuration-only change trips this, rebuild with
`cmake --build build/cuda-msvc --config Release --target example_cuda_bench --clean-first`.
After the run, it rejects the capture if sources, binary or build inputs
changed. `capture.json` records the command, git state, hashes, compiler,
device, driver, NVRTC version and flags. Run it with no other build or GPU work
active, and rebuild before capturing after any source or CMake change.

The benchmark writes `results/` inside the capture directory with
`config.json`, one generated `.cu` source
per case and schedule, `summary.csv`, `samples.csv` and optionally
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

`validate()` in `examples/test_cuda_bench.py` checks both versions. For version
2 it recomputes each policy's tiling from the recorded shapes and checks
launch-stage identity, counts and the rotation order. The `example.cuda_bench`
test runs a smoke capture with `--schedule all` and validates it;
`python examples/test_cuda_bench.py --unit-tests` runs the artifact and
freshness controls without a GPU.

## Measured results and limits

The milestone measurement used one RTX 3060 Ti (compute 8.6, driver 617.42),
NVRTC 12.8 and an MSVC 19.51 Release build with `/fp:strict`: 3 warmups and 15
samples, both modes, all three schedules, run once in forward and once in
reversed schedule order. All results matched bitwise.

For each run, the ratio is the median over samples of Baseline time divided by
`Default` time for the same sample index. The figures below are the geometric
mean of the forward and reversed runs, rounded; ranges cover both allocation
modes. Higher is faster.

| Workload | `Default` plan | GPU events | Whole call |
|---|---|---:|---:|
| 1024³ matmul | tiled | ~1.95x | ~1.35-1.45x |
| 1024³ matmul + bias | fused, tiled | ~1.9-1.95x | ~1.3-1.4x |
| 512³ matmul | tiled | ~1.4-1.6x | ~1.1-1.15x |
| 512³ matmul + bias | fused, tiled | ~1.45-1.6x | ~1.2x |

GPU events time the stage launches only. Whole call is the complete `run_into`,
including uploads and downloads, so its gain is smaller. On this GPU, expect
roughly 2x less kernel time and 1.3-1.45x faster calls for 1024³ matmuls, not a
fixed factor.

The estimator matters. An earlier 1024³ measurement reported 2.195x as a ratio
of independent medians (3.658 / 1.666 ms GPU events). The same estimator on the
new forward reuse run gives 2.185x, so the results agree. The ~1.95x above is a
median of paired ratios, which is a different statistic. Separate same-source
control runs of the 1024³ case gave paired-ratio medians from 1.78x to 2.37x
depending on context count, schedule order and output-checking cadence.

Other observations:

- Bias fusion alone removes a launch and its scratch buffer. On small matmuls
  it reduces GPU-event time by roughly 1.2-1.45x, but whole-call differences
  stay within noise.
- Forced tile16 helps the 256-sized square, batched and broadcast cases in GPU
  events, slows irregular shapes such as 127x129x65 and 63x127x95, and has no
  measurable effect on tiny shapes. This supports keeping the conservative
  automatic threshold and leaving batched tiles explicit.

Read the numbers with these limits:

- Each `CudaJitKernel` owns a separate context, and the first-created kernel
  shows slower wall time even with byte-identical sources. Reversing the
  schedule order flips the bias. Combine forward and reversed runs, and treat
  whole-call differences under about 10% on small cases as noise.
- GPU events on kernels of a few microseconds are quantized near 1 µs, so
  small-case event ratios are noisy.
- Clocks were not pinned and absolute times vary between runs. These are
  single-machine observations, not hardware-independent speedups.

[Back to the README](../README.md)
