# Kernel analysis example

`examples/benchmarks/kernel_analysis.cpp` isolates four forward computations and the
embedding from a transformer so their schedules and runtime costs are easier
to inspect. It needs no dataset. Every execution variant checks its output against an
independent double-precision host calculation with absolute/relative tolerance
of `2e-4`. Each execution path (host, device-resident, and stage-timed) writes
its own output, which is filled with NaN before its first call and again before
sampling. It is checked after both, so a path that leaves its output unwritten
fails. It does not train a model; only the embedding cases compute a gradient.

Build target `example_kernel_analysis` with the `release` preset, then run it
from the repository root:

```sh
cmake --preset release
cmake --build --preset release --target example_kernel_analysis --parallel
build/release/examples/kernel_analysis --cuda --out build/kernel-analysis
```

With another build directory, use
`cmake --build YOUR_BUILD --config Release --target example_kernel_analysis`.
Visual Studio puts the executable in `YOUR_BUILD/examples/Release/`; Ninja
and Makefiles use `YOUR_BUILD/examples/`. CUDA needs a CUDA-enabled build (`AUTO` or `ON`).
The example target copies the required NVRTC DLLs beside the executable on
Windows. Omit `--cuda` to use the CPU C backend.

## Select a workload

`--case` accepts `matmul`, `norm`, `attention`, `attention_exp_log_softmax`,
`loss`, `embedding`, `embedding_onehot`, or `all` (the default).
The default size is 256, with 100 measured calls after two warmups per execution
path. `--size N` accepts 2 through 2048; activations and matrices are `N x N`.
`--samples N` sets the measured calls, from 1 to 1000.
Smaller sizes are launch-bound: at `N=32` each CUDA launch costs about 5 us
regardless of schedule, and identical Baseline/Default code differed by up to
45% between runs. The report prints a warning below 256 or 100 samples.
Attention has `N` tokens, `N` features, and a causal mask that the kernel
computes from index vectors, so no `[N,N]` mask is uploaded. `--heads H`, which
must divide `N`, splits the features into `H` heads of `N/H` each, as
`nn::MultiheadAttention` does, so both attention matmuls are batched over the
heads. Other cases ignore it. `attention` weights
the values with `nn::softmax`; `attention_exp_log_softmax` uses
`exp(nn::log_softmax(scores))`, the formulation `nn::softmax` replaced in the
transformer example. The loss case has
`N` rows and `N` classes. The embedding cases look up `N` token ids, with
repeats, in an `[N,N]` table and compute the table gradient of `sum(e * e)` for
the lookup `e`, so one kernel holds both the forward lookup and the backward
scatter. `embedding` uses `gather`; `embedding_onehot` multiplies one-hot rows
by the table, the formulation `gather` replaced in the transformer example.
Inputs use seed 42, so reruns use the same values.

Compare a small attention workload with a larger one:

```sh
build/release/examples/kernel_analysis --cuda --case attention --size 64 --out build/attention-64
build/release/examples/kernel_analysis --cuda --case attention --size 512 --out build/attention-512
build/release/examples/kernel_analysis --cuda --case attention --size 1024 --heads 16 --out build/attention-1024x16
```

On CUDA, `Default` tiles the matmul case from `--size 256`, the default, with
the 32x32 tile. `--size 320` takes the 64x64 tile. Below 256 the matmul stays
scalar.
Use separate output directories to preserve comparisons. `--out` overwrites
the example's generated files at that destination.

## Read the results

- `baseline` uses the Baseline schedule; `default` enables the
  automatic scheduling/fusion choices, including
  [tree reductions](cuda.md#tree-reductions) and row groups on CUDA and
  [split sums](performance.md#cpu-split-sums) on the CPU, whose sums and means
  reassociate additions. CUDA also adds `default-reuse`, which uses
  the same Default schedule and enables scratch storage reuse across
  nonoverlapping intermediate lifetimes.
- Each stage reports its operation, output shape, schedule, buffer dependencies,
  used versus declared arguments, and CUDA launch dimensions. The schedule is
  the plan's, such as `scalar` or `split(0,256)+local(0,16)+unroll(0,2)`.
  `output_threads` appears only for scalar schedules without transformations;
  it is not GPU occupancy. The buffer
  footprint counts each referenced buffer once and is not measured memory traffic.
- Each buffer reports its name when known, producer, last reader, and number
  of reading stages. Peak live scratch counts simultaneous logical lifetimes,
  including inputs and outputs of each stage. CUDA's physical scratch count
  comes from the actual allocation plan. Neither includes all device memory.
- Host `run_into()` timing on CUDA includes the output download and comparing
  the inputs with their last upload. The inputs do not change, so only the
  first warm-up uploads them.
  Device-resident `run_device()` timing excludes initial buffer allocation,
  input uploads, and the validation download; inputs stay unchanged on the GPU.
  Both paths synchronize before returning. This measures repeated forward
  execution, not a training pipeline with changing weights.
- Wall times report minimum, median, and p95 using nearest-rank percentiles.
  Compilation is separate. CUDA also reports `GPU execution ms` from events
  spanning the complete launch sequence, including possible gaps between
  kernels. Compare schedules by GPU execution medians: wall times add host
  launch and synchronization jitter. In repeated runs at `N=256` on an RTX
  5070, the GPU medians of identical Baseline/Default code stayed within
  2%, while their wall medians differed by up to 14%.
- Every variant of a case is compiled first, then all paths (host, resident,
  and stage-timed) are sampled round-robin, so interference and GPU clock
  changes affect each variant equally. Consecutive calls of one path therefore
  do not share warm caches.
- When a variant generates the same source as `baseline`, the report says so.
  For `default`, any timing difference is then measurement noise, which gives
  a noise floor for the other comparisons.
- On CUDA, `Per-stage GPU ms` lists each launch's median and p95 GPU time,
  slowest first, with its share of the total. It comes from a second build of
  the same source compiled with `CompileOptions::cuda.stage_timing`, which
  records an event after each launch; the whole-call samples above use the
  build without those events. Each stage time runs from the previous event to
  the end of its launch, so a stage the host issued late also counts the GPU's
  idle wait. Stage indices match the stage list and `-plan.txt` files.

`--out` saves `report.txt`, `summary.csv`, and a source file plus stage-plan
file for each workload/schedule; CUDA also writes `stages.csv` with one row
per stage. CSV timings are milliseconds, and memory columns are bytes. CPU rows
leave device-resident, GPU, and slowest-stage fields empty.

With `--cuda`, the program exits with 77 when no usable GPU is present, or
with 1 when `--require` is also given.
The source and plans let you connect stage indices back to generated operations.
