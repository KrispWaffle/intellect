# Matmul benchmarks

## JIT benchmark

`matmul_bench` uses one worker per logical CPU processor by default. Each worker
compiles a square float32 matmul and checks the results of three warm-up runs.
It then runs continuously with its own input and output buffers. Reports show
combined FLOP/s, GFLOP/s and completed matmuls across all workers.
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
-ffp-contract=off`, or `/O2 /fp:strict` for MSVC. The JIT uses its configured
GCC-compatible compiler. Thus the default Visual Studio build compares MSVC
AOT code with GCC JIT code, including compiler differences. To compare using
the same compiler, configure a separate CMake build using GCC for C and G++
for C++, and pass that GCC executable to the JIT's `--compiler` option.
Neither benchmark includes compilation time in its throughput measurement.

## Finite CPU schedule latency benchmark

`example_cpu_schedule_bench` is separate from the continuous throughput examples
above. It compares `scalar`, `block4` and `block8` for both C and LLVM across
15 representative matmul/reduction workloads. The block policies start from
`Baseline` and force `CpuOutputBlock` only on legal unfused ordinary 2D matmul
or adjacent-axis reduction stages. Other shapes stay scalar with a reason.
ASM and fused CPU blocks are unsupported. Automatic policies are unchanged.

```sh
cmake --build build/ninja-gcc --target example_cpu_schedule_bench --parallel 4
build/ninja-gcc/examples/cpu_schedule_bench.exe --cc C:/msys64/ucrt64/bin/gcc.exe --clang C:/Users/ijwu3/AppData/Local/Programs/LLVM/bin/clang.exe --output-dir build/cpu-schedule-results
```

These are the development Windows compiler paths. Use your own paths elsewhere,
add `Release/` for multi-configuration builds, and omit `.exe` off Windows.
`--backend c|llvm|both` defaults to `both`; all three schedules run for each
backend. There is no CPU `--schedule` flag. `--suite smoke` runs 7 smaller
workloads; `--verify-corpus` adds untimed applicable shared cases. No CUDA toolkit
or GPU is needed.

Defaults are three warmups, fifteen rotating paired samples and a scalar-calibrated
batch targeting 10 ms, capped at 4096 calls. Reported milliseconds are per public
`JitKernel::run_into` call, including validation, per-call scratch allocation
and native call overhead. This is neither kernel-only time nor multi-worker
throughput. Results are checked after every batch; special-value tests run
untimed. Code generation, compilation, first-call and warm latency have separate
columns. CPU `config.json` schema version 1, generated C/LLVM, summary/raw CSVs
and special/corpus checks preserve the actual plans and reasons.

For capture provenance and the measured wide LLVM win alongside tiny/odd
regressions, see the [performance guide](performance.md#step-5-measurements).
Those recorded measurements predate the final helper guards. Fresh confirmation
captures used identical generated source and preserved the reported performance
directions. Final CPU and CUDA code checks passed.

## CUDA schedules and buffer reuse

`example_cuda_bench` builds a separate finite NVRTC/driver benchmark with 40
representative workloads, including strict 256³ to 1024³, batched and broadcast
matmuls and 7 added reduction cases. It measures two independent axes:

- `--schedule baseline|default|tile16|scalar32-reduction|staged32-reduction|all|reductions|LIST`
  selects plans. `baseline` remains the default. `all` still means only
  `baseline,default,tile16`; `reductions` means
  `default,scalar32-reduction,staged32-reduction`. `LIST` is comma-separated.
  The reduction policies keep `Default` matmul choices, then request the
  smaller 32-thread scalar block or 32x32 shared-staged suffix reduction.
  Unsupported shapes stay scalar with a reason. Every output still updates
  sequentially; staging does not mean reassociation.
- `--mode both|allocate|reuse` compares explicit `reuse_device_buffers=false`
  with the default true mode. Both modes upload current host inputs on every
  run. Default reuse retains each instance's device allocations until
  destruction, so idle kernels still consume device memory.

```sh
cmake --build build/cuda-msvc --config Release --target example_cuda_bench --parallel 4
build/cuda-msvc/examples/Release/cuda_bench.exe --require --schedule reductions --output-dir build/cuda-reduction-results
```

Explicit tile16 still covers legal batched and broadcast matmul; only automatic
`Default` batch tiling remains deferred. All new CPU/reduction schedules are
explicit plan choices, not new `GenerateOptions` settings.

Every schedule keeps strict float32 arithmetic, and every result is checked
bit-for-bit against an independent host reference outside the timed call.
The benchmark prints NVRTC, module load, allocation, upload, GPU-event
execution, download and whole-call timings. CUDA result format 3 records
reduction fields and counts; retained formats 1 and 2 still validate. Saved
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

[Back to the README](../README.md)
