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

## CUDA allocation baseline and default buffer reuse

`example_cuda_bench` builds a separate finite NVRTC/driver benchmark. It compares
explicit `reuse_device_buffers=false` with the default true mode using the same
strict CUDA source. It runs four workloads with three warmups and fifteen samples
per mode, and checks every result bit-for-bit against an independent host loop
outside the timed call. Both modes upload current host inputs on every run.
Default reuse retains each instance's device allocations until destruction, so
idle kernels still consume device memory.

The benchmark prints NVRTC, module load, allocation, upload, GPU-event execution,
download and whole-call timings. See the [CUDA benchmark protocol](cuda.md#timings-and-finite-benchmark)
and [measured comparison](cuda.md#measured-baseline). The CUDA matmul and reduction
inner loops remain sequential, with no tiled matmul or parallel reduction.
The CPU matmul benchmarks above are unchanged.

[Back to the README](../README.md)
