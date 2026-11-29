# Embedding backward, before and after CPU and CUDA scatters (#41)

`embedding_bench.cpp` times the table gradient of
`sum(gather(table, ids) * scale)` for a `[V, D]` table and N ids, against a
direct loop that zeroes the gradient and adds each id's row. Every timed call
is checked bit for bit against that loop. Checked calls alternate two input
sets, and the output is poisoned before each one. Ids include a repeat and
three ids that name no row.

- Machine: Intel Core i7-12700 (20 logical CPUs), Ubuntu 24.04, Linux 6.8.
- Host build: GCC 13.3.0, Release, `INTELLECT_ENABLE_CUDA=OFF`.
- JIT: C with `/usr/bin/gcc` 13.3.0 (`-O2 -fno-fast-math -ffp-contract=off`),
  LLVM with `/usr/bin/clang` 18.1.3.
- Before: `b32525c` (release 0.3.0). After: this branch.
- Rounds: fixed at three processes per build, run in the order before, after,
  after, before, before, after (`runs.log`), with 7 samples each. Each sample
  is a batch of calls of about 20 ms. A row's process value is the median of
  its samples, and the table gives the median of the three process values.
- Load: nothing else was building or testing. In run 1, a Steam client used
  about 0.6 of a CPU (`runs.log`).

Run it with each build's CLI: `intellect embedding_bench.cpp --samples 7`
(`--set cuda` for the GPU rows below). The CPU section's files are
`before-*.csv`, `after-*.csv` and `runs.log`.

Milliseconds per `run_into` call. "all" is `set_cpu_threads(0)`, 20 threads.
Baseline and Default plans time the same, so only Baseline is shown; the CSVs
have both.

| Table [V, D], N ids | Backend | Before, 1 thread | Before, all | After, 1 thread | After, all | Direct loop | After / direct |
|---|---|---:|---:|---:|---:|---:|---:|
| 2000x64, 256 | C | 15.26 | 1.611 | 0.0211 | 0.0228 | 0.0084 | 2.5x |
| 2000x64, 256 | LLVM | 15.40 | 15.22 | 0.0102 | 0.0101 | 0.0084 | 1.2x |
| 8000x64, 256 | C | 61.41 | 6.217 | 0.0531 | 0.0539 | 0.0407 | 1.3x |
| 8000x64, 256 | LLVM | 61.19 | 61.03 | 0.0457 | 0.0447 | 0.0407 | 1.1x |
| 8000x64, 1024 | C | 224.1 | 23.78 | 0.0880 | 0.0975 | 0.0500 | 1.8x |
| 8000x64, 1024 | LLVM | 247.8 | 246.3 | 0.0635 | 0.0620 | 0.0500 | 1.3x |

The ratio column uses one thread. LLVM kernels run on the calling thread, so
their "all" column matches one thread. An axis-0 scatter has one slice, so
after the change C also runs it on one thread.

## CUDA (`--set cuda`)

The same gradient on an NVIDIA GeForce RTX 3060 Ti (driver 575.57.08, CUDA
12.9 NVRTC), with the 50257x768 GPT-2 shape added.

- **Builds:** before is `80a25ff`, which is `main` at `d539ec6` plus the CPU
  half of #41 and so has today's CUDA path. After is the CUDA scatter as
  merged here: warps over row chunks of at most 512 columns. Both are Release
  builds with `INTELLECT_ENABLE_CUDA=ON`.
- **Rounds:** three processes per build, in the order before, after, after,
  before, before, after (`cuda-runs.log`), with 7 samples each.
- **Sample:** one `run_batched_into` batch of about 20 ms, divided by its
  calls. Its GPU-event time covers both of the gradient's launches: the
  `upstream * scale` product, and the scatter.
- **Check:** the output of each batch is compared bit for bit with the host
  direct loop.
- **Load:** nothing else was building, testing or using the GPU.

The table gives the median of the three process medians. Baseline and Default
time the same.

| Table [V, D], N ids | Before | After | Speedup | CPU direct loop, 1 thread |
|---|---:|---:|---:|---:|
| 2000x64, 256 | 0.0729 ms | 0.0056 ms | 13x | 0.0081 ms |
| 8000x64, 256 | 0.2658 ms | 0.0083 ms | 32x | 0.0411 ms |
| 8000x64, 1024 | 1.057 ms | 0.0298 ms | 35x | 0.0499 ms |
| 50257x768, 1024 | 118.3 ms | 0.419 ms | 282x | 11.06 ms |

## CUDA sweep (`scatter_sweep.cpp`)

The sweep times `scatter_add(expand(0), ids, values, 0)` into a table of 2^20
elements shaped `[rows, width]`, for widths 1 to 262144 and 16, 64, 256 and
1024 ids, on the same GPU and the after build. It uses the reviewer's ids,
`(i * 7919) % max(1, rows / 3)`, which repeat heavily on narrow tables: at 4
rows every id names row 0. Two more shapes are a 1-D table of 1,000,000 with
64 ids and `[4, 65536]` with 16 ids.

Each shape runs the scatter stage forced to `Scalar`, the per-element kernel
on `main` that this PR does not change, and forced to `CudaScatter`, and also
records which schedule the planner selects. Samples alternate the two
variants. Each sample is a batch of about 20 ms whose output is poisoned and
compared bit for bit with a host loop. There are three processes
(`sweep-*.csv`, `sweep-runs.log`) of 7 samples each.

`sweep-summary.md` has every row. Among the shapes that select
`cuda_scatter`, the slowest process ratio against the scalar stage is 0.761,
at rows of 8 with 16 ids. The shapes the planner leaves scalar are rows of 1,
and rows of 2 to 7 with width x ids below 256; there the warps would be up to
5.6x slower. The reviewer's worst case, 4 rows of 262144 with all 1024 ids
naming row 0, takes 2.56 ms against 10.1 ms for the scalar stage. Before row
chunks it took 396 ms on the RTX 5070.
