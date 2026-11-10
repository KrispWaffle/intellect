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
12.9 NVRTC), with the 50257x768 GPT-2 shape added. Before is `80a25ff`, which
is `main` at `d539ec6` plus the CPU half of #41 and so has today's CUDA path.
After is the per-row-warp CUDA scatter. Both are Release builds with
`INTELLECT_ENABLE_CUDA=ON`. There are three processes per build, in the order
before, after, after, before, before, after (`cuda-runs.log`), with 7 samples
each.

A sample is one `run_batched_into` batch of about 20 ms, divided by its
calls. Its GPU-event time covers both of the gradient's launches: the
`upstream * scale` product, and the scatter. The output of each batch is
checked bit for bit against the host direct loop, so before, after and the
CPU agree. Nothing else was building, testing or using the GPU. The table
gives the median of the three process medians. Baseline and Default time the
same.

| Table [V, D], N ids | Before | After | Speedup | CPU direct loop, 1 thread |
|---|---:|---:|---:|---:|
| 2000x64, 256 | 0.0729 ms | 0.0054 ms | 13x | 0.0080 ms |
| 8000x64, 256 | 0.2658 ms | 0.0087 ms | 31x | 0.0409 ms |
| 8000x64, 1024 | 1.057 ms | 0.0349 ms | 30x | 0.0480 ms |
| 50257x768, 1024 | 117.7 ms | 0.446 ms | 264x | 11.27 ms |

At 50257x768, per-stage timing puts the scatter at 0.43 ms with 1024 ids and
0.36 ms with one id. That is about the time today's per-element kernel takes
to write the table, so the coalesced row copy bounds it.
