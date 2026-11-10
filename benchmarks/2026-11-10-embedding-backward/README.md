# Embedding backward, before and after CPU scatters (#41)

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

Run it with each build's CLI: `intellect embedding_bench.cpp --samples 7`.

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
