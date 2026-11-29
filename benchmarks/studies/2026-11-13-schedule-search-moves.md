# What the schedule search finds when it searches moves

Card #93, step 5: `search_schedule` searches loop transformations a move at
a time (`schedule_moves`, `docs/performance.md#schedule-search`) instead of
picking among a fixed list of 3 to 9 schedules per stage. This directory
records what it selects, where it finds nothing better than the requested
plan, where it runs out of budget, and where a plan several moves from the
requested one wins.

| File | Holds |
|---|---|
| `search_moves.cpp` | the program: one search per kernel, mode and budget |
| `run_passes.sh` | compiles it once and runs it twice on the CPU and twice on the GPU, the GPU runs under the machine's GPU lock, each after waiting until nothing else builds or tests |
| `cpu-run1.csv`, `cpu-run2.csv`, `cuda-run1.csv`, `cuda-run2.csv` | the runs |
| `passes.log` | each run's exit status, row count and load average |
| `analyze.py`, `analysis-cpu.txt`, `analysis-cuda.txt` | every search as a table row, and its output |

`intellect search_moves.cpp cpu|cuda` searches each kernel once under
`Baseline` and once under `Default` with the default budget of 10 s, cache
off, and again with 60 s where that search ran out of budget. A complete
search does the same with any larger budget, so no other search ran at 60 s.
`analyze.py cpu|cuda` prints every search of run 1 with run 2's selection
beside it; its output is `analysis-cpu.txt` and `analysis-cuda.txt`.

Ryzen 7 7800X3D, RTX 5070 (driver 595.99.02, CUDA 12.8), Linux, a Release
build with GCC 15.2.0 compiling C kernels and clang 21.1.8 compiling LLVM
kernels. Two runs, fixed beforehand, on a machine where nothing else built or
tested (`passes.log`). Times are the search's own: per run of the kernel, the
median of three rotated rounds in the search's last batch, in which the
requested and the selected plan were timed together.

The `moves` column says how far the selection is from the requested plan: 0
where the search kept it, 1 where each stage's schedule is the requested one
or a move of the first round (one move from the requested schedule or from
the scalar stage, so a seed or a single step), and 2+ where a stage's is
further away.

## What the searches found

No search rejected a plan: every plan the moves offered compiled, wrote every
element, repeated its bits, and matched the requested kernel bit for bit or
within the reordering bound of its mode.

| | CPU, 40 searches | CUDA, 26 searches |
|---|---:|---:|
| kept the requested plan | 6 | 3 |
| selected a plan one move away | 20 | 19 |
| selected a plan further away | 14 | 4 |
| ran out of the 10 s budget | 0 | 2 |
| run 2 selected the same plan | 35 | 20 |

**Plans more than one move away.** Each is a plan no builder writes.

- C and LLVM matmuls take lanes along a row and then lanes along a column,
  whose rows share each load of the right operand: 512x512x512 on one thread
  from scalar, 204.5 ms, to `unroll(0,32)+split(0,16)+unroll(0,2)`, 8.19 ms,
  on C, and to `unroll(0,16)+split(0,32)+unroll(0,2)`, 8.57 ms, on LLVM. The
  32 lanes `Default` picks take 9.81 and 9.90 ms.
- The batches `Default` leaves scalar because 8 does not divide N and K is
  below 32: C's 16x300x17x300 from 7.10 to 1.62 ms as
  `unroll(0,4)+split(0,75)+unroll(0,2)`, and LLVM's 32x12x12x12 from 0.0135 to
  0.0031 ms as `unroll(0,4)+split(0,3)+unroll(0,2)`.
- A convolution, 8x16x32x32 by 3x3 to 32 channels: on LLVM 8 lanes along the
  output channels and 4 along the columns, 2.11 ms from 15.34 scalar; on C,
  one thread, 4 by 2, 4.43 ms from 14.76; on CUDA 4 by 2, 0.0194 ms from
  0.0358.
- A CUDA maximum over rows of 1,024 terms as a tree of 64 threads,
  `group(1,32)+group(1,2)`: 0.00934 ms from 0.0954 scalar, in three rounds.
  The trees among the seeds have 32, 256 and 1024 threads.

**Plans one move from `Default`'s recipe.** These are findings for
`default_recipe`, whose rules this step leaves as they are:

| Kernel | `Default` picks | ms | The search selects | ms | Ratio |
|---|---|---:|---|---:|---:|
| C matmul 512^3, 1 thread | 32 lanes | 9.812 | and 2 lanes along a column | 8.220 | 0.84 |
| C matmul 512^3, 16 threads | 32 lanes | 1.259 | and 2 lanes along a column | 1.005 | 0.80 |
| LLVM matmul 512^3 | 32 lanes | 9.895 | and 2 lanes along a column | 9.410 | 0.95 |
| LLVM matmul 24^3 | 8 lanes | 0.000904 | and 4 lanes along a column | 0.000670 | 0.74 |
| LLVM matmul 256x256x2 | 4 lanes | 0.01896 | 32 lanes | 0.009327 | 0.49 |
| C matmul 256x256x2 | 4 lanes | 0.01969 | 8 lanes | 0.01832 | 0.93 |
| LLVM conv2d | 8 lanes along channels | 3.911 | and 4 along columns | 2.038 | 0.52 |
| C sum of 4,096 rows of 1,024 | 8 partials | 0.2681 | 32 partials (16 in run 2, 0.1717) | 0.1520 | 0.57 |
| LLVM sum of 4,096 rows of 1,024 | 8 partials | 0.3090 | 16 partials | 0.2459 | 0.80 |
| CUDA matmul 256^3 | 16x16 tile | 0.01739 | that tile with 8 lanes a tile apart along the rows | 0.01134 | 0.65 |
| CUDA matmul 1024^3 | 64x64 tile | 0.2308 | 80x80 tile, 5 lanes, padded | 0.2220 | 0.96 |
| CUDA `QK^T` 12x512x64x512 | 64x64 tile | 0.04406 | 128x128 tile, 8 lanes | 0.03795 | 0.86 |
| CUDA max of 4,096 rows of 1,024 | tree of 32 threads | 0.01053 | tree of 64 | 0.00926 | 0.88 |
| CUDA max of 65,536 rows of 64 | tree of 32 threads | 0.02754 | reduction tile, 64 outputs by 32 terms | 0.009286 | 0.34 |
| CUDA sum of 65,536 rows of 64 | tree of 32 threads | 0.01737 | reduction tile | 0.009231 | 0.53 |
| CUDA matmul 12x128x32x128 | scalar | 0.009222 | 32x32 tile, 2 lanes (64x64 in run 2, 0.005028) | 0.005009 | 0.54 |
| CUDA matmul 12x128x64x128 | scalar | 0.01531 | 64x64 tile | 0.005391 | 0.35 |

On the CUDA 256^3 matmul the `Baseline` search selected the 48x48 tile, 3
lanes padded, at 0.01128 ms: two plans within 1% of each other.

**Nothing better.** LLVM's 300x17x300 matmul stays scalar under both modes,
C's convolution keeps `Default`'s 8 lanes along the channels on one thread and
on 16, and on CUDA the 12x256x64x256 and 12x256x32x256 batches keep their
64x64 tiles and the convolution its output block. `Default` tiles the
12x256x32x256 batch, 2^24.6 products, so it is not one of the batches left
scalar.

**The budget.** Every search of a kernel of one or two stages ended on its
own, the longest in 6.8 s: the 512^3 matmuls from the scalar stage, which
runs 0.2 s a call. The loss of a two-layer perceptron (on CUDA 4 stages under
`Default` and 9 under `Baseline`; on the CPU 6 and 8) is the kernel here that
reaches the budget.
On CUDA its searches measured 93 and 80 plans in 10 s without finishing their
first round, and returned the fastest plan so far, 0.0290 against 0.0311 ms
under `Baseline` and 0.0131 against 0.0151 under `Default`. With 60 s they
ended on their own after 21 and 25 s and 211 plans each, at 0.0291 against
0.0313 and 0.0113 against 0.0150 ms. On C the `Default` search ended after
9.1 s in run 1 and ran out of budget in run 2, where the 60 s search took 8.0
s.

**What a greedy search misses.** The LLVM `Default` 512^3 search selected
`unroll(0,32)+split(0,16)+unroll(0,2)` at 9.41 ms, while the `Baseline` search
of the same matmul found `unroll(0,16)+split(0,32)+unroll(0,2)` at 8.57: from
`Default`'s 32 lanes the 16 lanes are a seed that did not stay in the beam of
2, so its second step was never measured.

**Between the runs.** Where both runs selected the same plan its time
differs by at most 7.1% on the CPU and 2.6% on CUDA. Run 2 selected another
plan in 11 searches: three near ties (the C sum's 16 or 32 partials, and two
CUDA batches whose tiles of 2, 4 and 8 lanes lie within 0.5%), and the eight
perceptron-loss searches, whose small stages have several plans within noise
of each other.
