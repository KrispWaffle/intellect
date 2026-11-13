# The CUDA reduction tile: handwritten kernel against transformations

Measured for #93 before `ScheduleKind::CudaReduction`, the handwritten 32x32
reduction tile, was deleted: does the same tile written as loop
transformations (`reduction_tile(stage)`: `Local`, `Share` and, where the
block does not divide the output count, `Pad`) match it? RTX 5070, CUDA 12.8,
Release, at `c36660b`, the last commit with both, kept as the branch
`bench/2026-11-13-cuda-reduction-tile`. GPU-event medians of 7
samples after one warm-up, variant order rotating, two passes with the rounds
fixed beforehand. Every call reads the other of two input sets than the call
before and starts from an output of NaN. Every variant but a tree of a sum or
mean must match the 256-thread scalar stage bit for bit; such a tree must
repeat its own result bit for bit and stay within `2 n u sum|x|` (u = 2^-24)
of it.

| File | Holds |
|---|---|
| `reduction_tile.cpp` | the program: 119 reductions over trailing axes, 10 variants each |
| `probe.csv` | `--set probe`: ten shapes, to pick the recipe's block and chunk before the passes |
| `tile-pass1.csv`, `tile-pass2.csv` | the two passes |
| `passes.log` | each pass's exit status, row count and load average |
| `analyze.py`, `analysis.txt` | the tables, and their output |

`run_passes.sh` compiles the program once and runs it for both passes under
the machine's GPU lock, after waiting until nothing else builds or tests. The
program needs the handwritten tile, so it compiles only at `c36660b`.

The variants: `scalar256` (what `Baseline` plans), `local32` (the scalar
stage in 32-thread blocks, where 32 divides the output count), `tile32` (the
handwritten tile: 256 threads load 32 outputs by 32 terms, and 32 of them add),
`r<N>x<S>` (`reduction_tile(stage, N, S)`: N outputs to a block, a thread
each, and chunks of S terms) and `tree` (what `Default` plans from 32 terms).
The recipe is `r64x32`, `reduction_tile`'s default.

The shapes: the sums docs/performance.md cited for the tile; the
trailing-axis sums of `benchmarks/2026-11-12-cuda-strict-sums`, its
one-output sums and its sums below 32 terms; 32 and 64 terms at 1,024 to
262,144 outputs; 33, 63, 65, 100 and 256 terms; output counts that 32 and 64
do not divide; rank-3 inputs over the last axis and the last two; and mean,
min and max. Eight shapes appear in two groups.

## What they showed

The two passes agree within 5.3%; the largest gaps are between variants at
the cost of one launch, 1.2 microseconds. Ratios are the recipe's time over
the handwritten tile's.

| Shapes | Count | Median | Range | More than 3% slower |
|---|---:|---:|---|---:|
| all | 119 | 0.92 | 0.46 to 1.55 | 18 |
| where the handwritten tile is the fastest of `scalar256`, `local32`, `tile32` and `tree` | 42 | 0.64 | 0.49 to 1.05 | 2 |
| sum | 93 | 0.96 | 0.46 to 1.55 | 16 |
| mean | 10 | 0.70 | 0.61 to 1.19 | 2 |
| min | 8 | 0.54 | 0.49 to 0.99 | 0 |
| max | 8 | 0.54 | 0.49 to 0.99 | 0 |
| output count 64 does not divide | 34 | 1.00 | 0.56 to 1.55 | 12 |

- Where the handwritten tile leads today, the recipe takes 0.49 to 0.97 of
  its time on 40 of 42 shapes. The other two are 8,192 sums of 64 terms, 2.29
  against 2.20 microseconds (4% slower), and one sum of 64 terms, 1.27
  against 1.21 (5%), where every variant costs one launch and lies within 5%
  of the others.
- The recipe is slower where few blocks run and the time is a chunk's
  latency: a thread of the recipe copies 32 elements a chunk, a thread of the
  handwritten tile 4. One-output sums of 256 or more terms run 17% to 19%
  slower (2,933 against 2,471 microseconds at 262,144 terms, where a tree
  takes 2.16), and 4,096 sums of 64 to 100 terms 6% to 15% slower.
- A padded block costs most on few outputs: 1,000 and 4,097 sums of 64 terms
  run 35% and 32% slower, 257 sums of 513 terms 55%; 65,537 sums of 64 terms
  take 0.69 of the handwritten tile's time, against 0.64 at 65,536. A tree is
  the fastest variant on each of the slower three.
- Of the blocks and chunks tried, 64 by 32 has the lowest median where the
  handwritten tile leads and the fewest shapes more than 3% slower than it
  overall, 18; chunks of 64 steps have the lowest median overall, 0.91, with
  35 such shapes.
- The recipe is more than 3% faster than the tree `Default` plans on 50 of
  the 93 shapes where it plans one: from 4,096 outputs at 32 terms and 8,192
  at 64, and for min and max, 7.87 against 25.25 microseconds at 65,536
  maxima of 64 terms. No mode selects the recipe.
