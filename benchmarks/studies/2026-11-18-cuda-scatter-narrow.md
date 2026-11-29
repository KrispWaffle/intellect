# CUDA scatters on narrow rows: the walk against the ballot kernel and the scalar stage

Card #121 asked whether a CUDA scatter on narrow rows should walk the id
positions, as the CPU scatter does, instead of running the ballot kernel
(`CudaScatter`) or the scalar stage. #96's sweep saw a hand-written walk beat
the ballot kernel on rows of 2 to 8 on an RTX 5070, but never timed the scalar
stage, which main keeps for rows of 1 and for rows of 2 to 7 with width x ids
below 256.

`narrow_sweep.cpp` times `scatter_add(expand(0), ids, values, 0)` into
`[rows, width]` tables with the scatter stage forced to each kernel the
compiler emits: `scalar`, `cuda_scatter` (the ballot kernel) and `cuda_walk`
(this card's walk, from its linearized stage), and records the kind `Default`
selects. The ids are those of
`../2026-11-10-embedding-backward/scatter_sweep.cpp`,
`(i * 7919) % max(1, rows / 3)`.

RTX 3060 Ti (driver 575.57.08, CUDA 12.9 NVRTC with the library's options),
Intel Core i7-12700, Linux 6.8, GCC 13.3 for the host program, release build
at `56cc20a`. Two passes, fixed beforehand.

Each kernel is compiled with `CudaJitKernel`. A sample is one
`run_batched_into` batch of about 20 ms, timed between two GPU events. The
runtime's test hook fills the kernel's device output with `0xde` bytes before
each batch, the host buffer it downloads into holds NaN, and the batch's output
must equal a host loop bit for bit; a walk with
its add made a multiply fails that check (`reject.log`). Kernels take
turns in a rotating order, and a row is the median of 7 samples in ms per
call. `run_passes.sh` compiles the program once, runs the rejection check, and
runs each pass once the machine has had no compiler, CMake, CTest or NVCC
process, no GPU compute process and a 1-minute load below 2.5 for three checks
30 s apart, holding `/tmp/intellect-quiet.lock` and `/tmp/intellect-gpu.lock`.

| File | Holds |
|---|---|
| `narrow_sweep.cpp` | the program |
| `run_passes.sh` | compiles it once and runs one pass per name |
| `pass1.csv`, `pass2.csv`, `passes.log` | the passes and the load around each |
| `compile.log`, `reject.log` | the compile and the rejection check |
| `analyze.py`, `analysis.txt` | every shape, against main's rule |

Rerun it from a release build of main at `31d045b`, where it still compiles
and its rejection check fails as `reject.log` records, because #161 makes
`cuda_walk_columns` return the walk's columns instead of an optional and
renders the sum inside the select that `sum_in_select` rewrites.

```sh
git checkout --detach 31d045b
cmake --preset release -DBUILD_TESTING=OFF -DINTELLECT_ENABLE_CUDA=ON
cmake --build --preset release --parallel --target intellect
cd benchmarks/2026-11-18-cuda-scatter-narrow
INTELLECT=../../build/release/intellect ./run_passes.sh pass1 pass2
python3 analyze.py pass1.csv pass2.csv > analysis.txt
```

## Result

The passes agree within 12.1% on every row, and 695 of 720 within 5%
(`analysis.txt` takes the slower of the two). `Default` takes `cuda_walk` on
91 of the 180 shapes, and each runs in 0.02 to 0.67 of the time of the kernel
main's rule picks, median 0.30. None of them is slower. Some of them, with
times in microseconds:

| Table, ids | Main's kernel | `scalar` | `cuda_scatter` | `cuda_walk` |
|---|---|---:|---:|---:|
| 131072x1, 16 | scalar | 6.2 | 27.6 | 4.0 |
| 200000x1, 256 | scalar | 105.4 | 82.9 | 33.3 |
| 4194304x1, 1024 | scalar | 8513.5 | 12339.2 | 194.5 |
| 131072x2, 256 | cuda_scatter | 135.4 | 55.8 | 31.4 |
| 393216x2, 256 | cuda_scatter | 399.5 | 157.8 | 42.0 |
| 2097152x2, 1024 | cuda_scatter | 8515.6 | 6183.6 | 185.5 |
| 300000x3, 256 | cuda_scatter | 445.8 | 122.9 | 52.2 |
| 131072x4, 256 | cuda_scatter | 268.9 | 55.8 | 37.7 |
| 262144x6, 256 | cuda_scatter | 803.1 | 111.4 | 74.3 |
| 524288x8, 1024 | cuda_scatter | 8516.0 | 1553.0 | 360.9 |

**The rule.** Rows of at most 8 elements; at least 131,072 rows for rows of
up to 4, 262,144 for 5 or 6 and 524,288 for 7 or 8; at most 2^22 elements; 16
to 1,024 ids; and a row count with a divisor that gives the walk at least
3,072 threads, the fewest timed winning for every id count (`[131072, 3]`).
`[135061, 1]`, 131 x 1031 rows, gets 1,031 threads: that walk took 1.07 of the
scalar stage's time with 16 ids, though 0.53 with 256.
The row bounds are the smallest timed row counts at which the
walk ran under 0.9 of main's kernel for every id count. One step shorter, it
took 0.95 of the scalar stage at 65,536 rows of 1 with 16 ids, 1.05 of the
ballot kernel at 65,536 rows of 2 with 256 ids, 1.15 at 131,072 rows of 6 and
0.91 at 262,144 rows of 8. Widths 5 and 7 were not timed and take the next
timed width's bound.

**Left on main's kernel.** `analysis.txt` lists 45 shapes outside the rule
where the walk ran under 0.9 of main's kernel: shorter tables at some id
counts, 8 and 2048 ids, and tables of 2^23 elements. The rule stays inside
what was timed winning for every id count. Where it loses, it loses on short
tables: 3.1 times the ballot kernel on `[32768, 16]` with 256 ids, and 4.9
times the scalar stage on `[131071, 1]`, a prime row count with one thread
per column, which the thread bound keeps on main's kernel.

**What the walk leaves.** `walk_sum_in_select` is the compiler's walk with
its sum moved inside the select, `match ? __fadd_rn(element, value) :
element`, where `nvcc` loads the value only on a match. On the shapes the
walk takes, it took 0.50 to 1.08 of the walk's time: a median of 0.75 on rows
of 8, 0.78 on rows of 6 and 1.01 on rows of 1. The renderer writes the sum as
its own statement, as it does every IR value, so the compiler's walk loads
the value at every position. Rendering a select's single-use operands inside
it would change every C and CUDA kernel with a `WHERE`, so it is left out.

**On the RTX 5070.** The same commands rerun the passes there; #121 records
the result.

## Before building: the go/no-go sweep

`gonogo/` holds the measurement that decided to build the walk, run before any
compiler change against `main` at `9c50844`. `narrow_gonogo.cpp` takes the
scalar and ballot kernels from `generate_cuda` with the schedule forced and
times them against hand-written walks, all as CUDA source compiled with the
library's NVRTC options and launched through the driver, each batch poisoned
with NaN and compared bit for bit with a host loop (`--reject` makes a walk
that adds nothing, which fails). Its walks:

| Kernel | Each thread |
|---|---|
| `walk L` | #96's walk: one column of L contiguous rows |
| `stride L` | one column of the rows r, r + G, ..., L of them, so a warp's copy is coalesced; a position whose id names another thread's row rewrites the row of its own nearest below the id's |
| `stride0 L` | `stride L`, but such a position rewrites the thread's first row, the arrangement the compiler emits |
| `fill+walk` | two launches: one thread per element fills, then one thread per column walks all rows |

Built against the `main` reference library:

```sh
g++ -O2 -std=c++20 -DINTELLECT_ENABLE_CUDA=1 -DINTELLECT_ENABLE_NERVE=1 -I<main>/src \
  -I/usr/local/cuda/include narrow_gonogo.cpp <main>/build/release/libintellect_core.a \
  -L/usr/local/cuda/lib64 -lnvrtc -lcuda -ldl -lpthread -o narrow_gonogo
./run_passes.sh pass1
python3 summary.py pass1.csv
```

One pass ran in a quiet window (`passes.log`); a second was stopped once the
first had decided the question, so these rows have no pass-to-pass check. On
2^16 to 2^22-element tables of rows of 1 to 16 with 16 to 1024 ids, a
`stride0` walk with about 4,096 threads took 0.02 to 0.59 of today's kernel
(median 0.24) on the 36 shapes the rule now takes, and lost on short tables
with many ids, up to 7.6 times on `[4096, 16]` with 1024 ids. These are
hand-written kernels in which `nvcc` loads the value only on a match; the
compiler's walk loads it at every position (see the result above). Over the 36 shapes the
rule now takes, `fill+walk` took 1.05 to 2.33 times the `stride0` walk
(median 1.40), so the walk ships alone and a stage of two launches is not
needed; `walk L` took a median 2.56 times it.
