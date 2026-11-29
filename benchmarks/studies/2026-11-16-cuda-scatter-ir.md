# CUDA scatter: kernels the IR could describe, against the ballot kernel

Card #96 asked whether the CUDA scatter (`ScheduleKind::CudaScatter`) can come
from its linearized stage instead of `scatter_stage` in
`src/backends/cuda/render.cpp`. This sweep answers no. The kernel is fast
because of its warp vote: `__ballot_sync` over 32 ids, then a loop over the
set bits. The IR has no instruction for a vote, and none for a branch on a
value. Each kernel without the vote takes 12 to 71 times the ballot kernel's
time on its worst shape. With the fastest of them picked for each shape, 9 of
the 29 shapes that the selection rule gives the ballot kernel still take more
than twice its time, and the worst takes 8.3 times.

`scatter_kernels.cpp` holds each candidate as CUDA source, because the
compiler can emit only the first. Its header describes them:

| Kernel | Needs from the IR |
|---|---|
| `ballot` | a warp vote and a loop over its set bits, which only this stage would use |
| `lanes select` | nothing new: the ballot kernel's lanes, each comparing every id and selecting |
| `walk L` | nothing new: the CPU scatter's walk over id positions, one thread per column of `L` rows. The verifier's slice rule would need to accept a column |
| `fill+walk` | no new instruction, but a stage of two launches |
| `lanes if`, `walkif L`, `fill+walkif` | a conditional region |
| `lanes shared-if` | a conditional region, with the compares dealt through `DEFINE_SHARED` and `BARRIER` |

RTX 5070 (driver 595.99.02, CUDA 12.8 NVRTC with default options), AMD Ryzen
7 7800X3D, Linux 7.0, GCC 15.2 for the host program, at `fee5c53`. Two passes,
fixed beforehand; each held the machine's quiet and GPU locks (`passes.log`).
A row is the median of 7 samples, variant order rotating, GPU-event time per
call. A sample poisons the output with NaN, runs a batch of about 20 ms and
compares the output bit for bit with a host loop. A kernel that returns at
once, or one that adds no value, fails that comparison (checked by editing
the ballot kernel both ways). The passes agree within 1.0% on every row.

Tables are `scatter_add(expand(0), ids, values, 0)` into `[rows, width]`: the
embedding gradients with random ids, a repeat, a -0 that names row 0 and ids
that name no row (one past the last row, -1, 0.5 and NaN), and 2^20-element
tables with the ids of
`../2026-11-10-embedding-backward/scatter_sweep.cpp`. `lanes select` is not
run on the largest table with 1024 ids, where it would load 39.5e9 values a
call.

| File | Holds |
|---|---|
| `scatter_kernels.cpp` | the program |
| `run_passes.sh` | compiles it once and runs one pass per name under the locks |
| `pass1.csv`, `pass2.csv`, `passes.log` | the passes |
| `analyze.py`, `analysis.txt` | each kernel's time over the ballot kernel's, every shape |

```sh
./run_passes.sh pass1 pass2
python3 analyze.py pass1.csv pass2.csv > analysis.txt
```

## Result

Over the 29 shapes the selection rule gives the ballot kernel, the fastest
kernel of each group takes this multiple of the ballot kernel's time:

| Kernels | Median | Range | More than 3% slower | More than 2x slower |
|---|---:|---|---:|---:|
| IR instructions, one launch | 1.17 | 0.29 to 12.02 | 18 | 9 |
| and a stage of two launches | 1.17 | 0.25 to 12.02 | 18 | 9 |
| and a conditional region | 1.11 | 0.12 to 8.27 | 15 | 9 |

The nine shapes that lose by more than 2x are mid-size tables with 256 or
1024 ids. Some of them, and three other shapes, with the ballot kernel's time
in microseconds and then each family's best time over it:

| Table, ids | `ballot` | `lanes select` | `walk` | `fill+walk` | `lanes if` | `lanes shared-if` | `walkif` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50257x768, 1024 | 268.9 | not run | 1.17 | 2.18 | 10.71 | 10.47 | 1.20 |
| 8000x64, 1024 | 14.0 | 26.19 | 4.19 | 11.17 | 26.19 | 20.89 | 4.60 |
| 8000x64, 256 | 3.3 | 27.90 | 4.88 | 12.32 | 27.90 | 22.32 | 5.31 |
| 32768x32, 1024 | 42.7 | 23.30 | 1.43 | 3.68 | 23.32 | 16.13 | 1.54 |
| 4096x256, 1024 | 10.3 | 55.82 | 6.37 | 15.36 | 55.85 | 53.70 | 6.62 |
| 1024x1024, 1024 | 8.3 | 71.21 | 9.03 | 18.56 | 8.45 | 8.27 | 9.60 |
| 256x4096, 1024 | 9.7 | 60.84 | 12.02 | 15.55 | 7.22 | 7.04 | 13.68 |
| 1024x1024, 256 | 4.3 | 34.76 | 4.82 | 9.91 | 4.44 | 4.29 | 5.09 |
| 4x262144, 1024 | 1706.2 | 1.00 | 1.04 | 1.04 | 1.00 | 1.00 | 1.04 |

`analysis.txt` has every shape.

## Why each one loses

- **`lanes select` and `lanes if`.** Each lane compares every id, where a
  lane of the ballot kernel compares one id in 32. `lanes select` also loads
  a value for every column at every position, because the IR's `WHERE`
  selects between two computed values.
- **`lanes shared-if`.** The lanes share the compares, but each lane then
  tests 32 flags where the ballot kernel tests one mask.
- **`walk` and `fill+walk`.** A thread visits the id positions in order, and
  every position costs it a load of the id, a load of the element and a
  store. In `walk 64` that takes 64 to 81 ns a position at 256 and 1024 ids
  on the 1024x1024 and 4096x256 tables, so 1024 ids take 65 to 75 us where
  the ballot kernel takes 8 to 10 us for the whole call. The time follows the
  id count, not the table. `fill+walk` takes 154 and 158 us on those two
  tables with 1024 ids. A branch does not help (`walkif`): the thread still
  visits every position.

A conditional region alone therefore does not replace the vote. Emitting the
ballot kernel from IR takes a vote instruction, a loop over the vote's set
bits, and a verifier rule for each, all used by this one stage. Card #96
ruled that out beforehand, so `scatter_stage` stays.

## A lead: narrow rows

On rows of 2, 4 and 8 elements the walk beats the ballot kernel, which
spends a warp on each row:

| Table, ids | `ballot`, us | `walk` | `fill+walk` |
|---|---:|---:|---:|
| 524288x2, 256 | 105.2 | 0.60 | 0.39 |
| 262144x4, 256 | 53.5 | 0.63 | 0.78 |
| 131072x8, 256 | 27.6 | 0.77 | 1.52 |
| 524288x2, 1024 | 608.6 | 0.29 | 0.25 |
| 262144x4, 1024 | 306.5 | 0.31 | 0.50 |
| 131072x8, 1024 | 155.5 | 0.42 | 1.00 |

The selection rule gives all six shapes to the ballot kernel. Neither walk
can be emitted today: `walk` needs the verifier's slice rule to accept a
column, and `fill+walk` needs a stage of two launches. Card #121 tracks it.
