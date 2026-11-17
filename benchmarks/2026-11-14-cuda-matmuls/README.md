# CUDA matmuls: which take a tile, and views read in place

Card #95 re-measures, on a second GPU, two findings that #93 left open:
batches of small matmuls that `Default` leaves scalar although a tile is
faster, where the wider rule was not adopted because nine of the shapes it
changes were never timed; and 2D matmuls that read a transposed view, whose
tile in place no sweep had compared with copying the view first.

RTX 3060 Ti (driver 575.57.08, CUDA 12.9), Intel Core i7-12700, Linux 6.8, a
Release build with GCC 13.3, at `3ca1ea6`. Two passes, fixed beforehand;
each row timed while the program held the machine's quiet and GPU locks
exclusively (`passes.log`). GPU-event medians of 7 samples after one
warm-up, variant order rotating; every call alternates two input sets into
an output poisoned with NaN and must match the scalar stage bit for bit. The
two passes agree within 5.7% on every one of 2,090 plain times.

| File | Holds |
|---|---|
| `matmuls.cpp` | the program; its header lists the sets and variants |
| `run_passes.sh` | compiles it once and runs one pass per name |
| `pass{1,2}-plain.csv`, `pass{1,2}-transposed.csv`, `*.log`, `passes.log` | the passes |
| `tile_rule.py`, `tile-rule.txt` | tile rules scored against today's on this sweep and the RTX 5070's two |
| `transposed.py`, `transposed.txt` | the tile over a view in place against copying the view |
| `left-copy-pass{1,2}-*`, `left-copy-transposed.txt` | the transposed set after card #107 |

```sh
INTELLECT=../../build/release/intellect ./run_passes.sh pass1 pass2
python3 tile_rule.py pass1-plain.csv pass2-plain.csv \
  --rtx5070 ../2026-11-13-cuda-ragged-tiles/ragged-pass1.csv ../2026-11-13-cuda-ragged-tiles/ragged-pass2.csv \
  --rtx5070 ../2026-11-12-cuda-shared-tiles/shared-pass1.csv ../2026-11-12-cuda-shared-tiles/shared-pass2.csv
python3 transposed.py pass1-transposed.csv pass2-transposed.csv
```

## Which matmuls take a tile

The plain set is the 426 shapes of the two RTX 5070 sweeps, every tile now
timed, padded where it does not divide M or N. Today a matmul with M and N of
16 or more tiles from 2^24 products, the 64x64 tile from 32 of its 64x64
blocks. Against that rule (`tile-rule.txt`):

| Rule | RTX 3060 Ti: shapes changed, rule / today | RTX 5070 ragged sweep | RTX 5070 shared sweep |
|---|---|---|---|
| below 2^24, the 64x64 tile from 32 blocks (#93's wider rule) | 30, 0.36 to 0.93 | 14, 0.43 to 1.01 | 7, 0.33 to 0.49 |
| below 2^24, the 64x64 tile from 24 blocks | 41, 0.36 to 0.93 | 20, 0.43 to 1.02 | 9, 0.33 to 0.59 |
| the 64x64 tile from 24 blocks at any size (selected) | 47, 0.36 to 0.93 | 26, 0.43 to 1.02 | 9, 0.33 to 0.59 |
| the 64x64 tile from 16 blocks at any size | 96, 0.36 to 1.36 | 49, 0.43 to 1.89 | 22, 0.33 to 0.90 |

From 24 blocks the 64x64 tile won on every shape the selected rule changes,
on both GPUs, up to 1.02 of today's time at 4x90x33x150 on the RTX 5070. At
16 blocks it lost by up to 1.36 and 1.89 at 4x65x97x81. Twelve of the
shapes the selected rule changes have no 64x64 time on the RTX 5070, so for
them the rule rests on this GPU: 1x300x17x300, 2x300x17x300, 8x300x17x300,
12x32x32x128, 16x32x32x128, 8x65x97x81, 8x96x96x96, 16x96x96x96,
12x128x128x32, 16x128x128x32, 8x127x129x65 and 8x129x65x127.

## A transposed view: the tile in place against a copy

The transposed set times 2D `matmul(a, transpose(b))` (right) and
`matmul(transpose(a), b)` (left), with M of 16, 24, 31, 32 and 64, N of 16 to
1,024 and K of 256 to 16,384, as whole programs: the Baseline plan, which
copies the view (`copy_scalar`); that plan with its matmul on the tile the
recipe picks (`copy_tile`); and the Default plan, one stage tiling over the
view in place (`inplace_tile`), where Default tiles. In place against copying
the view and tiling the copy (`transposed.txt`):

| View | M and N | Shapes tiled in place | In place / copy and tile | Median |
|---|---|---:|---|---:|
| right | M or N of 16 to 31 | 21 | 0.60 to 1.00 | 0.82 |
| right | both 32 or more | 25 | 0.63 to 0.99 | 0.84 |
| left | M or N of 16 to 31 | 21 | 1.09 to 1.42 | 1.17 |
| left | both 32 or more | 25 | 1.08 to 1.42 | 1.18 |

A right view read in place is faster than its copy wherever `Default` reads
it, which settles card #95's question for outputs of 16 to 31 rows or
columns. A left view read in place is slower than its copy on every shape
here, those of 32 or more rows and columns included, which `Default` has
read in place since #93. That rests on this GPU alone; `Default` is
unchanged until another GPU times the same set.

## The 32x32 tile below 24 blocks

The schedule search of #93 found 256^3 faster than on the 16x16 tile `Default`
picks, in larger tiles (0.65 of its time on the RTX 5070). Where the selected
rule above still takes the 16x16 tile, at 2^24 products and fewer than 24
blocks, with M and N of 32 or more, `shared_tile(stage, 2)`, the 32x32 tile,
ran faster on every shape both GPUs timed (`tile-rule.txt`, last lines):

| GPU | Shapes | 32x32 / 16x16 | Median |
|---|---:|---|---:|
| RTX 3060 Ti | 16 | 0.56 to 0.81 | 0.62 |
| RTX 5070 (shared sweep) | 5 | 0.72 to 0.83 | 0.74 |

So `Default` takes the 32x32 tile there. A matmul that reads a view in place
keeps the 16x16 tile: no sweep has timed the 32x32 tile over a view. The
64x64 tile also beat the 16x16 one at 16 to 20 blocks on the RTX 3060 Ti
(0.57 to 0.78), but lost by up to 1.89 at 16 blocks on the RTX 5070, and the
128x128 tile, `shared128`, against the 64x64 tile picked from 24 blocks, ran
a median 1.08 of its time on the RTX 3060 Ti and faster only on outputs of
about 1,024 by 1,024 (0.80 to 0.93).

## The same sweep on the RTX 5070

Run on 2026-11-15 to check the rules above on the GPU they did not come
from: RTX 5070 (driver 595.99.02, NVRTC 12.8), Ryzen 7 7800X3D, Linux 7.0, a
Release build with GCC 15.2 at `3ca1ea6`. Two passes, fixed beforehand, the
same program and locks (`rtx5070-pass{1,2}-*.csv`, `*.log`, `passes.log`).

```sh
INTELLECT=../../build/release/intellect ./run_passes.sh rtx5070-pass1 rtx5070-pass2
python3 selected_rule.py rtx5070-pass1-plain.csv rtx5070-pass2-plain.csv
python3 transposed.py rtx5070-pass1-transposed.csv rtx5070-pass2-transposed.csv
```

Every tile is timed on all 426 plain shapes, so the twelve shapes listed
above now have a 64x64 time on this GPU. `selected_rule.py` scores the rule
`cuda_matmul` has after card #95 (the 64x64 tile from 24 blocks at any size,
the 32x32 tile below that where M and N are 32 or more) against the rule
before it (`rtx5070-selected-rule.txt`):

| | Shapes changed | Selected / before, geometric mean | Range |
|---|---:|---:|---|
| RTX 5070 | 63 | 0.635 | 0.33 to 1.12 |
| RTX 3060 Ti (`pass{1,2}-plain.csv`) | 63 | 0.570 | 0.36 to 0.93 |

On the RTX 5070 one shape is more than 3% slower: 8x65x97x81 at 1.12, where
the scalar stage takes 5.57 us, the 64x64 tile 6.23 us and the 32x32 tile
4.86 us. 4x90x33x150 is at 1.02 and 16x65x97x81 at 1.01.

The transposed rows agree with the RTX 3060 Ti (`rtx5070-transposed.txt`):
a right operand read in place took 0.54 to 1.00 of copying it and tiling the
copy, and a left operand read in place 1.08 to 1.71, median 1.17 where M and
N are 32 or more.

## After card #107: a left view copied, the 32x32 tile from 17 blocks

Card #107 makes `Default` copy a transposed left operand and tile the copy
where the size threshold tiles it, for M of 64 or less, N of 1,024 or less and
K of 16,384 or less. A first run of the transposed set after that change found
the copy slower than the old tile in place on 7 shapes, by up to 1.33 at
64x4096x64. The copy took the 32x32 tile there, which `cuda_matmul` picks from
M and N of 32 and has been timed only from 32 of its blocks (the plain set
above). Over the copy, the 32x32 tile lost to the 16x16 tile wherever it had 16
or fewer blocks, so the 32x32 tile now needs 17 or more
(`cuda_wide_tile_min_blocks`). No sweep has timed 17 to 31 blocks.

Rerun on 2026-11-17 on the RTX 3060 Ti (driver 575.57.08, CUDA 12.9), Intel
Core i7-12700, a Release build with GCC 13.3, with that rule. Two passes,
fixed beforehand, started after 90 s with no build, test or GPU job on the
machine; other processes kept at most 1.18 CPUs busy during a row
(`other_cpus`). The two passes agree within 1.3% on all 604 times. The
program now also times, where `Default` copies a left view, the plan it had
before (`inplace_tile`, the copy dropped and the 16x16 tile over the view in
place) beside `Default`'s (`default`), and on every shape with M and N of 32
or more, the copy on the 32x32 tile (`copy_wide`). Every variant matched the
scalar stage bit for bit.

```sh
INTELLECT=../../build/release/intellect SWEEP_ARGS='--set transposed' ./run_passes.sh left-copy-pass1 left-copy-pass2
python3 transposed.py left-copy-pass1-transposed.csv left-copy-pass2-transposed.csv > left-copy-transposed.txt
```

| Shapes | Count | Ratio | Range | Median |
|---|---:|---|---|---:|
| left, M or N of 16 to 31, copied by `Default` | 21 | `Default` / tile in place | 0.70 to 0.91 | 0.85 |
| left, M and N of 32 or more, copied by `Default` | 17 | `Default` / tile in place | 0.44 to 0.93 | 0.76 |
| both views, 16 or fewer 32x32 blocks | 36 | 32x32 / 16x16 over the copy | 1.05 to 1.47 | 1.38 |
| both views, 32 or more 32x32 blocks | 14 | 32x32 / 16x16 over the copy | 0.61 to 0.88 | 0.72 |

Every left shape `Default` now copies runs faster than its tile in place did.
The right view and the eight left shapes below the size threshold keep the
plans they had, and their ratios fall within 0.05 of the 2026-11-14 passes.

The same run on the RTX 5070, to be recorded beside these:

```sh
INTELLECT=../../build/release/intellect SWEEP_ARGS='--set transposed' ./run_passes.sh rtx5070-left-copy-pass1 rtx5070-left-copy-pass2
python3 transposed.py rtx5070-left-copy-pass1-transposed.csv rtx5070-left-copy-pass2-transposed.csv > rtx5070-left-copy-transposed.txt
```
