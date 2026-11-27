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
| `card146.sh`, `card146.py`, `programs.cpp`, `programs.csv`, `<gpu>-146-*` | card #146's sweep and its analysis (the last section) |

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
(`cuda_wide_tile_min_blocks`). No sweep had timed 17 to 31 blocks then; card
#146 did ("The 32x32 tile from 17 blocks" below).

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

The RTX 5070 rerun of 2026-11-17 was not recorded then; card #146 reran the
same set on both GPUs (`<gpu>-146-transposed-pass{1,2}-*`,
`<gpu>-146-transposed.txt`), as the next section describes.

## Card #146: views and tiles under and beyond the size threshold

Card #107 left three things untimed: a tile for the left views under the size
threshold, whose copy the threshold leaves scalar; left views with M > 64,
N > 1,024 or K > 16,384, batched left views and matmuls with both operands
transposed; and the 32x32 tile at 17 to 31 of its blocks. Card #146 adds five
sets to `matmuls.cpp`, times them on both GPUs, and scores rules for
`cuda_matmul` against main's `Default` with `card146.py`.

| Set | Rows | Holds |
|---|---:|---|
| `below` | 660 | stored matmuls under the size threshold (2D and batched, powers of two and ragged), and 2D left and right views |
| `beyond` | 146 | 2D left views past #107's extents, batched left views (attention's backward shapes), both operands transposed |
| `wide` | 251 | stored matmuls where `Default` takes the 32x32 tile: 17 to 96 of its blocks |
| `wideviews` | 152 | 2D and batched right views and attention's QK^T and PV over head views, where the 32x32 tile would read them in place |
| `aligned` | 24 | skinny stored matmuls under the size threshold, M or N of 512 or more |

A view row times whole programs: `copy_scalar` (Baseline: copy the views,
scalar matmul), `copyR` (that plan on the R x R tile), `inplaceR` (the copies
dropped, the views tiled in place), `lcopyR` (both operands views: only the
left copied), and `default`. A plain row times the scalar stage and each tile.
Every checked call must match the host's matmul bit for bit, with the device
output poisoned by the runtime's test hook and two input sets alternating, and
`--self-test` shows that a good variant matches on every checked call and that
a variant bound to the wrong input set and one with a doubled output mismatch
on every one (`<gpu>-146-selftest.log`; the RTX 5070's predates the per-variant
counts and checks the total). `--plans` prints each
row's `Default` schedule without running it, and `card146.py --check-plans`
shows that its mirror of `cuda_matmul` gives exactly that plan on all 1,233
rows, for main and for each rule, so a rule's score is the time of the plan the
rule's build compiles. `card146-inventory.txt`, which `./card146.sh GPU
inventory` writes from `--list`, holds every part's rows; `card146.py` stops
when a part's pass timed other rows, and when a `--plans` dump lists other
rows.

```sh
export INTELLECT=../../build/release/intellect
./card146.sh rtx3060ti selftest
for pass in pass1 pass2; do
  for part in below1 below2 below3 beyond wide1 wide2 wideviews aligned transposed; do
    ./card146.sh rtx3060ti $part $pass      # each part runs alone, 1 to 7 minutes
  done
done
python3 card146.py rtx3060ti > rtx3060ti-146.txt
```

RTX 3060 Ti (driver 575.57.08, CUDA 12.9), Intel Core i7-12700, a Release
build with GCC 13.3, and RTX 5070 (driver 595.99.02), Ryzen 7 7800X3D, at
`bf565a6c` (`wideviews` and `aligned` at `e15045f2`, the same library), two
passes each, fixed beforehand; each row timed under the program's exclusive
quiet and GPU locks. Over the 7,834 times of each GPU, the two passes differ by
a median of 0.04% (RTX 5070: 0.22%), and `card146.py` counts a rule's change a
win only where it beats main by more than its shape's spread. Other processes
kept a median of 1.03 CPUs busy during a row on the RTX 3060 Ti machine (0.04
on the RTX 5070's).

### Which programs read these views

`programs.cpp` plans the loss and every gradient of the example models on CUDA
and lists their matmul stages (`programs.csv`). mnist and the transformer
example copy every transpose before its matmul: mnist's flatten is shared with
the forward pass, so `x^T` in `dW1 = x^T dY` is no view, and the transformer's
transposes are of fused producers (layernorm, relu, softmax), which the copy
computes. An MLP whose input is a 2D array does read `dW1 = x^T dY` in place:
M = 784, K = the batch, N = 128, on the 64x64 tile. No example reads a batched
left view or two transposed operands in place.

### Rules

Each rule's ratio is the rule's `Default` over main's on the shapes it changes,
the mean of two passes (`<gpu>-146.txt`, "rule rule1" and so on):

| Rule | Shapes changed | RTX 3060 Ti | RTX 5070 |
|---|---:|---|---|
| 1. A stored 2D matmul under the size threshold tiles where 16 divides M, N and K, K is 128 or more and M x N is 16,384 or more | 38 | 0.39 to 0.87, median 0.66 | 0.62 to 0.90, median 0.77 |
| 2. A 2D left view is copied and the copy tiled where the copy tiles (from the size threshold, or under it where 16 divides M, N and K, M is 32 or more and K 1,024 or more) and either M is 64 or less with M x K of 2^21 or less, or M is larger, K is 1,024 or more and N is M or more | 55 | 0.49 to 0.97, median 0.87 | 0.47 to 0.98, median 0.85 |
| 3. The 32x32 tile also reads a left view in place, after rules 1 and 2 | 32 | 0.58 to 0.90, median 0.71 | 0.71 to 0.94, median 0.79 |
| 4. Under the size threshold, a batched matmul with M and N of 32 or more tiles its views in place where the right operand is among them | 40 | 0.44 to 0.83, median 0.70 | 0.43 to 0.86, median 0.66 |
| All four | 165 | 0.38 to 0.97, median 0.75 | 0.42 to 0.98, median 0.79 |

Every changed shape is faster by more than its spread on both GPUs, for each
rule on top of the ones before it, and for rules 1, 2 and 4 alone. Rule 3
alone would also take the 32x32 tile over the left view of 32x32768x1024,
1.01 on the RTX 5070, which rule 2 copies first. `<gpu>-146.txt` scores each
rule alone ("rule rule1" to "rule rule4") and together ("rules12", "rules"
for rules 1 to 3, "rules4" for all four). Rule 2's bound on the copy leaves M of 64 with K of
65,536 in place: there the copy gained 1 to 2.5% on the RTX 3060 Ti, within
the spread of a direct comparison of the two `Default`s (0.987 against a
spread of 0.020 at 64x65536x16), though 11% on the RTX 5070. Below the size
threshold, rule 2 tiles only a copy that view selection made for it; a left
transpose stored because two matmuls share it, or because it transposes an
expression, keeps main's scalar matmul (a stored matmul of those shapes ran
up to 1.02 times the scalar stage's time on the RTX 5070).

How the rules were narrowed, on these passes:

- Rule 1 without the M x N bound and over views read in place (`aligned`)
  changes 174 shapes: 0.37 to 0.86 of main's time on the RTX 3060 Ti, but on
  the RTX 5070 stored matmuls of fewer than 64 tile blocks run up to 1.02 times
  main's time, and left views with M of 16 read in place up to 1.21. The scalar
  stage is close to the 16x16 tile there on the RTX 5070. Where 16 does not
  divide M, N or K the tile is slower than the scalar stage on 34 of the 61
  ragged shapes of `below` on the RTX 3060 Ti (up to 1.66 at 4x33x1000x65) and
  36 on the RTX 5070 (up to 1.30 at 17x2049x17).
- Rule 2 with #107's extents removed and nothing else (`left_extents_any`)
  loses up to 1.49 where M is larger than N and 64, as at 2048x4096x64 and
  mnist-sized 784x128x128, where the tile in place wins. Under the threshold
  with M of 16 the copy ties the scalar plan on the RTX 5070, hence M of 32.
- Rule 3 over every view (`wide_views`, with `wideviews`) runs right views up to
  1.33 times main's time on the RTX 5070 and 1.26 on the RTX 3060 Ti, so a right
  view read in place alone keeps the 16x16 tile.

### Default with the rules, timed

The release build of the stack's top, with all four rules, reran the parts
they change (`<gpu>-rules-146-*`, two passes), so its `default` column is the
new `Default`, and `card146.py --check-plans` on that build gives the four
rules' plan on all 1,233 inventory rows. `below1` to `below3` and `aligned` were
timed with an earlier build of rules 1 to 3; their rows' plans are the same in
both builds, which `--confirm` checks row by row.

```sh
for pass in pass1 pass2; do
  for part in below1 below2 below3 beyond wideviews aligned; do
    ./card146.sh rtx3060ti-rules $part $pass
  done
done
python3 card146.py --confirm rtx3060ti
```

The RTX 5070 ran the same parts (`rtx5070-rules-146-*`, `passes-rules-rtx5070.log`)
with a release build at 22f7de2e, whose plans are the final ones on all 1,233
rows; there, `below1` to `below3` and `aligned` pass 1 came from the earlier
build of rules 1 to 3, as on the RTX 3060 Ti.

`Default` with the rules over main's `Default`, on the shapes each rule changes
on top of the ones before it:

| Rule | Shapes | RTX 3060 Ti | RTX 5070 |
|---|---:|---|---|
| 1 | 38 | 0.39 to 0.87, median 0.66 | 0.62 to 0.90, median 0.77 |
| 2 | 55 | 0.49 to 0.98, median 0.87 | 0.47 to 0.98, median 0.85 |
| 3 | 32 | 0.58 to 0.90, median 0.71 | 0.72 to 0.92, median 0.79 |
| 4 | 40 | 0.37 to 0.83, median 0.69 | 0.42 to 0.86, median 0.66 |
| All | 165 | 0.37 to 0.98, median 0.75 | 0.42 to 0.98, median 0.79 |

Every one of the 165 shapes is faster by more than its spread, on both GPUs. Of the example
programs (`programs-rules.csv`, `programs.cpp` on that build), only the
transformer at context 256 and width 64 changes: four of its gradient matmuls,
256x256x64 and 64x256x256 over stored operands, move from the scalar stage to
the 16x16 tile under rule 1.

### Classes that keep main's plan

- Batched left views alone under the size threshold: `Default` copies them and
  runs the matmul scalar. Reading them in place on the tile (`batched_views`,
  the 18 left rows of its 58) runs 0.77 to 1.03 of main's time on the RTX 3060
  Ti, slower at 4x64x512x64 and 4x32x1024x32, and 0.77 to 1.00 on the RTX 5070,
  so there is no rule for them. Above the threshold they tile in place, and
  rule 3 gives them the 32x32 tile where it applies. The other 40 rows of
  `batched_views`, batched right views, both operands transposed and
  attention's QK^T and PV over head views, run 0.43 to 0.86 on both GPUs:
  rule 4.
- Both operands transposed (26 2D shapes): copying both and tiling the copy
  takes 0.84 to 2.53 of the in-place tile's time on the RTX 3060 Ti and 0.67 to
  1.88 on the RTX 5070; copying only the left one, which view selection cannot
  ask for today, 0.62 to 1.60 and 0.66 to 1.30, slower on 11 and 7 shapes. Both
  are read in place, as before, and rule 3 gives them the 32x32 tile.
- Left views with M larger than 64 and larger than N (mnist-sized
  784xBx128): read in place, where the tile in place is the faster plan.
- Attention's PV over an in-place head view of `v` (`wideviews`, 4 shapes):
  the 32x32 tile ran 0.61 to 0.63 of the 16x16 tile's time on the RTX 3060 Ti
  and 0.74 to 0.84 on the RTX 5070, but rule 3 leaves a right view alone on the
  16x16 tile, since transposed right views lost. No program reads PV's head
  view in place (the transformer copies it with its fused producer), and four
  shapes do not set a rule for right views whose rows are contiguous.

### The 32x32 tile from 17 blocks

Where main takes the 32x32 tile over stored operands, its time over the 16x16
tile's, by its block count (`<gpu>-146.txt`, last table):

| Blocks | Shapes | RTX 3060 Ti | Slower | RTX 5070 | Slower |
|---|---:|---|---:|---|---:|
| 17 to 23 | 29 | 0.78 to 1.30, median 1.05 | 16 | 1.13 to 1.38, median 1.17 | 29 |
| 24 to 31 | 49 | 0.62 to 1.28, median 0.88 | 6 | 0.83 to 1.30, median 1.13 | 30 |
| 32 to 47 | 71 | 0.62 to 1.23, median 0.81 | 11 | 0.67 to 1.22, median 0.84 | 10 |
| 48 to 96 | 102 | 0.53 to 1.05, median 0.73 | 3 | 0.62 to 1.18, median 0.75 | 12 |

"Slower" counts shapes over 1.03. The GPUs disagree from 17 to 31 blocks: the
RTX 5070 runs the 16x16 tile faster on every shape from 17 to 23 blocks, where
the RTX 3060 Ti runs the 32x32 tile no slower on 13 of the 29 (128x1024x160:
0.78). Every bound tried loses on one of them: 24 blocks (`wide_min_blocks_24`)
wins all 29 shapes it changes on the RTX 5070 but loses 13 on the RTX 3060 Ti,
by up to 1.28; 32 blocks loses on both (56 and 19 of 78 shapes, up to 1.62 and
1.20); a bound on the 32x32 tile's padding (`wide_max_padding_1.1`) loses on
both (51 and 35 of 74, up to 1.61 and 1.50). The slower shapes are mostly padded (M of 48 or 65) or have few
blocks per SM (38 SMs on the RTX 3060 Ti, 48 on the RTX 5070), which a shape
rule cannot weigh for both GPUs. `cuda_wide_tile_min_blocks` stays 17.

### #107's transposed set, rerun

| | RTX 3060 Ti | RTX 5070 |
|---|---|---|
| left, M and N of 32 or more, copied by `Default` (17): `Default` / tile in place | 0.44 to 0.99, median 0.76 | 0.49 to 0.90, median 0.65 |
| left, M or N of 16 to 31, copied by `Default` (21) | 0.70 to 0.91, median 0.86 | 0.59 to 0.88, median 0.83 |
| left, tiled in place (25): in place / copy and tile | 1.02 to 1.41, median 1.18 | 1.08 to 1.65, median 1.17 |
| 32x32 / 16x16 over the copy, 16 or fewer blocks (36) | 1.05 to 1.48, median 1.37 | 1.28 to 1.48, median 1.43 |
| 32x32 / 16x16 over the copy, 32 or more blocks (14) | 0.61 to 0.87, median 0.72 | 0.68 to 1.21, median 0.81 |

