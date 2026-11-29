# CUDA reductions: the reduction tile, trees and 32-thread blocks

Card #95 re-measures, on a second GPU, two findings that #93 left open:
`reduction_tile(stage)` beat the tree `Default` picks on 50 of 93 reductions
on an RTX 5070 (`../2026-11-13-cuda-reduction-tile`), and 1,024 sums of 63 or
64 terms over a non-trailing axis ran 0.2 us slower as a tree than in the
32-thread blocks `Default` used before #139.

RTX 3060 Ti (driver 575.57.08, CUDA 12.9), Intel Core i7-12700, Linux 6.8, a
Release build with GCC 13.3, at `3ca1ea6`. Two passes, fixed beforehand; each
row timed while the program held the machine's quiet and GPU locks
exclusively, so no other build, test or benchmark ran (`passes.log`).
GPU-event medians of 7 samples after one warm-up, variant order rotating.
Every call reads the other of two input sets than the call before, terms in
[-1, 1] and in [0, 2], whose results lie further apart than a tree may round,
so a variant that stores nothing or leaves a stale result fails; every
variant but a tree of a sum or mean must match the 256-thread scalar stage
bit for bit, and such a tree must repeat its own bits and stay within
`2 n u sum|x|` of it. A tree's bound grows with its terms, so with both sets
in [-1, 1], as a first version of this program had them, a one-output sum of
262,144 terms passed while it returned zeros or the other set's result; this
program rejects both (`MISMATCH tree sum 512x512 axes 0x1: outside the
rounding bound`), and its passes replaced that version's.

| File | Holds |
|---|---|
| `reductions.cpp` | the program; its header lists the variants and sets |
| `run_passes.sh` | compiles it once and runs one pass per name |
| `pass1.csv`, `pass2.csv`, `*.log`, `passes.log` | the passes |
| `analyze.py`, `analysis.txt` | rules scored on this sweep and on the RTX 5070's, every row of both, and the strided rows |

```sh
INTELLECT=../../build/release/intellect SWEEP_ARGS="--set all" ./run_passes.sh pass1 pass2
python3 analyze.py pass1.csv pass2.csv --rtx5070 ../2026-11-13-cuda-reduction-tile/tile-pass1.csv ../2026-11-13-cuda-reduction-tile/tile-pass2.csv
```

The passes agree within 15% on every time and within 5% on 853 of the 917.
Times below are microseconds, the mean of the two passes; eight shapes
appear in two groups, and each counts once per group.

## The reduction tile against the tree

On the 85 trailing reductions where `Default` plans a tree and the tile
applies, the selected rule takes the tile where 64 divides the output count,
32 divides the terms, the terms are at most 256 and the outputs at least 128
times the terms:

| Rule | RTX 3060 Ti: pick more than 3% slower, largest | RTX 5070: the same |
|---|---|---|
| always the tree (today) | 28, 1.61 | 47, 3.58 |
| min and max only | 14, 1.50 | 35, 3.20 |
| the tile from 4,096 outputs where 64 divides them | 14, 1.48 | 21, 3.01 |
| the selected rule | 8, 1.24 | 15, 3.01 |

The 33 reductions the selected rule moves to the tile run in 0.62 to 1.03 of
the tree's time on the RTX 3060 Ti (median 0.86) and 0.28 to 1.00 on the RTX
5070 (median 0.49); none is more than 3% slower on either. The shapes it
leaves on the tree, where the tile can still win, are where the two GPUs
disagree or the tile lost on one of them:

- Sums whose terms 32 does not divide, 33 to 100: the last chunk is short.
  The RTX 3060 Ti ran 65,536 sums of 63, 65 and 100 terms 1.16 to 1.30 times
  slower as the tile, the RTX 5070 0.48 to 0.74 of the tree's time.
- Output counts 64 does not divide: 65,537 sums of 64 terms took 1.14 the
  tree's time on the RTX 3060 Ti, 0.54 on the RTX 5070.
- Fewer outputs than 128 times the terms: 4,096 sums of 64 terms took 1.12
  and 1.26, and 16,384 sums of 256 terms 1.01 and 1.06.

On the 64-term sums of 65,536 and more outputs the tile and the tree tie on
the RTX 3060 Ti (1.00): both read the operand at about 390 GB/s, 16 MiB in
43 us for 65,536 sums, against the card's 448 GB/s. The RTX 5070 ran the
tile at 0.50 of the tree there. Its gains on this GPU come from minima and maxima
(0.62 to 0.97) and sums of 32 terms (0.67 to 0.91).

## Trees over other than trailing axes

The `strided` rows compare `local(0,32)` with the 32-lane tree `Default`
plans for sums over axis 0 of up to 1,024 outputs. Below 128 terms the 32-
thread blocks took 0.60 to 1.00 of the tree's time on all 19 sums, 0.62 to
0.67 at card #95's 1,024 sums of 63 and 64 terms. From 128 terms they still
won at 512 and 1,024 outputs (0.54 to 0.96) but lost at 256 outputs of 256
and 1,024 terms (1.19 and 1.52); the RTX 5070's sweep
(`../2026-11-12-cuda-strict-sums`) had the tree ahead from 128 terms, 1.99
against 2.15 at 1,024 outputs, and at 1,024 terms by 1.3 to 1.8 times.

## The strided rows on the RTX 5070

Run on 2026-11-15: RTX 5070 (driver 595.99.02, NVRTC 12.8), Ryzen 7 7800X3D,
a Release build with GCC 15.2 at `3ca1ea6`, two passes of the `strided` set
(`rtx5070-strided{1,2}.csv`, `rtx5070-strided.txt`).

```sh
INTELLECT=../../build/release/intellect SWEEP_ARGS="--set strided" ./run_passes.sh rtx5070-strided1 rtx5070-strided2
```

Below 128 terms the 32-thread blocks took 0.74 to 1.03 of the tree's time on
the sums `Default` planned as a tree, 0.84 and 0.85 at 1,024 sums of 64 and
63 terms. From 128 terms the tree was ahead on every one, by 1.09 to 3.30.
So the 128-term bound of the rule holds on both GPUs.
