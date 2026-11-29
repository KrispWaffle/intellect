# C lanes and GCC's loop vectorizer

Card #108: on the Intel Core i7-12700 with GCC 13.3, a C matmul whose lanes
span a whole output row (lanes equal to N) ran 5 to 8 times slower than with
half the lanes (`../2026-11-14-cpu-matmul-lanes`). It still did on `3cfcecc`:
on the square shapes of that sweep, half the lanes took 0.13 of the time at
N = 32, about 0.2 at N = 16 and about 0.5 at N = 8.

## Cause

`row8.c` is the smallest C that shows it: 8 lanes, each adding `x * b[k][j]`
in order over k, where every lane reads the same `x`.

- GCC 13's loop vectorizer cannot build that shared `x` into a vector across
  lanes (`-fdump-tree-vect-details`: "Build SLP failed: not grouped load").
  It then vectorizes each lane's sum on its own over four iterations of k:
  in-order scalar adds ("reduc op not supported by target") over loads of
  `b` that it shuffles apart ("no array mode for V4SF[8]").
- It can do that only when one iteration's loads of `b` continue the last
  one's, which is when the lanes are the whole row. With fewer lanes the
  loads leave a gap, the `-O2` cost model refuses the peeling that needs, and
  the basic-block vectorizer runs instead: one vector accumulator per four
  lanes and one broadcast of `x` per iteration.
- At 32 lanes, as in a 32x32x32 matmul's generated C, that is 1,002 lines of
  assembly with 277 stack accesses against 117 lines and none. GCC 14.4 does
  the same. GCC 15.3 builds the shared value into its loop vectorizer and
  emits the short form itself.

## Fix

Generated C marks a stage whose reduction loop loads one address once per
accumulator, so every lane reads it, with
`__attribute__((optimize("no-tree-loop-vectorize")))` for GCC before 15.
On the 32x32x32 kernel, GCC 13.3, 14.4 and 15.3 compiled the stage with that
attribute to the same assembly as with `-fno-tree-loop-vectorize`. With
`-march=haswell -ffp-contract=off`, GCC 13.3 and 15.3 kept every multiply and
add of that stage separate. A split sum
loads no address twice and keeps the loop vectorizer, which serves it well.
So do 4 lanes over 2 rows of 2 columns, and lanes over two rows, where no
value reaches every lane.

## Measurements

One thread pinned to performance core 2, Linux 6.8, a Release build, the
JIT's flags. GCC 13.3.0 is the system compiler; GCC 14.4.0 and 15.3.0 are
conda-forge's `gcc_impl_linux-64` (see below). Two passes, fixed beforehand,
of every `Default` C kernel that carries the attribute: 85 matmuls of the
lane sweep's shapes, 8 sums of products and 11 `conv2d` or `sum(x * v, {0})`
kernels. Each is compiled with and without the attribute, both builds must
give the same bits, and the time is the median of 7 batches of about 2 ms.
Rows saw 1.0 other CPUs busy on average (`passes.log`, `other_cpus`).

| Kernels | Count | GCC 13.3, with / without | GCC 14.4 |
|---|---:|---|---|
| matmul, lanes = N | 74 | 0.120 to 0.357, median 0.142 | median 0.148 |
| matmul, 4 lanes over N = 1 | 4 | 0.764 to 0.900 | median 0.780 |
| matmul, lanes < N | 7 | 0.873 to 1.018 | median 0.999 |
| sum of products, lanes = N | 3 | 0.218 to 0.429 | median 0.240 |
| sum of products, lanes < N | 5 | 0.958 to 1.005 | median 1.000 |
| `conv2d` | 8 | 0.374 to 1.007, median 0.397 | median 0.406 |
| `sum(x * v, {0})` | 3 | 0.334 to 1.050 | median 0.999 |

`control-*.csv` compiles the same source on both sides: 0.968 to 1.064. The
four kernels above 1.03 have the same assembly with and without the
attribute (`asm-diff.txt`), so their difference is that noise. Two kernels
gain 2 to 4 stack accesses and run in 0.79 to 0.91 of their time.

GCC 15.3 and clang 18 see one preprocessed source with and without the
attribute for every kernel (`asm-diff.txt`, "one-source"), so their code does
not change.

After the fix, full-row lanes are the faster on GCC 13 as on the Ryzen with
GCC 15.2: on the lane sweep's square shapes with N = 8, 16 and 32, half the
lanes take 1.04 to 2.33 times as long as lanes equal to N (`sweep-square-after.csv`, one pass of
`../2026-11-14-cpu-matmul-lanes/lanes_sweep.cpp --set square`).

| File | Holds |
|---|---|
| `row8.c` | the smallest C that shows the slowdown |
| `lane_vectorizer.cpp` | the program; its header lists the sets and options |
| `run_passes.sh` | compiles it once and runs the sets for each pass name |
| `pass{1,2}-*.csv`, `control-*.csv`, `passes.log` | the passes and the control |
| `asm_diff.sh`, `asm-diff.txt` | per kernel and compiler, what the attribute changes |
| `analyze.py` | ratios by kernel kind, and every kernel more than 3% slower |
| `sweep-square-after.csv` | the lane sweep's square set after the fix |

```sh
INTELLECT=../../build/release/intellect COMPILERS=/usr/bin/gcc,$GCC14 ./run_passes.sh pass1 pass2
INTELLECT=../../build/release/intellect ARGS="--control 1" ./run_passes.sh control
python3 analyze.py pass1-*.csv pass2-*.csv
../../build/release/intellect lane_vectorizer.cpp --set matmul --compilers "" --dump dump
GCCS="gcc $GCC14 $GCC15" PREPROCESS="clang-18 $GCC15" ./asm_diff.sh dump > asm-diff.txt
```

GCC 14 and 15 came from conda-forge into a scratch prefix:

```sh
micromamba create -p "$PREFIX" -c conda-forge "gcc_impl_linux-64=15.*"
GCC15=$PREFIX/bin/x86_64-conda-linux-gnu-gcc
```

On a machine whose default `gcc` is 15, the attribute is compiled out, so
the same run times one source twice and every ratio should be within the
control's noise:

```sh
INTELLECT=../../build/release/intellect ./run_passes.sh gcc15
python3 analyze.py gcc15-*.csv
```
