# CPU split sums: how many partials

`Default` gave every C or LLVM sum of 32 or more terms over trailing axes 8
partial sums. The schedule search of #93 found 16 or 32 faster on a row sum
of 4,096 rows of 1,024 terms on a Ryzen 7 7800X3D (0.57 of 8 on C and 0.80 on
LLVM, `../2026-11-13-schedule-search-moves`); card #95 asks whether the count
should grow with the terms.

Intel Core i7-12700, one thread pinned to performance core 2, Linux 6.8, a
Release build, GCC 13.3 compiling C kernels and clang 18.1.3 compiling LLVM
kernels at the JIT's `-O2`, at `3ca1ea6`. Three passes, fixed beforehand,
each row timed while the program held the machine's quiet lock exclusively
(`passes.log`). Medians of 7 batches of about 5 ms, variant order rotating.
Every checked call alternates two input sets into an output poisoned with
NaN; a grouped variant must repeat its own bits and stay within
`2 n u sum|x|` of the sequential sum.

| File | Holds |
|---|---|
| `split_sums.cpp` | the program; its header lists the rows and variants |
| `run_passes.sh` | compiles it once and runs one pass per name |
| `pass{1,2,3}.csv`, `*.log`, `passes.log` | the passes |
| `analyze.py`, `analysis.txt` | rules scored per backend, and every case |

```sh
INTELLECT=../../build/release/intellect ./run_passes.sh pass1 pass2 pass3
python3 analyze.py pass1.csv pass2.csv pass3.csv
```

This machine keeps 0.5 to 1 CPU busy with nothing built or tested, so a row
counts with up to 1.5 other CPUs busy (the Ryzen sweeps used 0.5); all 138
rows count. A case's time is the median of its three rows.

## Results

Against 8 partials, more than 3% slower than the fastest count on:

| Rule | C: cases, largest loss, geometric mean against 8 | LLVM: the same |
|---|---|---|
| 8 partials (before) | 13 of 23, 1.36, 1.000 | 17 of 23, 1.30, 1.000 |
| 16 from 128 terms | 7, 1.17, 0.937 | 5, 1.30, 0.948 |
| 16 from 128 terms, 32 from 1,024 (selected) | 5, 1.09, 0.925 | 4, 1.30, 0.942 |
| 16 from 128 terms, 32 from 512 | 4, 1.09, 0.923 | 4, 1.30, 0.941 |
| 32 from 128 terms | 7, 1.41, 0.946 | 6, 1.30, 0.946 |

The selected rule is never more than 1% slower than 8 partials on any case.
From 1,024 terms 32 partials took 0.75 to 0.97 of 8's time on C and 0.85 to
0.96 on LLVM; at 128 to 512 terms 16 took 0.83 to 1.01 and 0.87 to 0.95.
Below 128 terms 16 and more partials lose with GCC, up to 2.97 times 8's time
at 32 terms, and 8 stays. The largest remaining loss, LLVM's 43,690 rows of
96 terms, is a case where 16 partials ran 0.77 of 8's time and the rule keeps
8 below 128 terms because GCC lost 6% to 24% there.

Why more partials win on long rows (inferred, not profiled): with 8 partials
GCC keeps two SSE registers of four sums, so each add waits on the one before
it in the same register. 4,096 rows of 1,024 terms, 16 MiB, fit the
i7-12700's 25 MiB L3 and ran at 46 GB/s with 8 partials, about two floats a
cycle at 4.9 GHz, which is two dependent chains of 4-wide adds at a few
cycles each; 32 partials ran the same rows in 0.86 of that time.

## The same sweep on the Ryzen 7 7800X3D

Run on 2026-11-15: Ryzen 7 7800X3D, Linux 7.0, a Release build at `3ca1ea6`,
GCC 15.2 compiling C kernels and clang 21.1.8 compiling LLVM kernels, two
passes (`ryzen-pass{1,2}.csv`, `ryzen-analysis.txt`). Another agent was
working on the machine, so `analyze.py` counted 25 of the 41 cases.

```sh
INTELLECT=../../build/release/intellect ./run_passes.sh ryzen-pass1 ryzen-pass2
python3 analyze.py ryzen-pass1.csv ryzen-pass2.csv
```

The selected rule, 16 partials from 128 terms and 32 from 1,024, took a
geometric mean of 0.882 of 8 partials' time on the 12 C cases and was never
slower than 8. On the 13 LLVM cases it took 0.958, at worst 1.02 at 256 sums
of 1,024 terms.
