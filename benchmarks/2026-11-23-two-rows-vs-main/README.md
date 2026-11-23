# #304 against main, as users run the CPU JIT

PR #304 makes clang the CPU JIT's only compiler (#169), compiles C with
`-march=native -fno-unroll-loops` (#106) and retunes `Default`'s CPU rules.
One of them is the second row of C matmul lanes (`cpu_two_matmul_rows`,
`recipe.cpp`), which takes two rows at any size with 32 vector registers and
from K x N = 65,536 with 16 (x86-64 without AVX-512). This directory checks
the shapes where time goes, the large 2-D matmuls and a transformer's
training step, against main as users get it today: main's default JIT
compiler (the gcc CMake finds) and main's own plans.

## Conditions

- Both commits build `vs_main.cpp` through their own `intellect`. Neither
  overrides the compiler, its flags or the plans; the only JIT option set is
  an empty cache directory.
- A sample is the wall time of calls sized to about 20 ms; a row is the median
  of 7 samples after one warm-up. Kernel batches alternate two input sets into
  a NaN-poisoned output and must equal that set's first output bit for bit,
  every first output finite. A step batch must give finite losses, and the
  step must change the parameters. `hash` lets the commits' bits be compared.
- `run_passes.sh` runs two passes, each at 16 threads and at 1, the commits
  alternating which goes first. One-thread runs pin to CPU 2 (`taskset`).
  Every run holds `/tmp/intellect-quiet.lock` exclusively, waits for the
  one-minute load to fall below 1.5, and `passes.log` records the load it
  started at.

```sh
MAIN=.../main/build/release/intellect HEAD=.../304/build/release/intellect ./run_passes.sh
python3 compare.py > compare-ryzen.md
```

## Ryzen 7 7800X3D

AMD Ryzen 7 7800X3D (AVX-512, 32 vector registers), Linux 7.0, 2026-11-23.
main at `2390260` with its JIT on GCC 15.2; #304 with this rule, clang 21.1.8.
All eight runs exited 0; they started at one-minute loads of 1.20 to 1.35,
two after waits of 60 and 40 s. Other processes used at most 0.9 cores during
a row. Mean of the two passes (`compare-ryzen.md`):

| Case | Threads | main ms | #304 ms | #304 / main | Bits |
|---|---:|---:|---:|---:|---|
| matmul 256^3 | 16 / 1 | 0.120 / 0.781 | 0.069 / 0.406 | 0.57 / 0.52 | same |
| matmul 512^3 | 16 / 1 | 0.977 / 8.04 | 0.526 / 4.21 | 0.54 / 0.52 | same |
| matmul 1024^3 | 16 / 1 | 29.9 / 234 | 6.46 / 60.4 | 0.22 / 0.26 | same |
| relu(x @ w + b) 512x1024x1024 | 16 / 1 | 14.9 / 119 | 2.45 / 30.3 | 0.16 / 0.26 | same |
| transformer step | 16 / 1 | 2.61 / 8.37 | 2.11 / 4.16 | 0.81 / 0.50 | differ |

#304 is faster on every case at both thread counts, by more than the spread
between passes. The matmuls keep main's bits. The step's differ because
`Default` now splits sums of 16 to 31 terms and of 1,024 or more, which add in
another order (`../2026-11-22-clang-defaults`); each lane of a matmul still
adds its products in ascending K, whichever rows it takes.

## The plans

`dump_plans.cpp` prints `Default`'s C matmul schedules, with each matrix's K x
N and M. `plans-32-registers.txt` is this machine (two rows wherever the lanes
are fewer than N and M is even). `plans-16-registers.txt` is a build whose
`cpu_32_vector_registers()` returns false, as on the i7-12700. It takes one row
below K x N = 65,536 (8x255 by 255x256, the attention products, the
transformer's 128x128, 32x64 and 64x32 products) and two from it (8x256 by
256x256, 256^3 and larger, the transformer's 128x512 and 512x128 feed-forward
products). Before this rule, `5bd023f` to `c4f2cd7`, a 16-register host took
one row on every matmul: the `plan` column of
`../2026-11-22-march-native/i7-12700/tune-*.csv`.

## i7-12700

The same comparison on user1pc's Intel Core i7-12700 (AVX2, 16 vector
registers), main's JIT on GCC 13.3 and #304's on clang 18.1.3, is a handback on
card #169. Its results go in `i7-12700/` and here.

## Files

| File | Holds |
|---|---|
| `vs_main.cpp`, `run_passes.sh`, `compare.py` | the program, the passes and the comparison |
| `{main,head}-cpu{16,1}-pass{1,2}.csv`, `*.log`, `passes.log`, `compare-ryzen.md` | the Ryzen's runs |
| `dump_plans.cpp`, `plans-{16,32}-registers.txt` | `Default`'s matmul plans with 16 and 32 vector registers |
