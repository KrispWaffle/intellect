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
- A sample is the time of calls sized to about 20 ms; a row is the median of
  7 samples after one warm-up. Kernel samples alternate two input sets; each
  call writes a NaN-poisoned output, only the call is timed, and it must equal
  that set's first output bit for bit, every first output finite. In a step
  sample every loss must be finite and the parameters must change. `hash`
  lets the commits' bits be compared.
- `run_passes.sh` runs two passes, each at 16 threads and at 1, the commits
  alternating which goes first. One-thread runs pin to CPU 2 (`taskset`).
  Every run holds `/tmp/intellect-quiet.lock` exclusively and waits up to 5
  minutes for the one-minute load to fall below 1.5, failing unmeasured if it
  does not, then takes `/tmp/intellect-gpu.lock`; `passes.log` records the
  load it started at.

```sh
MAIN=.../main/build/release/intellect HEAD=.../304/build/release/intellect ./run_passes.sh
python3 compare.py > compare-ryzen.md
```

## Ryzen 7 7800X3D

AMD Ryzen 7 7800X3D (AVX-512, 32 vector registers), Linux 7.0, 2026-11-23.
main at `2390260` with its JIT on GCC 15.2; #304 with this rule, clang 21.1.8.
All eight runs exited 0; they started at one-minute loads of 1.24 to 1.49,
two after waits of 10 and 40 s. Other processes used at most 0.3 cores during
a row. Mean of the two passes (`compare-ryzen.md`):

| Case | Threads | main ms | #304 ms | #304 / main | Bits |
|---|---:|---:|---:|---:|---|
| matmul 256^3 | 16 / 1 | 0.119 / 0.760 | 0.067 / 0.407 | 0.57 / 0.53 | same |
| matmul 512^3 | 16 / 1 | 0.957 / 7.99 | 0.530 / 4.22 | 0.55 / 0.53 | same |
| matmul 1024^3 | 16 / 1 | 30.7 / 235 | 6.46 / 60.4 | 0.21 / 0.26 | same |
| relu(x @ w + b) 512x1024x1024 | 16 / 1 | 15.1 / 118 | 2.41 / 30.1 | 0.16 / 0.26 | same |
| transformer step | 16 / 1 | 2.71 / 8.37 | 2.13 / 4.13 | 0.79 / 0.49 | differ |

#304 is faster on every case at both thread counts, by more than the spread
between passes. The matmuls keep main's bits. The step's differ because
`Default` now splits sums of 16 to 31 terms and of 1,024 or more, which add in
another order (`../2026-11-22-clang-defaults`); each lane of a matmul still
adds its products in ascending K, whichever rows it takes.

## The plans

`dump_plans.cpp` prints `Default`'s C matmul schedules, with each matrix's K x
N and M. `plans-32-registers.txt` is this machine: two rows wherever the lanes
are 8 or more and fewer than N and M is even, so the 128x30 output product,
whose 30 columns take 4 lanes, keeps one row. `plans-16-registers.txt` is a build whose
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
