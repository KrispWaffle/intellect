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
main at `2390260` with its JIT on GCC 15.2; #304 with clang 21.1.8, at the
commit that adds `-mtune=generic` without AVX-512 (no change on this CPU). All
eight runs exited 0; they started at one-minute loads of 1.34 to 1.49, two
after waits of 40 s. Other processes used at most 0.2 cores during a row. Mean
of the two passes (`compare-ryzen.md`):

| Case | Threads | main ms | #304 ms | #304 / main | Bits |
|---|---:|---:|---:|---:|---|
| matmul 256^3 | 16 / 1 | 0.122 / 0.732 | 0.068 / 0.406 | 0.56 / 0.56 | same |
| matmul 512^3 | 16 / 1 | 1.02 / 7.47 | 0.522 / 4.18 | 0.51 / 0.56 | same |
| matmul 1024^3 | 16 / 1 | 30.8 / 234 | 6.41 / 60.3 | 0.21 / 0.26 | same |
| relu(x @ w + b) 512x1024x1024 | 16 / 1 | 14.9 / 118 | 2.37 / 30.2 | 0.16 / 0.26 | same |
| transformer step | 16 / 1 | 2.61 / 8.36 | 2.16 / 4.10 | 0.83 / 0.49 | differ |

#304 is faster on every case at both thread counts, by more than the spread
between passes. The matmuls keep main's bits. The step's differ because of
one rule: `Default` now splits sums from 16 terms instead of 32 and drops
main's 32 partials from 1,024 terms (`../2026-11-22-clang-defaults`), and the
step's cross-entropy sums 30 classes. Built with main's split-sum constants
and nothing else changed, #304's step gives main's hash (`15bdefb2540e9a9f`).

## i7-12700, at `fb160e3`

user1pc's Intel Core i7-12700 (AVX2, 16 vector registers, 8 performance and 4
efficiency cores), main's JIT on GCC 13.3.0 and #304's on clang 18.1.3,
2026-11-23 (`i7-12700/fb160e3/`). All eight runs exited 0 and
started at one-minute loads of 0.62 to 1.49:

| Case | Threads | main ms | #304 ms | #304 / main |
|---|---:|---:|---:|---:|
| matmul 256^3 | 16 / 1 | 0.0893 / 0.667 | 0.102 / 0.633 | **1.14** / 0.95 |
| matmul 512^3 | 16 / 1 | 0.740 / 6.17 | 0.725 / 5.28 | 0.98 / 0.86 |
| matmul 1024^3 | 16 / 1 | 9.72 / 86.4 | 8.99 / 73.6 | 0.92 / 0.85 |
| relu(x @ w + b) 512x1024x1024 | 16 / 1 | 13.2 / 111 | 4.72 / 40.3 | 0.36 / 0.36 |
| transformer step | 16 / 1 | 2.23 / 7.33 | 1.92 / 4.47 | 0.86 / 0.61 |

The 256^3 matmul at 16 threads ran slower than main in both passes (0.1023
and 0.1012 ms against 0.0893 and 0.0892).

- **Not the plan or the split.** Both commits give 256^3 the same plan,
  `unroll(0,32)+split(0,8)+unroll(0,2)`, and #304 does not change how the
  pool divides a stage.
- **The compiler's tuning.** At `a1bd3e8`, whose plan also took two rows at
  256^3, the `-march` sweep timed it on this CPU at 16 threads at 0.93 of the
  base ISA's time with `-march=native`, which tunes for Alder Lake, and 0.56
  with `x86-64-v3`, which tunes generically (`../2026-11-22-march-native`,
  "Second CPU"; one thread: 0.75 and 0.52). With one row (`fedca38`) the
  tuning made no difference, which is why the tuning sweep there found none.
  The two-row rule brought the kernel back that Alder Lake's tuning compiles
  poorly; main's GCC, at the base ISA, ran it at about the same speed.
- **The fix.** Without AVX-512, C now compiles with `-march=native
  -mtune=generic -fno-unroll-loops` (`c_target_args`, `jit.cpp`). With
  AVX-512 the tuning stays native, since generic tuning ran the Ryzen's 512^3
  and 1024^3 matmuls 4 to 8% slower.

## i7-12700, at `0c680ae`

The same machine and compilers with that fix (`i7-12700/0c680ae/`). All eight
runs exited 0 and started at one-minute loads of 0.47 to 0.92:

| Case | Threads | main ms | #304 ms | #304 / main | Bits |
|---|---:|---:|---:|---:|---|
| matmul 256^3 | 16 / 1 | 0.0894 / 0.845 | 0.0586 / 0.471 | 0.66 / 0.56 | same |
| matmul 512^3 | 16 / 1 | 0.735 / 7.23 | 0.506 / 4.47 | 0.69 / 0.62 | same |
| matmul 1024^3 | 16 / 1 | 9.85 / 89.5 | 7.80 / 66.8 | 0.79 / 0.75 | same |
| relu(x @ w + b) 512x1024x1024 | 16 / 1 | 13.0 / 133 | 4.28 / 36.4 | 0.33 / 0.27 | same |
| transformer step | 16 / 1 | 2.27 / 8.39 | 1.88 / 4.43 | 0.83 / 0.53 | differ |

Every case is faster than main, beyond the spread between passes, and the
matmuls keep main's bits; the step's differ for the split sums, as on the
Ryzen. The `-march` sweep's tuning variants at the same commit, on its two-row
plans (`../2026-11-22-march-native`, "Tuning with two rows"), confirm the
cause: generic tuning ran 256^3 at 16 threads at 0.56 of the base ISA's time
with `native`'s instruction set and 0.57 with `x86-64-v3`'s, and Alder Lake's
tuning at 0.94 with either.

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

## Files

| File | Holds |
|---|---|
| `vs_main.cpp`, `run_passes.sh`, `compare.py` | the program, the passes and the comparison |
| `{main,head}-cpu{16,1}-pass{1,2}.csv`, `*.log`, `passes.log`, `compare-ryzen.md` | the Ryzen's runs |
| `i7-12700/fb160e3/`, `i7-12700/0c680ae/` | the i7-12700's runs at each commit, with `compare.md` |
| `dump_plans.cpp`, `plans-{16,32}-registers.txt` | `Default`'s matmul plans with 16 and 32 vector registers |
