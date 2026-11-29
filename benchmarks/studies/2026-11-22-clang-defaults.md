# GCC-tuned CPU defaults, re-measured with clang

Card #169 makes clang the only CPU JIT compiler, and #106 compiles C with
`-march=native -fno-unroll-loops`. Eight defaults had been set by timing
GCC-compiled kernels. Each is re-measured here with the JIT as it now ships,
and kept, changed or settled.

## Conditions

- AMD Ryzen 7 7800X3D (Zen 4, 8 cores, 16 threads), Linux 7.0, clang 21.1.8,
  2026-11-22. Release build of `feat/jit-clang-only-169` at `1fc63ea`, so C
  kernels compile with `-march=native -fno-unroll-loops` and LLVM IR at the
  base ISA.
- Every timed run held `/tmp/intellect-quiet.lock` exclusively, after
  announcing itself in `/tmp/intellect-quiet.wanted`; each directory's
  `passes.log` gives the load when its runs started. Each program keeps the
  original's checks: NaN-poisoned outputs and bit comparisons between plans.
- Each directory holds the program, the script that ran it with its rounds
  fixed, the raw passes and the scorer. The commands are in each script's
  header.

## Results

| Default | Where | State | Evidence |
|---|---|---|---|
| Split sums | `cpu_split_sum_partials`, `recipe.cpp` | Changed: 8 partials from 16 terms (was 32), 16 from 128; no 32 from 1,024 | `split-sums/analysis.txt` |
| Two rows of matmul lanes | `cpu_matmul`, `recipe.cpp` | Changed: on C where lanes are 8 or more, fewer than N, and 2 divides M; with 16 vector registers (x86-64 without AVX-512) only from K x N = 65,536 (`cpu_two_matmul_rows`) | `cpu-matmul/`, `cpu-matmul/i7-12700/`, "Second CPU", `../2026-11-23-two-rows-vs-main` |
| Matmul lanes | `cpu_matmul`, `recipe.cpp` | Changed: 4 lanes from 4 outputs, without the K = 32 floor | `cpu-matmul/`, `cpu_matmul_rule.py` |
| CPU threads cut | `min_range_work`, `cpu_pool.cpp` | Kept at 20,000 | `threads-cut/regret.txt` |
| bf16 load | `c_widenings`, `cstyle.cpp` | Kept: clang compiles both forms to the same code | `bf16-load/compare_asm.sh` |
| Store-or-recompute threshold and costs | `evaluation_costs`, `store_saving`, `schedule.cpp` | Kept | `store-or-recompute/clang21/` |
| Select arms | `arms_inside_selects`, `codegen.hpp` | Kept | `where-select/clang21/` |
| Compile memory limit | `default_compile_memory_limit`, `cpu_pool.cpp` | Kept | `compile-memory/summary-96.txt` |

### Split sums

27 row lengths of 16 to 4,096 terms per backend, two sizes each, one
thread, three passes. Against 8 partials: C sums of 16 and 24 terms took 2.0
to 2.7 times as long sequentially; from 1,024 terms 16 partials took 0.77 to
0.83 of 8's time against 0.92 to 0.99 for 32, on both backends. Of the 14
rules scored, "8 from 16 terms, 16 from 128" left the fewest cases more than
3% slower than the best partial count (5 of 27 on C, 4 on LLVM), at 0.84 of
the former rule's time on C and 0.94 on LLVM (geometric means). Its worst case
against the former rule is LLVM's 16,384 rows of 16 terms, 2% slower, which
had run within 2% of 8 partials sequentially. The host reference follows
the rule (`tests/support/reference.hpp`).

### Matmul lanes and two rows

The 2026-11-14 sweep's 220 shapes per backend, three one-thread passes and
two at 16 threads.

- **Two rows on C.** Where the lanes are fewer than N, two rows took 0.24 to
  0.92 of one row's time (105 shapes, median 0.76, none more than 3% slower);
  where the lanes are all of N, 0.55 to 1.00 (74 shapes, median 0.77, none
  slower). LLVM still loses with two rows (median 1.25) and keeps one. The
  lanes-below-N condition came from GCC 13.3, which spilled two rows of
  whole-row lanes, and with it dropped `lane_rule.py` counts 30 C shapes more
  than 5% slower than the fastest variant, against 95. It stays anyway: on the
  two-layer transformer's training step (`benchmarks/2026-11-19-jit-in-memory`)
  two rows of whole-row lanes grew the C from 1.16 to 1.65 MB, and the cache
  hit from 51 to 67 ms (one ballpark run each, shared machine), while the
  step's run time did not move. With all three changes the step took 4.10 to
  4.13 ms on one thread against 4.22 to 4.24 for the old rules, and 2.15 to
  2.24 ms on 16 against 2.09 to 2.22, while its hit took 65.3 ms against 48.2.
  Without the whole-row two rows, under the exclusive lock, two passes each:
  step 4.13 to 4.22 ms against 4.15 (one thread) and 2.08 to 2.09 against
  2.07 to 2.09 (16 threads), hit 48.8 to 49.4 ms against 48.0 to 48.2.
- **4 lanes without the K floor.** Taking lanes on every shape picked the
  slower of scalar and lanes on 1 C shape (by 1.01) and 8 LLVM shapes (by up
  to 1.55) at one thread, against 18 C shapes (by up to 4.24) and 9 LLVM
  shapes (by up to 3.35) with lanes only from K = 32; at 16 threads 1 shape
  per backend against 8 and 3.
- **Whole-row lanes stay.** Halving lanes that span a whole row ran 1.11 to
  1.98 times as long on C.

### CPU threads cut

`threads_cut.cpp` scales a stage's `CpuStage::work` so the pool splits it as
each cut would, on `exp` of 4,096 to 262,144 outputs and matmuls of 16^3 to
128^3, at 16 threads, back to back and after 2 ms idle, two passes, every
split's bits equal to the unsplit run's. A unit of work now costs 0.34 ns in
`exp` (a libm call per element) and 0.003 to 0.009 ns in a matmul (512-bit
vectors), so no single cut fits both: 20,000 splits the 32^3 to 64^3 matmuls,
which then lose about 10 us each, and a higher cut leaves the 16,384 to
65,536-output `exp` stages whole, which lose more. Summing each stage's loss
against its best cut (`regret.py`), 20,000 loses 52.9 us back to back and
65.4 us after idle, against 53.1 and 64.9 for 10,000, 56.6 and 76.1 for
40,000, and 104.9 and 129.1 for 100,000. It stays.

### bf16 load

`compare_asm.sh` compiles the four bf16 stage shapes of SmolLM2-1.7B's
decode, each with the widening built from two halves (today) and with a
shift, using the JIT's flags with and without `-march=native`. clang emits the
same assembly for both forms in every case, with and without; GCC 15.2 does not (3,646 lines
differ), so the comparison does tell the forms apart. The halves form stays
because generated C is also compiled by users' own compilers (#165), where
GCC 15 ran it at 224 ms per token against 284 ms for the shift.

### Store-or-recompute

The C rows of PR #272's reread sweep (264 cases, Default and Baseline, vector
and convolution layouts), minus the math-function kinds that #168
re-measures. Mean time over the per-row best, Default:

| Threshold | Vector (72 rows) | Convolution (60 rows) | Both |
|---|---:|---:|---:|
| 2 | 1.027 | 1.192 | 1.102 |
| 4 (today) | 1.018 | 1.205 | 1.103 |
| 8 | 1.044 | 1.123 | 1.080 |
| 16 | 1.049 | 1.116 | 1.079 |

Today's threshold is still the best on the vector layouts. On convolution
layouts clang favors recomputing (storing `relu`, `scale` or `sqrt` never paid
there). No threshold is best on both: the best combined, 16, is 2% better on
the mean, with a worse worst row (2.40 against 2.27) and as many rows more
than 5% slower (37 against 39). That is no case for a change. The select cost
has no C case left once the math kinds go to #168; its cases are `silu`
(#168) and the CUDA-only `sigmoid`, so it does not depend on the C compiler
here.

### Select arms

Two passes of PR #279's kernels on C in three texts: no arms (A), today's
narrowed rule (N) and the first, broader rule (B). Kernels whose three texts
are identical moved by up to 15% (`huber_grad`, 0.853), which sets the noise.
N ran no kernel slower than A (`scatter_narrow` 0.951 faster), and B's one
gain, `relu_grad` at 0.968, is inside that noise. The narrowed rule stays.

### Compile memory limit

The 96-layer transformer (width 256, 8 heads, context 64) that sized the
default under GCC 13.3, compiled through the JIT with a wrapper that records
each compiler's peak. The training step compiles in 16 files in 22 s; the
largest file peaks at 0.31 GiB, 2% of the default of half this machine's
memory (15.0 GiB), and all 16 together held at most 4.85 GiB, against 9 GiB
for GCC 13.3's single file. The default stays.

## Second CPU

The `cpu-matmul` passes also ran on user1pc's Intel Core i7-12700 (8
performance and 4 efficiency cores, AVX2 and no AVX-512), clang 18.1.3, at
`beeb172`, whose JIT compiles C with `-march=native -fno-unroll-loops`: three
one-thread passes and two at 16 threads, exit 0, loads 1.0 to 2.5
(`cpu-matmul/i7-12700/`; the Ryzen's files stay in `cpu-matmul/`). Scored the
same way:

- **4 lanes at any K holds.** On C it picked the slower of scalar and lanes on
  4 of 220 shapes (by up to 1.07) at one thread, against 15 (by up to 3.71)
  with the K = 32 floor, and on 1 shape at 16 threads against 1. LLVM, which
  keeps the base ISA, came out even: 35 slower picks (by up to 1.84) against
  32 (by up to 4.00), and 5 against 3 at 16 threads.
- **Two rows lose on most shapes without AVX-512.** On C two rows of lanes fewer than
  N took 0.64 to 1.90 of one row's time (median 1.48, 81 of 105 shapes more
  than 3% slower), and of whole-row lanes 0.98 to 2.86 (median 1.86). No
  shape size separates the wins from the losses (256^3 1.29, 256x128x256 0.85,
  1024^3 0.64). LLVM ran them at a median 1.16 on both CPUs. What the slower
  runs share is 16 vector registers: C at AVX2 on the i7, LLVM at the base ISA
  on both machines; with AVX-512's 32, C ran two rows at a median 0.76 on the
  Ryzen. Two rows of 32 lanes need 8 `ymm` accumulators beside the operands,
  against 4 `zmm` (inferred, not counted in the assembly). On the Ryzen they
  still pay end to end: without them the two-layer transformer's forward took
  1.94 ms against 1.24 on one thread, and its step 6.07 to 6.16 ms against
  4.26 to 4.28; at 16 threads the step took 2.17 to 2.22 against 2.08.
- **The i7's rule is by K x N.** A first rule, `5bd023f`, took one row
  everywhere on x86-64 without AVX-512, from the median. By time it was the
  worst choice: the tuning sweep in `../2026-11-22-march-native` ("Two rows on
  the i7-12700") ran the 512^3 and 1024^3 matmuls and `relu(x @ w + b)`
  (512x1024x1024) 1.5 to 2.2 times as long with one row. What separates the
  shapes here is one matrix's K x N of the right operand. Below 16,384 two
  rows took 1.44 to 1.90 of one row's time on all 53 shapes. From 16,384 to
  262,143 they took 0.76 to 1.48, median 1.14, and the same size ran either
  way as the batch changed. At 512^3 and 1024^3 they took 0.73 and 0.64.
  Summed over the 105 shapes, against the faster of the two plans per shape
  (`two_rows_by_size.py`):

  | Two rows from K x N | Total time over the faster plan's | Shapes more than 3% slower | Worst |
  |---|---:|---:|---:|
  | 0 (two rows everywhere) | 1.095 | 81 | 1.90 |
  | 16,384 | 1.075 | 28 | 1.48 |
  | 65,536 (the rule) | 1.042 | 24 | 1.32 |
  | 262,144 | 1.040 | 20 | 1.31 |
  | never (`5bd023f`) | 1.245 | 22 | 1.55 |

  65,536 and 262,144 tie. The rule takes 65,536, which also gives 256^3 two
  rows: in the tuning sweep two rows ran it in 0.620 ms against 0.735.
  Above 1,048,576, the largest timed, it keeps two rows. With 32 vector
  registers C takes two rows at any size, as on the Ryzen. On the i7 the
  two-row kernels need generic tuning, which C now gets without AVX-512
  (`../2026-11-22-march-native`, "Tuning with two rows"). With both, the
  256^3 to 1024^3 matmuls, `relu(x @ w + b)` and the transformer's step ran in
  0.27 to 0.83 of main's time on the i7 at 1 and 16 threads
  (`../2026-11-23-two-rows-vs-main`). The plan, not the
  bits, then depends on the host: each lane still adds its products in
  ascending K.
