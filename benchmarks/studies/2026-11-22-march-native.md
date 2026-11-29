# Target flags for clang-compiled CPU kernels

Card #106: the CPU JIT compiled every kernel for baseline x86-64 (SSE2). With
clang as the only JIT compiler (#169), this directory measures what a target
flag does to run time, on #99's cases, #62's 64x256x512 matmul and a
transformer's forward kernel and training step. It also measures whether
`-fno-unroll-loops`, which cuts clang's compile time by a fifth to a quarter
(`benchmarks/2026-11-22-clang-compile-time`), costs run time.

**Decision.** On x86-64 the JIT compiles C sources with `-march=native
-fno-unroll-loops`, and without AVX-512 with `-mtune=generic` as well,
measured on two CPUs ("Tuning", "Tuning with two rows"). LLVM IR keeps the base instruction set and the default
unrolling. The module cache key records the CPU (see "Cache").

## Conditions

- AMD Ryzen 7 7800X3D (Zen 4, AVX-512, 8 cores, 16 threads), Linux 7.0, clang
  21.1.8, 2026-11-22. Release build of `feat/jit-clang-only-169` at `ee69d09`,
  whose JIT passes no target flag; each variant is a compiler wrapper that
  appends its flags after the JIT's. The wrapper now also drops the JIT's own
  `-march=native` and `-fno-unroll-loops`, so `baseline` means the base ISA
  on any commit, and the sweep skips a variant whose flags define an
  instruction set macro that `-march=native` does not (a `# skipped` line in
  the run's log names the macros).
- Every case runs the plan `Default` picks (the CSVs' `plan` column). A
  sample is the wall time of `reps` `run_into` calls sized to about 20 ms; the
  median of 7 samples after one warm-up, the variant order rotating each
  sample. Every batch alternates two input sets into a NaN-poisoned output
  and must equal that variant's first output bit for bit, and every variant
  must equal `baseline` bit for bit, or the program exits 1.
- `run_passes.sh` ran two passes at 16 threads and at 1, each run holding
  `/tmp/intellect-quiet.lock` exclusively. The `other_cpus` column (CPU time
  of other processes during a row, in cores) stayed at or under 0.6 in the
  main passes and 1.4 in the unrolling passes, 0.15 on average.
- The `hash` column, an FNV-1a of the first output's bits, has one value per
  case across every variant, backend and thread count.

```sh
INTELLECT=$PWD/../../build/release/intellect ./run_passes.sh
INTELLECT=$PWD/../../build/release/intellect VARIANTS=native,native-nounroll PREFIX=unroll- ./run_passes.sh
python3 analyze.py cpu16-pass1.csv cpu16-pass2.csv cpu1-pass1.csv cpu1-pass2.csv > analysis.md
```

## Results

Each variant's time over `baseline`'s, mean of the two passes (each pass in
`analysis.md`). Below 1 is faster.

| Case | Backend | native, 16 thr | native, 1 thr | native256, 1 thr | v3, 1 thr |
|---|---|---:|---:|---:|---:|
| matmul 256^3 | C | 0.45 | 0.37 | 0.39 | 0.40 |
| matmul 512^3 | C | 0.46 | 0.47 | 0.51 | 0.54 |
| matmul 1024^3 | C | 0.82 | 0.95 | 0.71 | 0.64 |
| matmul 64x256x512 | C | 0.47 | 0.41 | 0.41 | 0.44 |
| attention QK^T | C | 0.42 | 0.39 | 0.43 | 0.37 |
| attention PV | C | 0.42 | 0.33 | 0.31 | 0.35 |
| softmax(QK^T/8)V | C | 0.61 | 0.64 | 0.64 | 0.61 |
| relu(x @ w + b) | C | 0.97 | 0.90 | 0.77 | 0.68 |
| row dot | C | 1.00 | 0.99 | 0.99 | 1.05 |
| row sum | C | 0.67 | 0.48 | 0.47 | 1.01 |
| x * y + z, 16M | C | 0.98 | 0.97 | 0.99 | 0.98 |
| transformer forward | C | 0.86 | 0.69 | 0.74 | 0.75 |
| transformer step | C | 0.85 | 0.60 | 0.63 | 0.64 |
| matmul 512^3 | LLVM | 1.02 | 1.17 | 1.16 | 0.64 |
| matmul 1024^3 | LLVM | 2.95 | 2.71 | 2.71 | 1.70 |
| matmul 64x256x512 | LLVM | 1.55 | 1.53 | 1.51 | 0.89 |
| attention QK^T | LLVM | 1.57 | 1.59 | 1.55 | 1.03 |
| relu(x @ w + b) | LLVM | 3.02 | 1.38 | 1.38 | 1.14 |
| attention PV | LLVM | 0.77 | 0.64 | 0.63 | 0.69 |
| row sum | LLVM | 0.75 | 0.76 | 0.73 | 1.01 |

- **C.** `-march=native` is faster than or equal to baseline on every case at
  both thread counts, 0.33 to 1.00 of its time; the transformer's step takes
  0.60 of it on one thread and 0.85 on 16. 256-bit vectors win on the two
  largest matmuls and lose on most of the rest, the transformer included;
  `x86-64-v3` loses the row sum's gain. Memory-bound cases (row dot,
  `x * y + z`) do not move.
- **LLVM.** Every target flag loses on the large matmuls, up to 3.0 times
  baseline's time. The LLVM plan keeps 32 accumulators, one per output lane
  (`unroll(0,32)`). At baseline they take 8 SSE registers, so each k step adds
  into 8 independent chains. With `-march=native` they pack into 2 `zmm`
  registers (`clang -S` of the 1024^3 kernel: `vaddps` into `zmm0` and `zmm1`
  only), so each step waits on 2 dependent chains of the add's latency;
  `-mprefer-vector-width=256` and `x86-64-v3` leave 4. C's plan puts two
  rows of lanes in each block (`unroll(0,32)+split(0,8)+unroll(0,2)` at
  256^3), which doubles the chains, so C loses this way only at 1024^3 on one
  thread, where 256-bit vectors beat 512-bit ones (0.71 against 0.95). That
  the two rows explain the difference is inferred from the plans, not
  measured.

## Unrolling

`native-nounroll` against `native`, both passes (`unroll-analysis.md`):

| Case | C, 16 threads | C, 1 thread | LLVM, 1 thread |
|---|---:|---:|---:|
| matmul 1024^3 | 0.78 | 0.83 | 0.91 |
| relu(x @ w + b) | 0.97 | 0.78 | 0.89 |
| attention QK^T | 1.05 | 0.80 | 1.69 |
| matmul 256^3 | 1.06 | 1.01 | 1.00 |
| matmul 64x256x512 | 1.05 | 1.03 | 0.87 |
| transformer forward | 1.00 | 0.99 | |
| transformer step | 1.00 | 1.03 | |

At the baseline target `-fno-unroll-loops` alone ran C at 0.98 to 1.02 of
baseline's time and LLVM up to 1.15. Compile time, the kernel of
`benchmarks/2026-11-22-clang-compile-time` (`native-flags.csv` there, 5
rounds): `-march=native` takes 1,038 ms in one file and 182 ms in 8;
adding `-fno-unroll-loops` takes 770 ms and 146 ms, which is what baseline
took before (818 and 147 ms). So C gets both: the target flag's run time, at
the old compile time, with C kernels from 0.75 to 1.06 of `native`'s time
and the transformer within 4%. LLVM, on its base target, loses up to 1.69
without unrolling on attention QK^T and keeps it.

## Cache

`-march=native` resolves to the CPU that compiles. The module cache key
already hashed every compiler argument and the process's architecture; it now
also hashes the CPUID and XCR0 bits that change what clang generates for
`native`, and no others: the i7-12700's performance and efficiency cores
differ in leaf 0x14's ECX, which an earlier key hashed whole. A record built on one CPU model is
then never found on another, so a cache directory shared between machines
cannot load instructions the CPU lacks. Where the cores of one machine report
different bits, C compiles without `-march=native`. The rule and the bits are
in `docs/api.md` ("Module cache") and `jit.cpp` (`native_fields`).

## Second CPU

The same passes ran on user1pc's Intel Core i7-12700 (8 performance and 4
efficiency cores, AVX2 and no AVX-512), clang 18.1.3, 2026-11-22: the library
at `a1bd3e8`, as on the Ryzen, with this directory's `march_sweep.cpp` and
`run_passes.sh` from `afc4a0b` (`i7-12700/`; the Ryzen's files stay here).
All four runs exited 0. Each log skips only `v4`, whose AVX-512 this CPU
lacks, and every variant equalled `baseline` bit for bit, with one `hash` per
case. Each run started below a one-minute load of 1.5 (0.45 to 1.49, after
waits of up to 90 s, `i7-12700/passes.log`), and other processes used at most
0.72 cores during a row, 0.06 on average.

Each variant's time over `baseline`'s, mean of the two passes
(`i7-12700/analysis.md`):

| Case | Backend | native, 16 thr | native, 1 thr | v3, 16 thr | v3, 1 thr |
|---|---|---:|---:|---:|---:|
| matmul 256^3 | C | 0.93 | 0.69 | 0.55 | 0.49 |
| matmul 512^3 | C | 0.83 | 0.73 | 0.58 | 0.58 |
| matmul 1024^3 | C | 0.90 | 0.80 | 0.73 | 0.72 |
| matmul 64x256x512 | C | 0.94 | 0.56 | 0.56 | 0.45 |
| attention QK^T | C | 0.83 | 0.74 | 0.54 | 0.43 |
| attention PV | C | 0.91 | 0.73 | 0.45 | 0.39 |
| softmax(QK^T/8)V | C | 0.91 | 0.87 | 0.77 | 0.71 |
| relu(x @ w + b) | C | 0.92 | 0.81 | 0.80 | 0.74 |
| row dot, row sum, `x * y + z` | C | 0.98 to 1.00 | 0.98 to 1.02 | 0.98 to 1.00 | 0.98 to 1.00 |
| transformer forward | C | 1.04 | 0.85 | 0.91 | 0.64 |
| transformer step | C | 1.00 | 0.83 | 0.91 | 0.64 |
| matmul 256^3, 512^3, attention PV | LLVM | 0.68 to 0.72 | 0.68 to 0.81 | 0.68 to 0.72 | 0.67 to 0.81 |
| matmul 1024^3, 64x256x512, attention QK^T | LLVM | 1.02 to 1.05 | 0.96 to 1.03 | 1.02 to 1.05 | 0.96 to 1.02 |

- **C.** `-march=native` ran every C case at 0.56 to 1.04 of baseline's time,
  the transformer's step at 0.83 on one thread and 1.00 on 16. The one case
  above 1 is the transformer's forward kernel at 16 threads (1.01 and 1.06 in
  the two passes). `native256` matched `native` within 0.02 on C, as it should:
  Alder Lake already prefers 256-bit vectors.
- **`x86-64-v3` ran faster than `native`**, at 0.39 to 1.00 of baseline's
  time and the step at 0.64 on one thread, though both target AVX2.
  Unrolling does not explain it (below).
- **LLVM** keeps the base ISA on both CPUs. Here `native` would have gained on
  the 256^3 and 512^3 matmuls and attention PV (0.68 to 0.81) and lost up to
  1.05 elsewhere, where on the Ryzen it lost up to 3.0, so one rule holds for
  both.

### The shipped flags on the i7-12700

A third run timed `native-nounroll`, the flags the JIT ships, beside
`native` and `v3` (`VARIANTS=baseline,native,native-nounroll,v3
PREFIX=nounroll-`, the same library and sweep files, 2026-11-23,
`i7-12700/nounroll-*`). All four runs exited 0, every variant kept
`baseline`'s bits with one `hash` per case, and each run started below a
one-minute load of 1.5 (0.50 to 1.27, one wait of 80 s,
`i7-12700/nounroll-passes.log`). Other processes used at most 0.51 cores
during a row, 0.04 on average. C, each variant over `baseline`, mean of the
two passes (`i7-12700/nounroll-analysis.md`):

| Case | native, 16 thr | native-nounroll, 16 thr | v3, 16 thr | native, 1 thr | native-nounroll, 1 thr | v3, 1 thr |
|---|---:|---:|---:|---:|---:|---:|
| matmul 256^3 | 0.92 | 0.93 | 0.56 | 0.75 | 0.75 | 0.52 |
| matmul 512^3 | 0.83 | 0.83 | 0.58 | 0.73 | 0.73 | 0.59 |
| matmul 1024^3 | 0.92 | 0.92 | 0.77 | 0.80 | 0.81 | 0.73 |
| matmul 64x256x512 | 0.92 | 0.92 | 0.57 | 0.71 | 0.71 | 0.41 |
| attention QK^T | 0.83 | 0.83 | 0.54 | 0.74 | 0.75 | 0.43 |
| attention PV | 0.93 | 0.93 | 0.43 | 0.73 | 0.73 | 0.39 |
| softmax(QK^T/8)V | 0.90 | 0.91 | 0.78 | 0.87 | 0.86 | 0.73 |
| relu(x @ w + b) | 0.85 | 0.79 | 0.66 | 0.72 | 0.72 | 0.66 |
| row dot, row sum, `x * y + z` | 0.97 to 1.01 | 0.98 to 1.01 | 0.98 to 1.01 | 0.98 to 1.01 | 0.98 to 1.02 | 0.97 to 1.01 |
| transformer forward | 1.01 | 1.02 | 0.88 | 0.86 | 0.87 | 0.67 |
| transformer step | 0.99 | 1.00 | 0.89 | 0.81 | 0.82 | 0.63 |

- **The shipped flags run at `native`'s times, not `v3`'s.** `native-nounroll`
  is within 0.01 of `native` on every C case but `relu(x @ w + b)` at 16
  threads (0.79 against 0.85). The transformer's step takes 0.82 of baseline's
  time on one thread against 0.63 for `v3`, and the 256^3 matmul 0.75 against
  0.52. This contradicts the earlier inference, from clang 21's assembly for
  `-march=alderlake`, that `-fno-unroll-loops` closes the gap. clang 18 on
  this CPU behaves otherwise. The tuning sweep below finds the gap only with
  this library's two rows of matmul lanes.
- **What follows for the default.** `-march=native -fno-unroll-loops` still
  keeps the bits and runs C at 0.71 to 1.02 of baseline's time on this CPU (the
  1.01 and 1.02 cases are the memory-bound rows and the forward kernel at 16
  threads), and at 0.33 to 1.00 on the Ryzen, so the decision against baseline
  holds on both CPUs. On this CPU with clang 18 it leaves time that `v3`
  recovers: `v3` ran the compute-bound C cases in 0.46 to 0.92 of the shipped
  flags' time, the step in 0.77 on one thread and 0.89 on 16. "Tuning" below
  settles whether another flag should ship.
- **The plan differs from what ships here.** These passes ran the library at
  `a1bd3e8`, whose C matmuls take two rows of lanes; at `5bd023f` and later the
  i7, without AVX-512, takes one.

The bits match on both CPUs. C at the target flag is faster than baseline on
both, except for cases within 0.02 of it. That is the decision's evidence from
the second CPU.

## Tuning

`-march` sets the instruction set and the tuning together, so the last sweep
crosses them, every variant without unrolling: `native-nounroll` (what ships),
`native-generic` (`-march=native -mtune=generic`), `v3-nounroll`
(`-march=x86-64-v3`) and `v3-nativetune` (`-march=x86-64-v3 -mtune=native`).
Both CPUs ran the library at `fedca38`, so each timed the plans it ships: two
rows of matmul lanes on the Ryzen, one on the i7-12700. The Ryzen's files are
`tune-*` here, the i7's `i7-12700/tune-*`. All eight runs exited 0, every
variant kept `baseline`'s bits with one `hash` per case, and every run started
below a one-minute load of 1.5 (1.28 to 1.47 on the Ryzen, 0.85 to 1.45 on the
i7). Other processes used at most 1.5 cores during a row, 0.06 on average, on
the Ryzen and at most 0.69 on the i7.

The rule, fixed before the data: `native-generic` would ship if it kept the
bits, ran no slower than `native-nounroll` on the Ryzen beyond the spread
between passes, and recovered most of `v3`'s gain on the i7.

C, each variant over `baseline`, mean of the two passes (`tune-analysis.md`,
`i7-12700/tune-analysis.md`):

| CPU, case | threads | native-nounroll | native-generic | v3-nounroll | v3-nativetune |
|---|---:|---:|---:|---:|---:|
| Ryzen, matmul 512^3 | 16 / 1 | 0.47 / 0.46 | 0.49 / 0.49 | 0.56 / 0.53 | 0.56 / 0.53 |
| Ryzen, matmul 1024^3 | 16 / 1 | 0.66 / 0.77 | 0.71 / 0.83 | 0.71 / 0.63 | 0.71 / 0.63 |
| Ryzen, attention QK^T | 16 / 1 | 0.44 / 0.40 | 0.45 / 0.37 | 0.50 / 0.39 | 0.49 / 0.40 |
| Ryzen, relu(x @ w + b) | 16 / 1 | 0.73 / 0.85 | 0.73 / 0.85 | 0.82 / 0.66 | 0.80 / 0.65 |
| Ryzen, transformer step | 16 / 1 | 0.86 / 0.60 | 0.86 / 0.60 | 0.89 / 0.63 | 0.90 / 0.63 |
| i7, matmul 512^3 | 16 / 1 | 0.98 / 1.02 | 0.98 / 1.02 | 0.95 / 1.02 | 0.95 / 1.02 |
| i7, matmul 1024^3 | 16 / 1 | 0.83 / 0.88 | 0.83 / 0.89 | 0.86 / 0.89 | 0.83 / 0.88 |
| i7, attention QK^T | 16 / 1 | 0.63 / 1.03 | 0.83 / 0.70 | 0.61 / 0.99 | 0.86 / 0.64 |
| i7, softmax(QK^T/8)V | 16 / 1 | 0.91 / 0.89 | 0.86 / 0.97 | 0.92 / 0.89 | 0.89 / 0.98 |
| i7, transformer step | 16 / 1 | 0.97 / 0.82 | 0.98 / 0.81 | 0.98 / 0.83 | 0.97 / 0.82 |

The other C cases moved by at most 0.06 between variants on the i7
(`relu(x @ w + b)` at 16 threads, 0.83 to 0.89) and by at most 0.05 on the
Ryzen.

- **`native-generic` does not ship with AVX-512.** On the Ryzen it ran the 512^3 and
  1024^3 matmuls 4 to 8% slower than the shipped flags, beyond the spread
  between passes (1024^3 at 16 threads: 0.71 and 0.70 against 0.67 and 0.66),
  and matched them elsewhere. On the i7 at that commit's one-row plan there
  was no `v3` gain to recover: `v3-nounroll` ran every C case within 0.04 of
  `native-nounroll`, and the step at 0.83 against 0.82. With two rows it
  ships there ("Tuning with two rows").
- **The cause on Alder Lake.** The instruction set does not matter here:
  `v3-nounroll` follows `native-nounroll`, and `v3-nativetune` follows
  `native-generic`, within 0.06. The tuning changes only the two attention kernels, and
  in a direction that flips with the thread count. Generic tuning ran
  QK^T 0.70 against 1.03 on one thread but 0.83 against 0.63 on 16, and the
  softmax the other way round. The gap the earlier passes measured, `v3` at
  0.46 to 0.92 of the shipped flags' time, came with `a1bd3e8`'s two rows of
  lanes: generic tuning compiled two rows of 32 lanes in AVX2's 16 vector
  registers well, and Alder Lake's tuning did not, as the two-row sweep below
  measures.
- **Why `v3` is not the default.** On the i7 `native-generic` gives its
  gains with the native instruction set ("Tuning with two rows"). On the Ryzen it drops AVX-512 and runs the transformer's step at
  0.63 against 0.60 (one thread) and 0.89 against 0.86 (16), and most matmuls
  slower. It wins there only on the 1024^3 matmul and `relu(x @ w + b)` on one
  thread.

### Tuning with two rows

The rule that came of the next section gives the i7 two rows from K x N =
65,536, and against main its 256^3 matmul then ran slower at 16 threads
(`../2026-11-23-two-rows-vs-main`). The same four variants at `0c680ae`, whose
plans take those two rows (`i7-12700/tune2-*`): all four runs exited 0, every
variant kept `baseline`'s bits, and the runs started at one-minute loads of
0.22 to 1.41. C, over `baseline`, mean of the two passes (16 threads / 1):

| Case | native-nounroll | native-generic | v3-nounroll | v3-nativetune |
|---|---:|---:|---:|---:|
| matmul 256^3 | 0.94 / 0.68 | 0.56 / 0.50 | 0.57 / 0.47 | 0.94 / 0.68 |
| matmul 512^3 | 0.83 / 0.73 | 0.57 / 0.60 | 0.59 / 0.59 | 0.83 / 0.72 |
| matmul 1024^3 | 0.91 / 0.81 | 0.79 / 0.79 | 0.72 / 0.72 | 0.92 / 0.80 |
| matmul 64x256x512 | 0.91 / 0.71 | 0.50 / 0.52 | 0.49 / 0.52 | 0.91 / 0.71 |
| relu(x @ w + b) | 0.88 / 0.88 | 0.73 / 0.81 | 0.72 / 0.78 | 0.88 / 0.88 |
| attention QK^T | 0.81 / 0.83 | 0.61 / 0.81 | 0.83 / 0.86 | 0.61 / 0.82 |
| transformer forward | 1.01 / 0.82 | 0.92 / 0.72 | 0.92 / 0.73 | 1.00 / 0.84 |
| transformer step | 0.99 / 0.84 | 0.93 / 0.77 | 0.94 / 0.80 | 0.97 / 0.83 |

On the two-row matmuls the tuning decides it, not the instruction set:
`native-generic` and `v3-nounroll`, both tuned generically, ran within 0.07 of
each other, and `native-nounroll` and `v3-nativetune`, both tuned for Alder
Lake, within 0.01. `native-generic` ran them in 0.55 to 0.98 of
`native-nounroll`'s time (256^3 at 16 threads: 0.56 of `baseline` against
0.94), and the step at 0.93 against 0.99 on 16 threads and 0.77 against 0.84
on one. Attention QK^T, whose products take one row, follows neither, as in
"Tuning". So without
AVX-512 C compiles with `-march=native -mtune=generic -fno-unroll-loops`
(`c_target_args`). With AVX-512 it keeps native tuning: on the Ryzen generic
tuning ran 512^3 and 1024^3 4 to 8% slower ("Tuning").

### Two rows on the i7-12700

The same sweep timed the shipped flags at both plans on the i7, two rows of
lanes at `a1bd3e8` (`i7-12700/nounroll-*`) and one at `fedca38`
(`i7-12700/tune-*`). The matmul stages' plans differ only in the second row
(`unroll(0,32)+split(0,s)+unroll(0,2)` against `unroll(0,32)`). Milliseconds,
mean of two passes:

| Case | 1 thread, two rows | 1 thread, one row | 16 threads, two rows | 16 threads, one row |
|---|---:|---:|---:|---:|
| matmul 256^3 | 0.620 | 0.735 | 0.102 | 0.096 |
| matmul 512^3 | 5.13 | 7.63 | 0.725 | 0.885 |
| matmul 1024^3 | 57.8 | 101.0 | 9.28 | 13.39 |
| relu(x @ w + b) | 24.6 | 53.5 | 3.56 | 7.53 |
| attention PV | 7.28 | 9.08 | 1.09 | 0.785 |
| attention QK^T | 8.28 | 9.56 | 1.16 | 0.900 |
| softmax(QK^T/8)V | 29.7 | 27.9 | 4.30 | 4.10 |
| transformer forward | 1.78 | 1.66 | 0.617 | 0.573 |
| transformer step | 5.10 | 4.78 | 2.13 | 2.08 |

The one-row rule of `5bd023f` (`cpu_two_matmul_rows`, from the lanes sweep in
`../2026-11-22-clang-defaults`) makes the transformer 6% faster on one thread
and 2% on 16 here. It makes the large 2-D matmuls 1.5 to 2.2 times as slow on
one thread. The lanes sweep agrees on those (two rows at 0.73 of one row's time
at 512^3 and 0.64 at 1024^3) but not on the attention shapes, where it timed
two rows slower. From this, `cpu_two_matmul_rows` now takes two rows on such a
host from K x N = 65,536 (`../2026-11-22-clang-defaults`, "Second CPU", and
`../2026-11-23-two-rows-vs-main`).

## Files

| File | Holds |
|---|---|
| `march_sweep.cpp`, `run_passes.sh` | the program and the passes |
| `cpu{16,1}-pass{1,2}.csv`, `*.log`, `passes.log` | the main passes |
| `unroll-cpu{16,1}-pass{1,2}.csv` | `native` against `native-nounroll` |
| `analyze.py`, `analysis.md`, `unroll-analysis.md` | ratios per case |
| `i7-12700/` | the i7-12700's main passes, `passes.log` and `analysis.md` |
| `i7-12700/nounroll-*` | the i7-12700's `native-nounroll` passes, their `passes.log` and analysis |
| `tune-*`, `i7-12700/tune-*` | the tuning sweep on each CPU, with the i7's `tune-passes.log` |
| `i7-12700/tune2-*` | the i7's tuning sweep with two rows, at `0c680ae` |
