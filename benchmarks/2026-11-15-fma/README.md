# FMA against today's strict kernels

Measured for #99: would contracting a multiply and an add into one fused
multiply-add (FMA) make today's `Default` plans faster? It would not by enough
to pay for a new rounding contract. FMA's best gain was 6.5%, on a CUDA
256x256x256 matmul. It gained 2.3% to 5.3% on the larger CUDA matmuls, the
attention products and an MLP layer. It gained at most 3.6% on any C or LLVM
case, and it made the C matmuls 5% to 38% slower.

## Conditions

- Ryzen 7 7800X3D (Zen 4, 16 threads), RTX 5070 (driver 595.99.02), Linux.
- intellect at `3ca1ea6`, Release build. GCC 15.2.0 for C, clang 21.1.8 for
  LLVM IR, NVRTC 12.8.
- Every case runs the plan `Default` picks. The `plan` column of the CSVs
  records each compute stage's schedule: `unroll(0,32)` for every CPU matmul,
  `group(1,8)` for the CPU sums, and the 64x64 tile
  (`local(0,16)+unroll(0,4)+local(3,16)+unroll(3,4)+share(6,16)`) for the CUDA
  matmuls from 512, as in the CSVs.
- Times are medians of 7 samples after one warm-up, the variant order rotating
  each sample. A CPU sample is the wall time of `reps` `run_into` calls,
  sized to about 20 ms. A CUDA sample is one GPU-event pair around
  `run_batched_into`.
- Two passes of each device, rounds fixed beforehand. Each run held
  `/tmp/intellect-quiet.lock` exclusively, so no cooperating build, test or
  benchmark overlapped it, and each CUDA run also held the GPU lock. The
  `other_cpus` column is the CPU time other processes used during the timed
  loop, in cores. It stayed under 0.3 in the first passes and reached 1 to 2.1
  in some rows of the second, which agree with the first within 4% except
  where the table says otherwise.

## Variants

Each variant compiles the same generated source.

- **today** is the JIT as it ships: `-O2 -fno-fast-math -ffp-contract=off`,
  with no `-march`, so x86-64's base ISA (SSE2), or NVRTC with `--fmad=false`.
- **native** (CPU only) adds `-march=native` (AVX-512 here) and nothing else.
  The base ISA has no FMA instruction, so FMA's own share on the CPU is
  `fma/native`.
- **fma** adds `-march=native -ffp-contract=fast`. Two compiler details shaped
  it:
  - GCC's `znver4` tuning declines to fuse accumulator chains up to 256 bits
    wide (`--param=avoid-fma-max-bits=256`), because an FMA's latency is
    longer than an add's on this CPU. The C variant sets the parameter to 0
    to measure FMA rather than GCC's tuning. Even so, GCC at `-O2` leaves the
    vectorized row dot unfused, so FMA changes no C row dot output.
  - clang ignores `-ffp-contract` for LLVM IR input (0 `vfmadd` with it on a
    64x64 matmul, 16 with the IR's `fmul` and `fadd` marked `contract`). The
    LLVM variant marks them `contract`, which is how an LLVM FMA mode would
    emit it.
  - On CUDA, every `__fadd_rn` of a `__fmul_rn` product becomes `__fmaf_rn`.

Every timed batch alternates two input sets into a NaN-poisoned output and
must equal that variant's first output for its set bit for bit. Every first
output must be finite, so a kernel that writes nothing fails. `native` must
equal `today` bit for bit, and it does on every case. A fusable case must
change some outputs under `fma`, or the program fails, except the C row dot,
which must change none.

## Results

FMA's own share of the time, as the mean of the two passes (each pass in
parentheses). Below 1 is faster. `analyze.py` prints every column.

| Case | CUDA fma/today | C fma/native, 16 threads | C, 1 thread | LLVM fma/native, 16 threads | LLVM, 1 thread |
|---|---|---|---|---|---|
| matmul 256^3 | 0.935 (0.935/0.935) | 1.073 | 1.125 | 0.999 | 0.988 |
| matmul 512^3 | 0.947 (0.946/0.947) | 1.116 | 1.155 | 1.004 | 1.009 |
| matmul 1024^3 | 0.965 (0.967/0.963) | 1.120 (1.161/1.079) | 1.053 | 1.011 | 1.014 |
| matmul 2048^3 | 0.974 (0.971/0.976) | | | | |
| attention QK^T 12x512x64x512 | 0.961 | 1.219 | 1.382 | 1.164 | 1.167 |
| attention PV 12x512x512x64 | 0.960 | 0.977 | 0.992 | 0.990 | 0.989 |
| softmax(QK^T/8)V 12x512x64 | 0.977 | 1.065 | 1.106 | 0.990 | 1.009 (1.034/0.985) |
| relu(x @ w + b) 512x1024x1024 | 0.977 | 1.015 (0.994/1.037) | 0.964 | 1.071 | 1.071 |
| row dot sum(x * y, 1) 4096x4096 | 1.000 | unfused | unfused | 0.986 | 0.989 |
| row sum sum(x, 1) 4096x4096 | 1.000 | no products | no products | 0.999 | 0.992 |
| x * y + z, 16M elements | 1.000 | 0.998 | 0.991 | 0.986 | 0.981 |

Today's CUDA times were 0.0156, 0.0421, 0.232 and 1.64 ms for the four
matmuls. On 2026-11-05, with the 16x16 tile, `--fmad=true` changed matmul 512
and 1024 by -0.20% and -0.21% (#7). Register blocking raised FMA's share to
the numbers above, but not past 7%.

FMA changed 72% to 89% of matmul outputs. It did not make them measurably
more accurate. Against a float64 reference, the largest error of the 1024^3
matmul fell from 7.87e-5 to 6.75e-5 and that of the 2048^3 matmul rose from
1.60e-4 to 1.68e-4. Mean errors moved by 4.3% or less.

## What limits it

**CUDA.** `sass_counts.py` compiles the 1024^3 tile (`tile.cpp`) as the
runtime does and counts its instructions. Per 16-step k tile and thread, FMA
turns 256 `FMUL` and 256 `FADD` into 256 `FFMA`. The 64 `LDS`, 16 `LDS.128`,
8 `LDG`, 8 `STS` and 2 barriers stay. So FMA halved the FP instructions, and
the run got 3.5% faster. At 2048^3 today runs 10.5 TFLOP/s. Without FMA each
flop is one FP32 lane operation, against 15.4 T lane operations per second at
48 SMs x 128 lanes x the 2.51 GHz rated boost clock. So the FP pipes were
about 68% busy before FMA (inferred from the rated clock). The rest of the
time goes to the tile's shared-memory loads and its unoverlapped global loads
between barriers (inferred; Nsight Compute is not installed here to confirm).
FMA cannot shorten those.

**CPU.** At `-march=native` GCC keeps a C matmul block's 32 accumulators in two
zmm registers, so each k step waits on two dependent chains: 2 `vaddps` and 2
`vmulps` today, 2 `vfmadd231ps` with FMA (`gcc -S` on `tile.cpp`'s C source).
Zen 4 runs multiplies and adds on separate pipes, so splitting them costs no
throughput, while FMA's latency is 4 cycles to an add's 3 (AMD's published
latencies). One more cycle per k step predicts 1.14x the time at 256^3 on one
thread; it measured 1.125. That is also why GCC's own tuning avoids these
chains. LLVM's matmul is not bound by the chain: it runs 6 to 8 times slower
than C at 16 threads, because LLVM kernels run whole on the calling thread.
FMA left it within 1.5%; what limits its single-threaded loop was not
measured.

## `-march=native` on its own

`native/today` is not FMA, but the sweep measured it, and it gives the same
bits. It is no free win either: it took 0.68 to 0.78 of today's time on the C
256^3 matmul, attention PV and MLP layer, and 1.2 to 2.9 times today's time on
the C 1024^3 matmul, the C row sum, the C row dot at one thread, and the LLVM
512^3 and 1024^3 matmuls and MLP layer. One case also moved between sessions: the C attention
QK^T at 16 threads took 0.635 of today's time in an earlier CPU run of this
sweep, against 0.877 here. It needs its own measurement before any change.

## Decision

The threshold, fixed before the passes: FMA earns a mode only if it makes a
matmul-shaped case (matmul from 512, attention, the MLP layer) at least 10%
faster in both passes on some backend. Below that, a third rounding contract,
FMA-matched references for every product-sum, and a search that must keep
plans in one mode's bits cost more than the speed. No case reached 10%, so no
mode enables FMA, and the docs keep "without FMA".

Revisit if a CUDA tile becomes FP-issue bound, for example with
double-buffered tile loads and wider shared loads. `sass_counts.py` and the
FP-pipe arithmetic above tell when.

## Files

| File | What |
|---|---|
| `fma_sweep.cpp` | the sweep; run with `--device cpu --threads N` or `--device cuda` |
| `run_passes.sh` | the passes under the machine locks; `DEVICES=cpu` or `cuda` selects one |
| `passes.log` | each run's exit status and load average |
| `cpu16-pass*.csv`, `cpu1-pass*.csv`, `cuda-pass*.csv` | the passes |
| `analyze.py` | prints the tables |
| `tile.cpp`, `sass_counts.py` | the CUDA instruction counts |

The first CPU run stopped at the row dot, which GCC never fused. Its rows are
not used. The sweep then gained the `avoid-fma-max-bits` parameter and the
unfused C row dot, and both CPU passes ran again. The CUDA passes ran before
that change and use the same CUDA code.
