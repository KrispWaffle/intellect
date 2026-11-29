# Tensor cores against today's CUDA matmul tile

Measured for #100: would running CUDA matmuls on tensor cores make them faster
enough to pay for a new numerical contract? Not on this evidence. In
today's 64x64 tile, TF32 made the 1024^3 and 2048^3 matmuls and the attention
PV product 1.44x to 1.52x faster, but the attention QK^T product, whose K is
64, only 1.20x. Half precision was 1.14x faster than TF32 at 1024^3. The
decision rule, fixed before the recorded passes, asked for at least 1.33x on
every case. So no mode runs matmuls on tensor cores, and the card closes with
these numbers. TF32's largest error was 135 to 600 times today's: 4.3e-5
to 2.2e-4 of `sum_k |a b|`, against today's 3.1e-7 to 3.8e-7.

## How generated code reaches tensor cores

NVRTC compiles intellect's CUDA with `--gpu-architecture=compute_XX
--fmad=false --ftz=false --prec-div=true --std=c++11` and no include path
(`src/backends/cuda/jit.cpp`). A ten-line probe of each route under exactly
those options, with NVRTC 12.9:

- **`nvcuda::wmma` does not compile.** It needs `#include <mma.h>`, and NVRTC
  12.9 has no built-in headers: the include fails with `could not open source
  file "mma.h" (no directories in search list)`. With
  `-I/usr/local/cuda/include` it compiles, but the runtime would then need the
  toolkit's headers, which today it does not. NVRTC bundles `mma.h` only from
  CUDA 13.3, and even then they must be installed and passed with `-I`
  ([NVRTC 13.5](https://docs.nvidia.com/cuda/nvrtc/index.html), section 12,
  Bundled Headers).
- **Inline PTX `mma.sync` compiles** with no header, for every target from
  compute_70 to compute_120. NVRTC passes the instruction through unchecked:
  a compute_75 module containing a tf32 `mma` compiles, then fails at
  `cuModuleLoadDataEx` with `CUDA_ERROR_INVALID_PTX` and `Feature '.tf32'
  requires .target sm_80 or higher`. So a tensor-core path must check the
  compute target itself, before it compiles.

The prototype therefore uses inline PTX: `mma.sync.aligned.m16n8k8.row.col.
f32.tf32.tf32.f32` and `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`.

## What NVIDIA's documentation says

The card's claims were written from memory. Checked against these sources:

- **Inputs and targets.** `mma.sync` multiplies f16, bf16, tf32, f64 and
  integer types; tf32 and bf16 accumulate only into f32. tf32 m16n8k8, bf16
  and f16 m16n8k16 need sm_80; f16 m16n8k8 needs sm_75
  ([PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html),
  9.7.16.2 Matrix Data-types and 9.7.16.5.14 mma, Target ISA Notes). The
  float32-to-tf32 and float32-to-f16x2 conversions also need sm_80 (9.7.10.24
  cvt).
- **TF32.** "the same range as .f32 and reduced precision (>=10 bits). The
  internal layout of tf32 format is implementation defined" (PTX ISA 5.2.3).
  NVIDIA's Ampere whitepaper gives "an 8-bit exponent (same as FP32), 10-bit
  mantissa (same precision as FP16) and 1 sign-bit"
  ([GA102 whitepaper](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf),
  p. 25). `cvt.rna.tf32.f32` rounds to nearest, ties away from zero. So TF32
  drops 13 of float32's 23 mantissa bits, and each operand carries a relative
  error of up to 2^-11.
- **Order and rounding inside an mma.** "Accumulation of the intermediate
  values is performed with at least single precision. The accumulation order,
  rounding, and handling of subnormal inputs are unspecified" (PTX ISA
  9.7.16.5.14, Precision and rounding). No document promises the same bits on
  another GPU, so neither `Baseline`'s bits nor `--ftz=false` hold inside an
  mma.
- **Fragments.** m16n8k8 tf32 and m16n8k16 f16 fragment layouts are PTX ISA
  figures 75, 78, 80, 82, 84 and 86. The prototype follows them; its error
  check below fails for a wrong layout.
- **Throughput.** On GeForce Ampere, dense TF32 tensor throughput equals plain
  FP32 throughput (the whitepaper's RTX 3070 table: 20.3 TFLOPS each), and f16
  or bf16 with f32 accumulation is twice that. On the RTX 3060 Ti (38 SMs,
  1.665 GHz rated boost) that is 16.2 TFLOP/s for FP32 with FMA and for TF32,
  and 32.4 for f16 (computed from the whitepaper's per-SM rates; NVIDIA
  publishes none for this card). intellect computes without FMA, a multiply
  and an add per product, so its own float32 ceiling is 8.1 TFLOP/s.

## Conditions

- RTX 3060 Ti (GA104, sm_86, 38 SMs), driver 575.57.08, CUDA 12.9 (NVRTC
  12.9, cuBLAS 12.9.1), Intel Core i7-12700, Linux 6.8.
- intellect at `fee5c53`, Release build, configured with
  `-DINTELLECT_ENABLE_CUDA=ON`.
- One GPU. The second machine's RTX 5070 was busy for the day of this
  measurement. To repeat it there, or on any CUDA GPU of sm_80 or newer:

  ```sh
  cmake --preset release -DINTELLECT_ENABLE_CUDA=ON
  cmake --build --preset release --parallel 4 --target intellect
  INTELLECT=$PWD/build/release/intellect benchmarks/2026-11-16-tensor-cores/run_passes.sh
  python3 benchmarks/2026-11-16-tensor-cores/analyze.py
  ```

  On another architecture, set `ARCH` for `sass_counts.py`.

## The prototype

`tc_sweep.cpp` generates each case with `Default`, which picks the 64x64
register tile, `shared_tile(stage, 4)`, for all four. It checks that plan.
Each variant is that source with two pieces replaced, compiled and launched
by `CudaJitKernel` with the same grid, block, buffers and copies:

- the 16-step product loop of each shared chunk becomes `mma.sync` on the
  tiles already in shared memory: the block's 8 warps each own 16 rows and
  32 columns of the 64x64 tile, as four 16x8 mma tiles;
- the 16 per-thread stores become the stores of the mma accumulator layout.

`kernels/` holds the 1024^3 sources and the QK^T tf32 source, written by
`tc_sweep.cpp --dump`.

## Variants

- **today** is the source `Default` generates: float32 products and adds in
  ascending K, without FMA.
- **tf32** rounds each operand with `cvt.rna.tf32.f32` as it reads it from
  shared memory, and runs `m16n8k8` tf32 mma instructions.
- **tf32_copy** rounds each element once, as the block copies it into shared
  memory, and passes the rounded bits to the same mma instructions. It must
  equal tf32 bit for bit, and does.
- **half** rounds each operand pair with `cvt.rn.f16x2.f32` and runs
  `m16n8k16` f16 mma instructions with float32 accumulation.
- **cublas_fp32**, **cublas_tf32** and **cublas_half** (`cublas_ceiling.cu`)
  are what NVIDIA's own library reaches on the same shapes: float32 with FMA
  and TF32 disallowed (`CUBLAS_COMPUTE_32F_PEDANTIC`), TF32, and half inputs
  converted beforehand. They are a ceiling, not something intellect calls.

The four cases are the card's 1024^3 matmul, a 2048^3 matmul, and the two
products of attention with 12 heads, 512 tokens and a head width of 64:
`QK^T`, which reads K through a transposing view, and `PV`. Inputs are
uniform in [-1, 1].

## Measurement

Times are medians of 7 samples after one warm-up, the variant order rotating
each sample. A sample is one GPU-event pair around `run_batched_into` of
enough repetitions for about 20 ms. Before timing, each variant runs once
per input set through `run_device` into a device output filled with NaN,
which must come back finite; the first case also checks that a tf32 kernel
without its last store fails this. Samples alternate the two input sets,
and each must equal that variant's checked output for its set bit for bit.
Every variant except today must change some of today's bits. Every variant's
largest error divided by `sum_k |a b|` must stay under 2^-8, which a wrong
fragment layout breaks.

`cublas_ceiling.cu` fills its device output with NaN before each checked call
and each timed batch. Every output of a checked call must be within 2^-8 of
`sum_k |a b|` of a float64 reference, and every timed batch must compare
equal to its variant's checked output. A skipped call, and on the attention
shapes a call of one batch, must fail that check.

`run_passes.sh` ran one warm-up and then two passes, rounds fixed beforehand,
under the machine's quiet lock (held exclusively) and the GPU lock, and only
when no `cmake`, `ninja`, `ctest`, `cc1plus` or `clang` ran and no other
process used the GPU. `passes.log` has each run's exit status and load. The
clock it records was read after each run, so it is not the clock during it.
These passes replaced a first recording whose unwritten-output check missed
what `run_batched_into` downloads over. Its intellect times were within
1.7% of these, its cuBLAS times within 6.3%, and its errors the same.

## Results

Each variant's time over today's, the mean of the two passes (each pass in
parentheses). Below 1 is faster.

| Case | today ms | tf32 | tf32_copy | half |
|---|---:|---:|---:|---:|
| matmul 1024^3 | 0.4484 | 0.675 (0.675/0.675) | 0.671 (0.673/0.668) | 0.591 (0.592/0.590) |
| matmul 2048^3 | 3.350 | 0.659 (0.659/0.659) | 0.662 (0.662/0.662) | 0.577 (0.577/0.577) |
| attention QK^T 12x512x64x512 | 0.09238 | 0.831 (0.832/0.831) | 0.888 (0.888/0.888) | 0.819 (0.819/0.819) |
| attention PV 12x512x512x64 | 0.1055 | 0.694 (0.694/0.694) | 0.732 (0.732/0.732) | 0.649 (0.648/0.649) |

The same runs in TFLOP/s, with cuBLAS beside them:

| Case | today | tf32 | half | cublas_fp32 | cublas_tf32 | cublas_half |
|---|---:|---:|---:|---:|---:|---:|
| matmul 1024^3 | 4.79 | 7.09 | 8.11 | 9.22 | 12.54 | 24.16 |
| matmul 2048^3 | 5.13 | 7.78 | 8.88 | 9.91 | 14.99 | 30.48 |
| attention QK^T 12x512x64x512 | 4.36 | 5.24 | 5.32 | 5.90 | 6.48 | 10.62 |
| attention PV 12x512x512x64 | 3.82 | 5.50 | 5.88 | 3.33 | 7.69 | 13.28 |

Errors against a float64 reference. `max rel` divides by the exact output,
so outputs near 0 dominate it; `max scaled` divides by `sum_k |a b|`, the
scale of a dot product's rounding error, and is the column a test bound
would use. `changed` is the share of outputs whose bits differ from today's.
The two passes give the same errors.

| Case | Variant | changed | max abs | max rel | max scaled | mean abs |
|---|---|---:|---:|---:|---:|---:|
| matmul 1024^3 | today | 0 | 7.87e-05 | 0.0872 | 3.11e-07 | 4.32e-06 |
| matmul 1024^3 | tf32 | 99.99% | 0.0139 | 105 | 5.45e-05 | 0.00222 |
| matmul 1024^3 | half | 99.99% | 0.0139 | 105 | 5.45e-05 | 0.00222 |
| matmul 2048^3 | today | 0 | 0.00016 | 1.28 | 3.21e-07 | 8.59e-06 |
| matmul 2048^3 | tf32 | 99.99% | 0.0217 | 791 | 4.34e-05 | 0.00314 |
| matmul 2048^3 | half | 99.99% | 0.0217 | 753 | 4.32e-05 | 0.00314 |
| attention QK^T | today | 0 | 4.99e-06 | 0.144 | 3.61e-07 | 2.82e-07 |
| attention QK^T | tf32 | 99.99% | 0.00367 | 1.8e+03 | 2.18e-04 | 5.53e-04 |
| attention QK^T | half | 99.99% | 0.00367 | 1.8e+03 | 2.18e-04 | 5.53e-04 |
| attention PV | today | 0 | 4.96e-05 | 0.0405 | 3.77e-07 | 2.16e-06 |
| attention PV | tf32 | 99.99% | 0.00986 | 25.2 | 7.38e-05 | 0.00157 |
| attention PV | half | 99.99% | 0.00986 | 25.3 | 7.38e-05 | 0.00157 |

tf32 and half err alike here because both keep 10 mantissa bits and inputs
in [-1, 1] stay inside half's range. Half rounds a value of 65520 or more to
infinity (its largest finite value is 65504) and loses precision below
6.1e-5, where tf32 keeps float32's range.

## What limits it

Instruction counts of the 1024^3 kernels (`sass_counts.py`, NVRTC with the
runtime's options, then `ptxas` for sm_86). The chunk loop's body appears
once, so the counts are per 16-step chunk and thread, plus the setup and
stores:

| Kernel | FP or mma | LDS | LDG, STS, BAR | All |
|---|---|---:|---|---:|
| today | 256 FMUL, 256 FADD | 64 + 16 LDS.128 | 8, 8, 2 | 696 |
| tf32 | 8 HMMA.1688 | 24 | 8, 8, 2 | 232 |
| tf32_copy | 8 HMMA.1688 | 24 | 8, 8, 2 | 200 |
| half | 4 HMMA.16816, 12 F2FP.PACK | 16 + 4 LDS.64 | 8, 8, 2 | 184 |

**The large matmuls and PV.** tf32 and half issue a third of today's
instructions, but run at 0.58 to 0.69 of its time, at 5.5 to 8.9
TFLOP/s against a 16.2 (tf32) or 32.4 (half) TFLOP/s ceiling at the rated
clock. Three measurements say the mma instructions are not what limits them:

- tf32_copy drops the per-read rounding (32 fewer instructions) and runs no
  faster;
- half has twice tf32's tensor throughput and half its mma instructions, and
  gains only 14% over it;
- cuBLAS reaches 15.0 TFLOP/s with TF32 and 30.5 with half at 2048^3, so the
  hardware does.

What limits them instead was not measured: Nsight Compute needs root on
this machine (`RmProfilingAdminOnly: 1`). The likely cause, a hypothesis from
the source, is what the tile shares with today: each chunk loads 8 KiB from
global memory, stores it to shared memory and waits at two barriers, and no
load is in flight while the mma runs. cuBLAS kernels are known to overlap the
next chunk's loads with the current chunk's math, which would explain their
lead, but that is not checked here either. The FMA measurement
(`benchmarks/2026-11-15-fma`) reached the same hypothesis for today's strict
tile.

**QK^T.** With K = 64 each block runs 4 chunks, so the math is a smaller
share of its time. Its output is 12.6 MB and its operands 3.1 MB, which
take at least 0.035 ms at the card's 448 GB/s (7001 MHz GDDR6 on a 256-bit
bus), 38% of today's time. That is a floor: blocks read each operand row
more than once, and how much of that the L2 cache serves was not measured.
What is measured is that cuBLAS gains little there too: TF32 makes its
QK^T only 1.10x faster than its own float32.

## Decision

The rule, written down on 2026-11-16 at 00:02 PST before the recorded
passes: TF32 earns an opt-in if, in both passes, it takes at most 0.75 of
today's time on the 1024^3 matmul and on both attention products. Half earns
its own mode only if it takes at most 0.67 of tf32's time on the same cases.
One unrecorded smoke run of the 1024^3 case (tf32 0.65, half 0.60) came
before the rule, and one of all four cases, after it, while fixing the QK^T
layout. tf32_copy was added after the rule, to check whether rounding
limited tf32. It did not change the decision.

The reasons for 0.75:

- FMA's threshold for a third rounding contract was 10% (#99). TF32's
  contract costs more: largest errors 135 to 600 times today's, a result that depends
  on the GPU because the mma's order and rounding are unspecified, sm_80 or
  newer only, a second matmul inner loop in the CUDA renderer, a verifier
  rule and tests with tolerances. So it must gain several times 10%.
- Today's strict float32 issues a multiply and an add per product, and on
  GeForce Ampere TF32's tensor throughput equals float32 with FMA. So 2x is
  TF32's arithmetic ceiling over today's tile, and 0.75 asks for 1.33x of
  that 2x.

TF32 met it on the 1024^3 matmul (0.675) and PV (0.694), and missed it on
QK^T (0.832 and 0.831). Half took 0.876 of tf32's time at 1024^3. Neither
earns a mode. The measured part of why: the tensor-core variants leave half
of TF32's throughput unused on the large products, and cuBLAS gains little
from TF32 on QK^T. The hypothesis is that the tile's unoverlapped chunk
loads limit the first and memory traffic the second.

Revisit when a CUDA tile overlaps its chunk loads with its math, for example
with double-buffered copies. That would speed up today's strict tile as well,
so run `tc_sweep.cpp` against it again, with this rule.

## Files

| File | What |
|---|---|
| `tc_sweep.cpp` | the prototype and its sweep; `--case 1024`, `--dump DIR` |
| `cublas_ceiling.cu` | cuBLAS on the same shapes |
| `run_passes.sh` | the warm-up and both passes under the machine's locks |
| `pass1.csv`, `pass2.csv`, `cublas-pass*.csv`, `pass*.log`, `passes.log` | the passes |
| `analyze.py` | prints the tables and checks that both passes give the same errors |
| `sass_counts.py` | the instruction counts |
| `kernels/` | the 1024^3 sources of every variant and the QK^T tf32 source |
