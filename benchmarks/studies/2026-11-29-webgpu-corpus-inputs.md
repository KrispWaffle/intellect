# Corpus inputs and a fused conv2d sum on WebGPU

Measured for #228. `webgpu.hardware` failed `conv2d_padded_bias` in every
build whose tests clang compiled, and passed in every build that GCC compiled.
Two facts explain it. The numeric corpus drew its random inputs in an order
the C++ compiler picks, so GCC and clang tested different numbers. With
clang's numbers, output 147 of that case is a sum that cancels, and the RTX
3060 Ti's shader compiler fuses its products into the sum. Neither side
computes it wrongly.

## Conditions

- Intel Core i7-12700, RTX 3060 Ti (driver 575.57.08, Vulkan), Linux 6.8.
  Dawn from `scripts/fetch_dawn.py`, dated 2026-11-08.
- Debug builds of `6d54631e` (main) and of the fix, by clang 18.1.3 with CUDA
  off and on, and by GCC 13.3.0 with CUDA off. clang 18.1.3 compiles the JIT's
  kernels in all of them. CUDA is NVRTC 12.9.86.
- The program and raw outputs are on the study branch
  `bench/2026-11-29-webgpu-corpus-inputs`, folder
  `benchmarks/2026-11-29-webgpu-corpus-inputs`. `run.sh BUILD_DIR LABEL`
  builds that tree's `intellect` CLI, which compiles `corpus_bits.cpp` with
  the tree's own C++ compiler and `-ffp-contract=off`, so the corpus draws its
  inputs as that tree's tests do. It writes the bits of output 147, each
  corpus case's worst output against its allowance, and the tree's compiler
  and GPU. `corpus_bits.cpp inputs` prints a digest of every case's input
  bits. `unsequenced_draws.py` lists the calls in `tests/` that draw from one
  generator in two unsequenced operands.

## The 2026-11-27 pass

The full suite that passed on user1pc at `01543fec` configured
`cmake --preset debug` without `CMAKE_CXX_COMPILER`, so `/usr/bin/c++`, GCC
13.3, built the library and the tests, and clang 18.1.3 only compiled JIT
kernels. No test binary built by clang had passed `webgpu.hardware` on this
machine. A clang build of main fails with CUDA off and with CUDA on.

## Inputs by compiler

`conv_case("padded_bias", ..., r({2, 3, 4, 5}), r({4, 3, 3, 3}), true)`
drew x and w from one `HostRandom` as two arguments of one call. GCC
evaluates the arguments right to left and clang left to right. On main the
input digests of 21 of the 583 cases in the numeric and strict schedule
corpora differ between the GCC and clang builds: the nine random `conv2d_*`
cases and the twelve random `strict_matmul_*` cases. With the fix every
digest is equal, and the clang build's digests are main's.

## Output 147

Batch 1, filter 3, row 1, column 2 sums 27 products. Their magnitudes add up
to 121150, the largest partial sum is 28393, and the bias is -113.14.

| Value | clang build (fix and main) | GCC build of main |
| --- | --- | --- |
| host reference | `c31f9c9a` -159.611725 | `c59f124b` -5090.286621 |
| sequential float sum, then bias | `c31f9c9a` -159.611725 | `c59f124b` -5090.286621 |
| sequential `fma(x, w, acc)`, then bias | `c31f9d1c` -159.613708 | `c59f124a` -5090.286133 |
| double sum of exact products, then bias | `c31f9cd8` -159.612671 | `c59f124b` -5090.286621 |
| WebGPU baseline and default | `c31f9d1c` -159.613708 | `c59f124a` -5090.286133 |
| CUDA baseline and default | `c31f9c9a` -159.611725 | not built |
| allowance `1e-6 + 1e-5 \|want\|` | 0.0016 | 0.0509 |
| \|WebGPU - reference\| | 0.00198 | 0.00049 |
| bound `2 gamma_29 (sum \|x w\| + \|bias\|)` | 0.419 | 0.354 |

The clang build with CUDA on gives the same bits as with CUDA off, and the
GCC build of the fix gives the clang column.

- The GPU computes the reference's order with each product fused into the
  sum. The WGSL is a plain `acc = acc + x * w` loop, and WGSL lets the shader
  compiler fuse it.
- The host reference rounds each product before adding it: its product is
  `volatile`, and `numeric_cases.cpp` builds with `-ffp-contract=off`.
- The exact sum lies between the two. The 1e-5 relative allowance does not
  fit a sum whose result is 0.13% of its terms' magnitudes. The bound that any
  two orders of a float32 sum share does, as `docs/performance.md` and the GPU
  graph fuzzer's convolution rule (`docs/testing.md`) state.
- CUDA computes the host's bits, because NVRTC runs with `--fmad=false`.

## Margins

Each case's worst output over its allowance `1e-6 + 1e-5 |want|`, or `1e-4`
relative after a math function. Above 1 fails unless the case is a documented
difference. These are the cases that are not documented, or are documented as
`Cancelling` (relative tolerance 1e-3), from 0.15 up; every other case stays
below 0.12.

| Case | clang build | GCC build of main | Documented |
| --- | --- | --- | --- |
| conv2d_lanes_8 | 5.188 | 2.687 | Cancelling |
| conv2d_padded_bias | 1.242 | 0.103 | FusedSums with the fix |
| conv2d_pool_view | 1.210 | 1.210 | Cancelling |
| conv2d_lanes_6_columns | 0.422 | 6.088 | Cancelling |
| conv2d_lanes_4_groups | 0.383 | 6.476 | Cancelling |
| conv2d_groups | 0.345 | 1.639 | Cancelling |
| conv2d_stride_dilation | 0.034 | 0.856 | no |
| composed_reduce_of_broadcast | 0.198 | 0.198 | no |
| matmul_batch_broadcast | 0.197 | 0.197 | no |
| bcast_chain | 0.155 | 0.155 | no |

With GCC's old inputs `conv2d_stride_dilation` passed at 0.856 of its
allowance. With the inputs every build now draws, the largest undocumented
case is 0.198. Output 147 of `conv2d_padded_bias` lies at 0.005 of its
bound.

## The RTX 5070

The same program ran on anja: RTX 5070 (driver 595.99.02, Vulkan), Dawn of
2026-11-08, debug builds of the fix by clang 21.1.8 and by GCC 15.2.0 with
CUDA on. Its raw outputs are on the branch `data/handback-228-anja`.

- Output 147 has the bits of the clang column above in both builds, including
  WebGPU's `c31f9d1c` and CUDA's `c31f9c9a`: the RTX 5070's shader compiler
  fuses the sum the same way.
- Every input digest equals user1pc's, in both builds.
- The margins of the conv2d cases equal user1pc's. The largest undocumented
  case is `log_softmax_rows`, at 0.414 of its math-function allowance.
- `ctest -L '^(webgpu|cuda|nerve)$'` ran 68 tests in each build.
  `webgpu.hardware` passed. `webgpu.pages` and `webgpu.browser` failed because
  the configure line named no Chromium while requiring the WebGPU tests;
  rerun with `INTELLECT_CHROMIUM` configured, both passed in each build.
  `nn.pytorch_optimizers.cuda` skipped, because the configure line named no
  torch.

## Ruled out

- FMA contraction in the host reference: its products are `volatile` and its
  file is strict.
- The CUDA switch, Dawn, the driver, a stale build tree and #216's readback
  change: a fresh clang tree of today's main fails with CUDA off and on, and
  the WebGPU bits are equal in every build.
