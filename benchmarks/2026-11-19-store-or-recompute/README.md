# Store or recompute (#103, #163)

The measurements behind the planner's rule for when a plan stores a value its
loops would evaluate more than once per element and when it evaluates the
value in every reader
([stored and recomputed values](../../docs/performance.md#stored-and-recomputed-values)).

Machine: anja, Ryzen 7 7800X3D (8 cores, 16 threads), 29 GB RAM, RTX 5070
(driver 595), GCC 15.2 for C, clang 21 for LLVM, release builds. Every timing
ran under the machine's quiet lock held exclusively, and the GPU lock for
CUDA and WebGPU, with the CUDA driver cache warm.

## Files

| File | What it does |
| --- | --- |
| `reread.cpp` | times `sum(W * f(g, u), {1})` with the value `f` stored against evaluated in the sum, on one backend and schedule, and checks both give the same bits. With a seventh argument J it times the layout of a 1x1 convolution instead. One of the two is the planner's own plan, the other that plan with the value's stage added or removed and every stage rescheduled by the planner's recipe, so it runs against any build |
| `sweep_reread.sh` | runs `reread.cpp` over value kinds and shapes for one backend and schedule |
| `analyze.py`, `analyze.txt` | score main's rule and the cost rule at several thresholds against the sweeps, and that score |
| `cases.hpp` | the graphs the plan tools share: every shared numeric, schedule, strict, lane and one-output case, the gradient of `sum(y * y)` for each input of each, and model gradients |
| `plans.cpp`, `compare_plans.py` | print every plan of `cases.hpp` on every backend under both schedules, and list the plans that differ between two builds |
| `time_plans.cpp`, `time_plans.sh`, `compare_times.py` | time the plans that differ, with each build, and compare times, stages, scratch floats and output bits |
| `bits.cpp`, `compare_bits.sh` | print one plan's output bits, and for each plan whose bits differ between two builds, how |
| `plans-changed.txt` | every plan that changed, with its stages, scratch floats, time and bits before and after |
| `decode_ab.sh`, `decode-cpu.txt`, `decode-cuda.txt` | SmolLM2-1.7B decode with bf16 weights through two builds, alternating, 3 processes each, and its output |

## The reread sweeps

`results-reread.txt` holds the vector layout, `sum(W * f(g, u), {1})` with
N outputs from 2 to 2048 and K terms from 64 to 8192, for eight kinds of `f`
on every backend under both schedules. `results-reread-cuda.txt` repeats
CUDA with six more kinds that call a math function or divide, at 16 to 2048
outputs and 256 to 8192 terms. `results-reread-conv.txt` holds the 1x1
convolution layout, `f` of [K,J] with K 64 or 320 channels and J 1024 or
4096 positions read by N of 2, 16 or 128 output channels. Each row is the
median of 5 samples of at least 20 ms each, the two plans alternating, after
one warm-up. Every row compared the two plans' output bits: 1,586 rows were
equal. The other 52 are C and LLVM `Default` with `silu` or `exp` in the
vector layout, where storing the value lets the sum split and so reorders its
additions, and 4 WebGPU `Default` rows of `silu` in the convolution layout,
where the shader compiler may fuse a multiply and an add in one shader and
not the other ([numerical behavior](../../docs/webgpu.md#numerical-behavior)).
`reread.cpp` also holds both CUDA and WebGPU plans to the C `Baseline` sum,
within the reordering bound of its terms' magnitudes, because an output a GPU
plan leaves unwritten keeps the device's contents rather than the host's
poison; with 0 samples it only checks. All 918 CUDA and WebGPU rows passed
that check in a rerun, and `analyze.py` exits unless each file holds each of
its sweep's cases exactly once.

`analyze.txt` is `python analyze.py results-reread*.txt`: for each backend,
schedule and layout, the geometric mean of the chosen plan's time over the
faster plan's, under the rules on `main` (store a value that calls a math
function on C, LLVM and assembly, every value on WebGPU, none on CUDA), under
the planner's rule, and under the planner's costs at other thresholds.

| Backend, schedule, layout | main | planner |
| --- | ---: | ---: |
| C `Baseline`, conv | 1.183 (worst 2.55) | 1.162 (worst 2.06) |
| C `Baseline`, vector | 1.027 (worst 2.04) | 1.029 (worst 1.52) |
| C `Default`, conv | 1.574 (worst 15.06) | 1.049 (worst 2.07) |
| C `Default`, vector | 1.303 (worst 7.20) | 1.016 (worst 1.58) |
| CUDA `Baseline`, conv | 1.595 (worst 5.54) | 1.043 (worst 1.93) |
| CUDA `Baseline`, vector | 1.021 (worst 2.73) | 1.012 (worst 1.19) |
| CUDA `Default`, conv | 1.607 (worst 5.53) | 1.025 (worst 1.81) |
| CUDA `Default`, vector | 1.073 (worst 2.10) | 1.078 (worst 2.03) |
| LLVM `Baseline`, conv | 1.269 (worst 2.11) | 1.084 (worst 2.08) |
| LLVM `Baseline`, vector | 1.128 (worst 2.92) | 1.002 (worst 1.06) |
| LLVM `Default`, conv | 1.242 (worst 2.37) | 1.124 (worst 2.24) |
| LLVM `Default`, vector | 1.453 (worst 4.93) | 1.008 (worst 1.18) |
| WebGPU `Baseline`, conv | 1.040 (worst 1.19) | 1.034 (worst 1.19) |
| WebGPU `Baseline`, vector | 1.033 (worst 1.24) | 1.033 (worst 1.24) |
| WebGPU `Default`, conv | 1.038 (worst 1.18) | 1.033 (worst 1.18) |
| WebGPU `Default`, vector | 1.095 (worst 1.53) | 1.084 (worst 1.53) |

## Every plan that changed

`plans-changed.txt` lists the 1,289 of 19,140 plans of `cases.hpp` (5
backends, 2 schedules) that differ between main `31d045b` and this branch,
with their stages, scratch floats, time and output bits before and after.
`time_plans.sh` timed each with both builds, one build after the other,
under the exclusive quiet lock; every plan the first round found more than
10% slower was timed 3 more rounds, and its time is the median of the 4, and
the 48 plans that the review's fixes changed again were timed in 2 rounds of
their own. Most first-round slowdowns were noise: the 2048 x 8192 decode MLP
gradients on C that ran 0.87 times as fast in the first round ran 1.01 and
1.03.

| Backend | Plans | Stages | Scratch floats | Before / after, geometric mean | > 10% faster | > 10% slower |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| C | 323 | 2,429 -> 2,108 | 2,699,562 -> 1,996,745 | 1.035 | 43 | 8 |
| LLVM | 323 | 2,429 -> 2,108 | 2,699,562 -> 1,996,745 | 1.013 | 20 | 3 |
| assembly | 205 | 1,188 -> 984 | 552,674 -> 273,608 | 1.055 | 53 | 13 |
| CUDA | 214 (198 timed, 16 empty) | 1,836 -> 1,406 | 187,010,394 -> 186,482,433 | 1.295 | 143 | 12 |
| WebGPU | 224 | 2,010 -> 1,419 | 2,425,225 -> 1,570,428 | 1.097 | 57 | 1 |

The slower plans are of two kinds. Graphs of a few hundred elements or
fewer, where one more or one fewer stage moves a kernel of 0.1 to 12
microseconds by up to a few microseconds (on C, `schedule_shared_side`'s
gradients 0.70 to 0.97), or on CUDA, where storing a small value
that divides adds a launch of about 1.1 microseconds (`bcast_chain` 0.49,
`random_11_composed_mean` 0.72, `logsumexp_grad_*` 0.84). And the max pool
backwards on assembly, which recompute each window's mask with the scalar
backend's comparisons: 0.84 to 0.92 times as fast.

The pool backward, `sum(max_pool2d(x, k, 1, k / 2)^2)` with `x` [2,3,16,16]
and the 2x2 pool with stride 2 of `x` [4,8,32,32]:

| Pool | Stages | Scratch floats | C | LLVM | CUDA | WebGPU | assembly |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 3x3 | 13 -> 4 (WebGPU 15) | 18,840 -> 5,016 | 1.34 to 1.35 | 1.09 to 1.11 | 3.1 to 3.2 | 1.55 | 0.92 |
| 7x7 | 53 -> 4 (WebGPU 71) | 81,240 -> 5,976 | 1.30 to 1.55 | 1.07 to 1.08 | 13.6 to 13.9 | 4.4 | 0.90 |
| 2x2, stride 2 | 7 -> 3 | 49,152 -> 16,384 | 1.09 to 1.13 | 1.05 to 1.08 | 2.3 to 2.4 | 1.18 to 1.20 | 0.84 to 0.85 |

Each speedup is before / after, the range over `Baseline` and `Default`.

## Output bits

`compare_bits.sh` printed both builds' outputs for every plan whose bits
differed. C and LLVM `Baseline` and `Default`, assembly and CUDA `Baseline`
gave the same bits for every changed plan except one: in
`softmax_grad_rows:grad0` on C, 6 elements that are NaN have the other sign,
which the [floating-point contract](../../docs/operations.md#floating-point-behavior)
leaves open (NaN payloads are not compared). On CUDA `Default`,
`gelu_mlp_layer_norm:grad1` differs by up to 48 ulp in 31 of 64 elements:
its layer norm's variance is now a tree sum of its own instead of part of a
row group, and `Default` lets a sum's order change. 22 WebGPU plans differ by
1 to 4 ulp, and `log_softmax` by up to 488 ulp on results near zero: WebGPU
does not promise IEEE rounding and its shader compiler may fuse a multiply
and an add in one shader and not the other
([numerical behavior](../../docs/webgpu.md#numerical-behavior)).

## SmolLM2-1.7B decode

`decode_ab.sh`, bf16 weights, context 512, 3 rounds of 32 tokens per
process, 3 processes per build, alternating, logits hash of every step:

| Device | main | branch | logits hash, both builds |
| --- | --- | --- | --- |
| CPU (C, 16 threads) | 10.69 tokens/s (10.53 to 10.70) | 11.26 (10.68 to 11.29) | `a066b5a430863c92` |
| CUDA (RTX 5070) | 97.8 tokens/s (97.7 to 97.8) | 126.1 (126.1 to 126.1) | `c538387f12821ec6` |

Medians of each process's last round, across 3 processes per build. On the
CPU, two of the three pairs ran 5% faster on the branch and the third,
while the load average rose from 1.9 to 10, the same; an earlier run on the
build before review, at load 1.4 to 2.1, ran 5.6% faster in all three pairs
(10.66 against 11.22 tokens/s). The two builds give the same bits on both
devices.

On CUDA, `intellect --format csv profile` of 33 decode steps, on the build
before review, which decoded at the same speed, put the step's program at
10.10 ms on main and 7.80 ms on the branch, with 487 and 510
stages: the gain is not fewer launches. Inferred from the plans and the
sweep: the down projection stores `silu(g) * u` once per layer instead of
evaluating its `exp` and two divisions in each of the 2048 rows' terms.
