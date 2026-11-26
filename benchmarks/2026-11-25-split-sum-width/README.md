# Split sums at the full vector width

Card #196. A C split sum adds its terms into 8 or 16 partial sums and combines
them pairwise after the loop
([CPU split sums](../../docs/performance.md#cpu-split-sums)). clang's SLP
vectorizer started at that pairwise combine: it paired the last two additions,
followed them back into the loop, and vectorized the whole loop two floats
wide, in eight `xmm` accumulators of two lanes for 16 partial sums. When the
terms decoded an e4m3 code it did not vectorize at all, because
`intellect_e4m3`'s `if` for subnormals, inlined once per partial sum, cut the
loop body into blocks the vectorizer does not cross.

Two changes, neither of which changes a result's bits:

- the JIT compiles C with `-mllvm -slp-vectorize-hor=false`, which turns off
  the SLP vectorizer's horizontal reductions. It then starts at the partial
  sums and takes all of them in one register, a `ymm` for 8 and a `zmm` for 16;
- `intellect_e4m3` picks between its normal and subnormal values with a
  select.

| File | What |
|---|---|
| `run_passes.sh` | runs `../2026-11-22-clang-defaults/split-sums/split_sums.cpp`, row sums of 16 to 4,096 terms on one thread with the sum forced into 4 to 64 partial sums, built with the intellect before the change and the one with it, three passes each, taking turns |
| `base-pass*.csv`, `new-pass*.csv`, `passes.log` | its output: 7fb5f744 (main) against 0900ee91 |
| `compare.py`, `comparison.txt` | each case's time with the change over its time without |
| `rules.py`, `rules-new.txt`, `rules-base.txt` | the rule for how many partial sums a sum takes, scored on each build's passes |
| `suite.txt` | `intellect bench --suite --device cpu`, twice on each build, taking turns, into a history of its own |
| `narrow/` | one generated kernel that decodes narrow codes (`expert_rows.c`), the decode it had before (`old_e4m3.h`), a harness that times it on one core (`harness.c`), and `run.sh`, which compiles the four combinations with the JIT's flags, with `results.txt` |

```sh
benchmarks/2026-11-25-split-sum-width/run_passes.sh BASE/build/release/intellect build/release/intellect
cd benchmarks/2026-11-25-split-sum-width
python3 compare.py base-pass*.csv new-pass*.csv
python3 rules.py new-pass1.csv new-pass2.csv new-pass3.csv
flock /tmp/intellect-quiet.lock narrow/run.sh
```

anja: Ryzen 7 7800X3D (8 cores, 16 threads, AVX-512), clang 21.1.8 for the
JIT, GCC 15.2.0 for the library, release builds, 2026-11-25. Every pass and
every suite run held the machine's quiet lock exclusively.

## Row sums

`comparison.txt`, 27 cases per backend, every one counted on both sides. The
time with the change over the time without, for the partial counts `Default`
picks (8 from 16 terms, 16 from 128):

| Row sum | 8 partial sums | 16 partial sums |
|---|---|---|
| 16 to 96 terms, 13 cases | 0.69 to 0.88 | |
| 128 to 4,096 terms, 13 cases | | 0.57 to 0.78 |
| `sum(x * y, {1})`, 1,024 terms | | 0.58 |

Sequential sums took 0.99 to 1.00 of their time. The LLVM IR backend, which
this change leaves alone, took 0.98 to 1.03 of its time in every case and
1.00 at the geometric mean of every column: the two builds differ in nothing
else that these kernels see.

## The rule for how many partial sums

`rules-new.txt`. With every partial sum in one register, more of them pay:
from 64 terms, 32 partial sums are the fastest variant in every case, where 16
were before (`rules-base.txt`, in which 32 partial sums take 1.15 to 1.31
times as long as 16 from 64 terms). Scored on the new build, "8 from 16 terms,
32 from 64" is more than 3% slower than the fastest variant in 1 case of 27,
against 17 for today's rule, and takes 0.94 of today's rule's time at the
geometric mean. Today's rule is slower than it by 17% at most, at 96 terms.

`cpu_split_sum_partials` is unchanged here. Another partial count changes a
sum's bits, and the rule was set from sweeps on two CPUs: the i7-12700 has no
AVX-512, so 32 partial sums are four of its registers, not two. That sweep is
left on the card.

## The suite

`suite.txt`, 16 threads. Both runs of each build:

| Result | Without | With |
|---|---|---|
| `llm.smollm2-360m-decode`, tok/s | 52.02, 51.03 | 54.47, 54.47 |
| `llm.gpt2-124m-decode`, tok/s | 17.26, 17.32 | 17.34, 17.18 |
| `training.transformer-step`, ms | 0.4237, 0.4034 | 0.3788, 0.3894 |
| `training.mnist-step`, ms | 0.370, 0.3961 | 0.376, 0.3762 |
| `kernels.sum-8192x8192-axis1`, GB/s | 88.79, 89.14 | 88.20, 89.14 |
| `kernels.attention-1024x8`, ms | 12.27, 13.09 | 13.08, 12.21 |
| `kernels.matmul-1024`, GFLOP/s | 326.5, 339.7 | 334.6, 335.7 |
| `compile.transformer-step`, s | 0.6816, 0.6732 | 0.6767, 0.6931 |

SmolLM2's decode is 5 to 7% faster, beyond the 2% its two runs without the
change differ by. The transformer step's runs overlap less than their own
spread, and the rest are within it: the 8192-term row sum on 16 threads runs
at memory speed either way, and matmuls take no partial sums.

## Narrow codes

The fused expert mat-vec of [2026-11-25-gather-load](../2026-11-25-gather-load),
`[8, 2304, 2304]` e2m1 codes times e4m3 scales times `x` in 16 partial sums,
is where the e4m3 decode matters. `narrow/results.txt`: that stage as
intellect generates it, compiled with the JIT's flags and timed on one core
over the same random codes, the best of 7 calls, with the same hash of its
18,432 outputs each time:

| | ms per call |
|---|---|
| the decode with its branch, without the flag | 52.83 |
| the decode with its branch, with the flag | 52.86 |
| the decode with a select, without the flag | 30.47 |
| both | 6.81 |

## A CPU without AVX-512

`user1pc/`: the same passes and `narrow/run.sh` on an i7-12700 (AVX2, 8 P and
4 E cores), clang 18.1.3 for the JIT, release builds, main (7fb5f744) against
319c31c7, the wave's merged tree, 2026-11-26. `passes.log` has the load during
each pass, 1.2 to 1.8; all 54 cases are counted on both sides. The time with
the change over the time without, for the partial counts `Default` picks:

| Row sum | 8 partial sums | 16 partial sums |
|---|---|---|
| 16 to 96 terms, 13 cases | 0.58 to 0.96 | |
| 128 to 4,096 terms, 13 cases | | 0.48 to 0.86 |
| `sum(x * y, {1})`, 1,024 terms | | 0.80 |

No case is slower in the count `Default` picks. Ten are in counts it does not
pick for those rows: 16 partial sums at 32 and 48 terms (up to 1.35), 32 at 64
and 96 terms (up to 1.20) and 64 at 128 terms (up to 1.10). The LLVM IR
backend took 0.98 to 1.03 of its time in the columns `Default` picks.

The narrow kernel gains from the select and nothing from the flag there
(`user1pc/narrow/results.txt`, one hash):

| | ms per call |
|---|---|
| the decode with its branch, without the flag | 108.59 |
| the decode with its branch, with the flag | 109.16 |
| the decode with a select, without the flag | 92.53 |
| both | 92.45 |
