# Gathered rows read inside the reduction

Card #194. A mixture of experts picks a few of its expert matrices per token
and multiplies each by the token's vector:
`sum(dequantize(gather(q, ids), gather(scales, ids), nullptr, 16) * x, {2})`.
A gather took a stage of its own that stored its rows as float32, so each call
decoded the picked experts into a buffer and the reduction read the buffer
once. Now a reduction whose fused operand is a gather's only reader looks the
rows up in the table itself
([gathered rows](../../docs/performance.md#gathered-rows)), and the call is one
stage over the codes.

| File | What |
|---|---|
| `experts.cpp` | builds a table of `--experts` matrices `[rows, columns]` as NVFP4 (e2m1 codes, e4m3 scales per 16), MXFP8 (e4m3 values, e8m0 scales per 32), bf16 or float32, compiles the mat-vec of `--picked` of them as a resident `jit()` function, checks the first call's every output against sums the host adds in double from the widened table, then times rounds of calls, each call with other ids |
| `run.sh` | runs it on the CPU and CUDA for each format with two intellects, three processes a side, taking turns, each holding the machine's quiet and GPU locks |
| `results.txt` | its output |
| `row_sums.cpp` | times `sum(gather(table, ids), {1})` on CUDA, a row sum of gathered rows with no other operand, after checking every row of its first call against a sum the host adds in double |
| `row_sums.sh`, `row_sums.txt` | runs it at five shapes with two intellects, three processes a side, taking turns, and its output |

```sh
benchmarks/2026-11-25-gather-load/run.sh BASE/build/release/intellect build/release/intellect
flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock \
    benchmarks/2026-11-25-gather-load/row_sums.sh BASE/build/release/intellect build/release/intellect
```

## Results

anja: Ryzen 7 7800X3D (8 cores, 16 threads, AVX-512, DDR5), RTX 5070 (12 GB,
driver 595.99.02), clang 21.1.8 for the JIT, GCC 15.2.0 for the library,
release builds, default schedule, 2026-11-25. Base is 0900ee91, the branch
this one stacks on (#196), and fused is that with this change. 8 of 128
experts of `[2304, 2304]`, Inkling-2-Mini's `w13`. Milliseconds per call, the
median of the three processes' medians:

| Table | CPU, base | CPU, fused | | CUDA, base | CUDA, fused | |
|---|---|---|---|---|---|---|
| NVFP4 | 5.706 | 0.910 | 6.3x | 0.733 | 0.159 | 4.6x |
| MXFP8 | 5.770 | 0.767 | 7.5x | 0.725 | 0.115 | 6.3x |
| bf16 | 6.299 | 1.377 | 4.6x | 0.735 | 0.162 | 4.5x |
| float32 | 8.000 | 2.741 | 2.9x | 0.836 | 0.294 | 2.8x |

Each base call writes 8 x 2304 x 2304 floats, 170 MB, and reads them back; a
fused call reads the 21 MB of NVFP4 codes and 2.7 MB of scales it was given
ids for, 42 MB of MXFP8 values, 85 MB of bf16 or the 170 MB of float32. The
CPU's base times follow that buffer, not the format.

The CPU's gain needs #196. Before it, clang did not vectorize a split sum that
decodes e4m3 scales: with this change alone, Inkling-2-Mini's expert stages
took 504 ms per position on 16 threads where their gathers and reductions had
taken 666 ms. The copy was gone and a slower loop had taken its place
([2026-11-25-split-sum-width](../2026-11-25-split-sum-width), "Narrow
codes").

## Row sums on CUDA

On CUDA under `Default`, a sum over stored rows can take a
[reduction tile](../../docs/performance.md#the-tile-against-the-tree), which
adds each row in the sequential order. A fused producer never takes the tile,
so a sum that reads its gather takes a
[tree](../../docs/performance.md#cuda-tree-reductions) from 32 terms, which
reassociates, as `Default` may, and the scalar loop below that, which keeps
the order. `row_sums.txt`, the same machine, 2026-11-26: base is main
(7fb5f744), fused is 95a5bd02, the four pull requests of this change's wave
merged. `sum(gather(table, ids), {1})` over a table of 50,000 rows,
microseconds per call, the median of the three processes' medians, and each
side's plan:

| Gathered rows | Base | | Fused | | |
|---|---|---|---|---|---|
| 4,096 of 32 | 21.1 | gather, tile | 20.0 | tree | 0.95 |
| 65,536 of 32 | 85.0 | gather, tile | 79.5 | tree | 0.94 |
| 8,192 of 16 | 24.8 | gather, tile | 23.7 | scalar | 0.96 |
| 16,384 of 64 | 41.9 | gather, tile | 36.7 | tree | 0.88 |
| 4,096 of 256 | 31.2 | gather, tree | 25.1 | tree | 0.80 |
