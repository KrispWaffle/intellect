# WGSL min/max trees that keep Baseline's bits

Card #214. Under `Default`, a WebGPU min or max of 64 or more terms over
trailing axes runs as a workgroup tree (`{Group, 1, n}`, n of 64 to 256). On
main `6d54631e` the tree did not match `Baseline`: every invocation started
from the first term, and the fold through workgroup memory broke a tie toward
the higher invocation. `min` over 64 terms `[-0, +0, 1, ...]` gave `-0`
(`0x80000000`) where `Baseline` gives `+0`, and a later NaN could replace the
first. The fix (`src/backends/webgpu/render.cpp`) carries the step of each
invocation's selection, 0 for the first term, and folds as CUDA's tree does:
the first NaN, else the better term, else the later step of a tie
([Generate WGSL](../../docs/webgpu.md#generate-wgsl)).

This page times that fix against main, because it changes what `Default`
emits on WebGPU. Each invocation's loop gains a select of its step, and each
fold step reads a second workgroup array.

The programs and raw output are on the
[`bench/2026-11-29-wgsl-minmax-tree`](https://github.com/KrispWaffle/intellect/tree/bench/2026-11-29-wgsl-minmax-tree/benchmarks/2026-11-29-wgsl-minmax-tree)
branch:

| File | What |
|---|---|
| `reduce.cpp` | one min or max over the last axis of `[ROWS, TERMS]` normal random values, compiled for WebGPU under `Default` (or `Baseline` with a fifth argument); after a warm-up of `REDUCE_WARMUP_SECONDS` (1 by default), times `ROUNDS` whole `run_into` calls from the host, poisons the host output with NaN before each, and checks each call's output bit for bit against a host fold. The device output buffer is reused across calls, so a dispatch that wrote nothing after the first would still pass; that the kernels write is `webgpu.hardware`'s check, which poisons the device output before each run |
| `run.sh` | runs `reduce.cpp` with two builds' CLIs, alternating them shape by shape, at `[1, 64]`, `[256, 4096]`, `[1024, 1024]` and `[1, 1048576]`, min and max, 2 passes; each process holds the exclusive quiet lock and the GPU lock, and records `nvidia-smi` inside the hold; from the second RTX 3060 Ti run on, it also polls the SM clock and power state every 250 ms for the whole process and records the range of the last 8 polls before it exits |
| `baseline.sh` | times the scalar plan of the two large shapes with one build |

```sh
INTELLECT_DAWN=path/to/libwebgpu_dawn.so run.sh MAIN/build/release/intellect HEAD/build/release/intellect results.txt [ROUNDS [WARMUP_SECONDS]]
INTELLECT_DAWN=path/to/libwebgpu_dawn.so baseline.sh HEAD/build/release/intellect results.txt
```

## Results

The whole-call time of an unpatched release build. Per-pass WebGPU stage
timing puts each dispatch in its own compute pass and adds a floor of about
3 µs per stage, so it is not used here.

### RTX 5070

anja: RTX 5070 with Dawn on Vulkan (Linux, driver 595.99.02), Ryzen 7 7800X3D,
GCC 15.2.0, release builds of main `6d54631e` and of the fix, 2026-11-29. Two
runs, each of 200 calls after 1 s of warm-up: run 1 of the fix's first form
`50eaa992`, whose fold took the other term through one `select`, and run 2 of
the final form, which names the three conditions and joins them with `||`.
The two forms track the step of each invocation's selection the same way;
only the condition used to combine partials in the log2(P) fold rounds
differs. The
build of run 2 emits byte for byte the WGSL this change ships for all eight
kernels. No other compute process was on the GPU in any hold. In run 2 the
last 8 clock polls of each process ranged within 2.55 to 2.84 GHz in P0,
except one range that reached down to 1.37 GHz.

Median in ms, pass 1 / pass 2:

| Shape | Kind | Group | main, run 1 | fix, run 1 | main, run 2 | fix, run 2 |
|---|---|---|---|---|---|---|
| `[1, 64]` | min | 64 | 0.0305 / 0.0478 | 0.0309 / 0.0309 | 0.0309 / 0.0341 | 0.0315 / 0.0309 |
| `[1, 64]` | max | 64 | 0.0306 / 0.0305 | 0.0309 / 0.0321 | 0.0308 / 0.0309 | 0.0309 / 0.0475 |
| `[256, 4096]` | min | 256 | 0.0490 / 0.0395 | 0.0387 / 0.0394 | 0.0396 / 0.0395 | 0.0396 / 0.0395 |
| `[256, 4096]` | max | 256 | 0.0396 / 0.0393 | 0.0394 / 0.0394 | 0.0393 / 0.0394 | 0.0394 / 0.0396 |
| `[1024, 1024]` | min | 64 | 0.0392 / 0.0392 | 0.0392 / 0.0393 | 0.0394 / 0.0391 | 0.0392 / 0.0395 |
| `[1024, 1024]` | max | 64 | 0.0392 / 0.0399 | 0.0393 / 0.0393 | 0.0393 / 0.0393 | 0.0392 / 0.0392 |
| `[1, 1048576]` | min | 256 | 0.1476 / 0.1472 | 0.1495 / 0.1493 | 0.1474 / 0.1478 | 0.1504 / 0.1496 |
| `[1, 1048576]` | max | 256 | 0.1478 / 0.1476 | 0.1499 / 0.1488 | 0.1475 / 0.1470 | 0.1492 / 0.1599 |

The scalar plan (`Baseline`) with the fix's first form: `[256, 4096]` min
0.4353 ms, `[1, 1048576]` min 20.608 ms.

- The first three shapes run at a call's floor, about 0.031 ms with one
  output and 0.039 ms with 256 or 1,024. In both runs the fix and main agree
  there to 0.0016 ms, except for single outliers of either build (0.0478,
  0.0490 and 0.0341 ms on main, 0.0475 ms on the fix). The two shapes of
  4 MiB would take about 6 µs to read at the card's 672 GB/s, well below that
  floor, so none of the three can show a kernel difference of a few percent.
- `[1, 1048576]` is one workgroup whose 256 invocations each fold 4,096 terms
  in a dependent chain, so the step tracking is on its critical path. The fix
  is slower in all eight pairs: by 0.8% to 1.4% in run 1, and by 1.2% to 2.0%
  in three pairs of run 2. The fourth, max in pass 2 of run 2, is 8.8%
  slower; its cause is undetermined.
- The tree with the fix stays 11 times faster than the scalar plan at
  `[256, 4096]` and 138 times at `[1, 1048576]`, so `Default` keeps choosing
  it.

### RTX 3060 Ti

user1pc: RTX 3060 Ti with Dawn on Vulkan (Linux, driver 575.57.08),
i7-12700, release builds of main `6d54631e` and the fix's first form
`50eaa992`, 2026-11-29. The final form, whose only difference is the fold's
condition (see above), was not timed on this card.
Two runs: the first with 200 calls after 1 s of warm-up, the second, on an
idle machine (load 0.01, no compute process), with 1,000 calls after 5 s.

Median in ms, pass 1 / pass 2:

| Shape | Kind | main, run 1 | fix, run 1 | main, run 2 | fix, run 2 |
|---|---|---|---|---|---|
| `[1, 64]` | min | 0.0395 / 0.0362 | 0.0362 / 0.0374 | 0.0352 / 0.0359 | 0.0369 / 0.0420 |
| `[1, 64]` | max | 0.0352 / 0.0356 | 0.0340 / 0.0482 | 0.0357 / 0.0400 | 0.0367 / 0.0366 |
| `[256, 4096]` | min | 0.0763 / 0.0807 | 0.0994 / 0.0784 | 0.0764 / 0.0763 | 0.0838 / 0.0806 |
| `[256, 4096]` | max | 0.0698 / 0.0841 | 0.0764 / 0.0773 | 0.0762 / 0.0728 | 0.0806 / 0.0822 |
| `[1024, 1024]` | min | 0.0734 / 0.0732 | 0.0800 / 0.0771 | 0.0736 / 0.0727 | 0.0753 / 0.0750 |
| `[1024, 1024]` | max | 0.0769 / 0.0691 | 0.0752 / 0.0794 | 0.0670 / 0.0780 | 0.0755 / 0.0802 |
| `[1, 1048576]` | min | 2.8310 / 2.5572 | 2.6495 / 2.9748 | 2.7123 / 2.8339 | 2.7307 / 2.9900 |
| `[1, 1048576]` | max | 2.4846 / 2.9860 | 2.9919 / 2.9870 | 2.9645 / 2.9730 | 2.9312 / 2.8978 |

- In the second run the last 8 clock polls of every process ranged within
  780 to 795 MHz, in P3 and for some processes also P5; for the short shapes
  those polls fall mostly in the warm-up. Before each process the card read
  780 MHz in P3 or P5, except 210 MHz in P8 before the first of each run. A
  5 s warm-up did not raise the clock, so low clocks are this card's state
  for this load, not a cold start. Each call
  takes about twice as long as on the RTX 5070, and `[1, 1048576]` 18 times
  as long.
- In the second run the fix is slower in all eight pairs of the two middle
  shapes: `[256, 4096]` by 5.6% to 12.9% and `[1024, 1024]` by 2.3% to
  12.7%. The first run agrees in five of those eight. But one build's own two
  passes differ by as much: main's max `[1024, 1024]` reads 0.0670 and 0.0780
  ms, 16% apart. So the cost there is a few percent to about ten percent, and
  these runs do not pin it closer.
- `[1, 1048576]` is level: the fix is 2.5% faster to 5.5% slower in the
  second run, inside spreads of up to 20% between one build's passes in the
  first. `[1, 64]` goes both ways.
- The plain loop was not timed on this card. On the RTX 5070 it is 11 times
  slower than the tree at `[256, 4096]`, so a cost of about ten percent does
  not make the tree the slower plan (inferred, not measured here).
