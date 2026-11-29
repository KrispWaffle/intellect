# The schedule search without a round limit or a default budget

Card #98: `search_schedule` used to stop after four rounds or 10 s. It now
goes on while each round gains 2% on the round before, and has no total
budget unless the caller sets one. This directory searches the kernels of
[2026-11-13-schedule-search-moves.md](2026-11-13-schedule-search-moves.md)
with the intellect before the change (main at 3ca1ea6) and after it, each
with its own default limits, to show what the limits cost and what they
stopped.

| File | Holds |
|---|---|
| `search_limits.cpp` | the program: one search per kernel and mode, cache off, default `ScheduleSearchOptions` |
| `run_passes.sh` | compiles it against both builds once, then runs before and after in turns, twice on the CPU and twice on the GPU, each run holding the machine's quiet lock exclusively (and the GPU lock on the GPU) |
| `before-*.csv`, `after-*.csv` | the runs |
| `passes.log` | each run's exit status, row count, wall time including the wait for the lock, and load average |
| `analyze.py`, `analysis-cpu.txt`, `analysis-cuda.txt` | run 1's searches side by side, and both runs' totals |
| `aa_timing.cpp`, `aa-timing.csv` | an A/A of the search's timing, behind the confirmation batch (below) |

All of it was measured before #185 retuned `default_recipe`, so the
`Default` plans these searches start from are those of 3ca1ea6; `Baseline`
plans did not change. It also predates #272, #280, #291 and the clang-only
JIT (#303); `benchmarks/2026-11-26-search-worth-it` measures the search on
today's main.

Ryzen 7 7800X3D, RTX 5070, Linux, Release builds with GCC 15.2.0 compiling
the library and C kernels and clang compiling LLVM kernels. CPU rows run on
the thread count they name. Times are the search's own: per run of the
kernel, the median of three rotated rounds in the search's last batch.

## What changed

| | CPU before | CPU after | CUDA before | CUDA after |
|---|---:|---:|---:|---:|
| searches | 40 | 40 | 24 | 24 |
| stopped by the budget, run 1 / run 2 | 2 / 0 | 0 / 0 | 2 / 2 | 0 / 0 |
| most rounds any search took | 3 | 3 | 3 | 3 |
| time searching, run 2 | 66.4 s | 58.3 s | 54.1 s | 79.2 s |
| longest search, run 2 | 8.6 s | 6.8 s | 10.1 s | 31.1 s |

No search reached four rounds, before or after, so the round limit stopped
nothing on these kernels: every search ended by the 2% rule within three. The
budget stopped only the two-layer perceptron's loss, the kernel of most
stages (4 under `Default` and 9 under `Baseline` on CUDA, 6 and 8 on the
CPU). On CUDA it stopped both modes in both runs, inside the first round.
Without it they ran 14.7 to 31.1 s, measured 141 to 275 plans in two or three
rounds, and selected plans of 0.92 to 0.995 times the time the budgeted
search selected (0.02852 against 0.02894 ms and 0.02720 against 0.02945 ms under
`Baseline`, 0.01250 against 0.01285 ms and 0.01299 against 0.01305 ms under
`Default`). On the CPU it stopped C's two perceptron searches in run 1 only.

Every other search selected a plan of the same time within the noise of two
runs. After's selected time over before's has a median of 0.989 and 0.997 on
the CPU and 1.000 and 0.998 on CUDA, and ranges from 0.81 to 1.06 over every
search but the perceptron's; one build's run 2 over its run 1 ranges from
0.84 to 1.22. Where the two builds selected different plans, both searches
ended by the 2% rule within three rounds, so the limits did not decide it.

CPU search times compare run 2 only. The JIT's module cache is shared, so in
run 1 the build that ran first (before) compiled every trial and the build
that ran second (after) found many of them compiled; in run 2 both found
them. NVRTC has no such cache, so both CUDA runs compare.

These kernels have at most 9 stages. A search's time grows with the stages,
since each round visits every stage and each trial compiles and times the
whole kernel: the transformer example's two single kernels on the CPU, of 49
and 55 stages, took 209 to 231 s (381 plans) and 368 s (621 plans), measured
with other builds running on the machine.

The runs above predate the second batch described at the end, which adds
one batch of two plans to each search that selects another plan.

## The decisions they support

- **The stop rule stays relative.** tinygrad stops when the best time improves
  by less than 0.01 us. Every search here ended by the 2% rule within three
  rounds, on kernels from 0.0007 to 40 ms. An absolute 0.01 us is 1.4% of
  the shortest kernel's time but 0.00003% of the longest's, far below the
  noise of its timing, so a search of a long kernel would go on for gains
  it cannot measure.
- **No total budget by default.** It only ever stopped a kernel of several
  stages inside its first round, and that kernel's full search costs 15 to
  31 s on CUDA. A caller that wants a bound can still set `budget`.
- **The ordered list of moves stays.** A search tries at most a few dozen
  moves a round, so its cost is a few seconds a kernel; trying every legal
  action each step, as tinygrad does, would multiply that without a kernel
  here that needs it.
- **No early stop for slow candidates.** A sample already repeats a plan only
  until it lasts 2 ms, so a slow candidate runs a few times, not hundreds.

## Noise, and the second batch

A search of the transformer example's single kernels a stage at a time
(#97) moved 10 and 13 of their stages in one run and 12 and 15 in the next:
on stages of microseconds the fastest plan of a batch was often noise, and
noise was cached. `aa_timing.cpp` measures how often: it compiles seven
copies of one kernel and times them as `Bench` times a batch (each sample
repeats a copy until it lasts 2 ms, three rotated rounds, the median), takes
the fastest of the six other copies as the search would, and repeats that
100 times per kernel. Run with `intellect aa_timing.cpp`, on 16 threads, on
a machine where nothing else ran (the quiet lock held exclusively).

| Kernel | ms | Spread of the requested copy's samples | Fastest copy 2% faster | And again in a batch of the two | And each sample faster |
|---|---:|---:|---:|---:|---:|
| matmul 16x32x32 | 0.0017 | 0.9% | 4% | 0% | 0% |
| matmul 16x32x128 | 0.013 | 7.4% | 41% | 6% | 0% |
| sum of rows 16x32 | 0.00007 | 1.1% | 4% | 0% | 0% |
| exp 16x24 | 0.0007 | 0.6% | 0% | 0% | 0% |
| matmul 64x128x128 | 0.016 | 4.4% | 15% | 1% | 0% |
| matmul 256x256x256 | 0.14 | 3.8% | 8% | 0% | 0% |

So the search now times its selection once more, in a batch of its own with
the requested plan, and selects it only if it is 2% faster there with each
of its samples shorter than each of the requested plan's. Of these 600
batches, that rule with three samples kept none. Two searches of the
transformer example's kernels a stage at a time still disagreed on 8 of 104
stages. Timed over 20 batches, 7 of those were ties between two faster plans
or gains of 4 to 5% that one run confirmed and the other did not, but one
was noise: a plan at 1.007 of the requested time, on a 13 us stage. Three
samples each come out all shorter than all of another plan's of one speed
once in 20 batches, so the confirming batch takes seven, once in 3,432.
