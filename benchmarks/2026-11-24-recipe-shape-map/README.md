# A map of the Default recipe's CUDA reductions across shapes

Card #182. For each cell of a grid of shapes, this map times `Default`'s plan
against the fastest plan `search_schedule` reaches from it, and against the
fastest plans of the neighbouring cells. Where the recipe's plan is slower
than the best by more than the noise, one of the recipe's cut-offs is in the
wrong place for that cell. Rerun it whenever `cuda_reduction` in
`src/compiler/recipe.cpp` changes.

## Plan, fixed before the run

**Stage kind: CUDA sums.** The card offered CPU matmuls or CUDA reductions.
CUDA reductions were chosen because:

- Their cut-offs are functions of the two axes of this map, the output count
  and the terms per output, and of one more choice, whether the terms are
  trailing in memory. CPU matmul's depend on N's divisibility, K x N and the
  CPU's vector registers, so a map from this machine's AVX2 CPU would judge
  only one side of its newest rule.
- The search reaches every schedule the recipe picks and the ones beside
  them. `schedule_moves` seeds a reduction with Default's own plan, the four
  reduction tiles and trees of 32, 256 and 1,024 threads, and steps by
  Group, Share, Unroll and Local. `CudaTuneOptions`, which stays outside the
  search (#109), picks only between a matmul's tiled and untiled plan, so it
  hides nothing here.
- GPU-event times repeat closely: in the probes (`probe/`), two runs of a
  cell differed by at most 0.3%.

**What it can judge.** Sums of a stored input, over the trailing axis
(`[outputs, terms]`, axis 1) or the leading one (`[terms, outputs]`, axis 0).
That covers these constants of `cuda_reduction`: `cuda_tree_min_terms`,
`cuda_strided_tree_output_limit`, `cuda_strided_narrow_tree_outputs`,
`cuda_strided_tree_min_terms`, `cuda_sum_block_output_limit`,
`cuda_reduction_tile_max_terms`, `cuda_reduction_tile_outputs_per_term`, and
the tree's thread and block sizing.

**What it cannot judge.**

- Rules that read the operand rather than the shape: a fused producer (the
  tile's exclusion and the scalar fallback for sum blocks), and the output
  block of rule 4, which needs a product with a broadcast operand
  (`cuda_block_min_lanes`). Their inputs are not shape.
- Min, max and mean. A sum exercises every rule they take; whether they want
  other cut-offs is a third axis, which
  `../2026-11-14-cuda-reductions` measured.
- Divisibility gates (the tile's 64 outputs and 32 terms, sum blocks' 32
  outputs): every cell is a power of two. `../2026-11-14-cuda-reductions`
  timed the ragged shapes.
- The rest of `recipe.cpp`: matmul tiles (#109's `CudaTuneOptions`), scatter
  and walk, WebGPU lanes (WGSL stages have no moves) and the CPU rules.
- The RTX 5070. A cut-off this map calls wrong is changed only with
  anja's numbers too.

**Grid.** Outputs 2^0 to 2^18 and terms 2^1 to 2^16, every power of two,
with at most 2^24 elements (64 MiB): 249 cells per layout, 498 in all.
Factor-2 bins place each power-of-two cut-off between two neighbouring
cells.

**Phases, each a pass over every cell** (`run_map.py`):

1. `recipe1`, `recipe2`: Default's plan alone, twice. Their ratio, the larger
   time over the smaller, is the cell's noise.
2. `search`: `search_schedule` from Default's plan, beam 2, cache off, a
   budget of 240 s.
3. `map`: Default's plan, the cell's own search result, and the search
   results of its four grid neighbours (outputs or terms halved or doubled),
   each schedule once, timed together in one window.

**Rounds.** Every timed plan: batches of about 10 ms (1 to 4,000 runs), one
warm-up round and 7 timed rounds, the plans' order rotating each round, the
median of the 7 per run. One pass of each phase, no reruns.

**Correctness.** The input holds integers 0 to 3, so every order of a sum is
exact and every plan must equal the host's sum bit for bit. Every timed
batch's own output is checked, with the device output poisoned (0xde bytes)
before the batch and the host buffer NaN. `shape_map selftest` shows the
check rejecting a kernel that stores nothing and one that reads other
values. A mismatch stops the run.

**Machine.** Exclusive `/tmp/intellect-quiet.lock` and `/tmp/intellect-gpu.lock`
per cell, released between cells, with the `.wanted` file of the verify
skill. The program runs on the P-cores (`taskset -c 0-15`).

**Verdicts per cell.**

- ratio = Default's time / the best time of the `map` phase.
- *Falls short*: ratio above the cell's noise.
- *Well outside*: ratio of 1.10 or more and above the noise. A cut-off with
  a cell well outside is a candidate for a recipe change, in its own pull
  request, timed on both GPUs.
- *Covered*: the search finished within its budget and the `map` phase
  timed the cell.

**Budget.** About 2 hours of machine time for the four phases, from the
probes: a search of these kernels measured 12 to 27 plans in 0.5 to 1.4 s,
and a cell's turn costs about 2 s more in process start and the gap left
between lock holds for another timer.

## Run

RTX 3060 Ti (driver 575.57.08, NVRTC 12.9), Intel Core i7-12700, Linux 6.8,
a Release build with clang 18 at main `b8f85e1a`, on 2026-11-24.

This run wrote its CSVs into this directory, and `python3 analyze.py >
map.md` prints its map. A new run needs a Release tree with CUDA on, built
after the change it measures, and a directory of its own, since the runner
skips every cell its output directory already holds:

```sh
cmake --build --preset release            # from the repository root
cd benchmarks/2026-11-24-recipe-shape-map
python3 run_map.py recipe1 recipe2 search map --out runs/DATE   # stops after 110 min; the same line resumes
python3 analyze.py runs/DATE > runs/DATE/map.md
```

The run stopped at its 110-minute limit with the `map` phase at 383 of 498
cells and finished on the second start (`run1.log`, `run2.log`). The cells'
own processes took 20 minutes: recipe passes 2.7 and 2.8, searches 8.7, the
`map` phase 6.1. Waiting for another timer's lock windows took 27 minutes,
and the 2 s left between holds about 66. On a machine with no other timer,
`--gap 0` drops those gaps, so a rerun takes about 25 minutes.
After the run, review gave `shape_map.cpp` named constants and a named check
result, without changing what it measures: its self-test passes, and 10
cells timed again within 0.4% of the run with the same plans. To get there,
the map gives up min, max and mean, ragged shapes and fused producers (see
"What it cannot judge"), and a second pass of the search and `map` phases.

| File | Holds |
|---|---|
| `shape_map.cpp` | the program: one cell's timing, search or self-test |
| `run_map.py` | the grid, the phases and the locks; resumes from the CSVs |
| `recipe1.csv`, `recipe2.csv`, `search.csv`, `map.csv`, `runs.log` | the run |
| `analyze.py`, `map.md` | the map: grids of the ratio and the plans, and every cell that falls short |
| `probe/` | the probes that fixed the plan: cost, P- and E-cores, transfer |

## Results

**Coverage.** All 498 cells. Every search ended on its own, after 10 to 48
plans and at most 2.3 s; none rejected a plan. Every timed batch matched the
host's sum bit for bit.

**Noise.** The two recipe passes differ by a median of 0.06%, 0.31% at the
90th percentile. Two cells differ more: `strided,64,32`, 1.81 and 3.99 us,
whose second pass had a within-pass spread of 1.46 while another process kept
about one CPU busy, and `strided,2048,256`, 4.57 and 3.96 us with tight
samples in both. Both are within their noise in the map.

**Cores.** On a P-core and an E-core (`probe/cores`), every cell but the
smallest timed the same within 0.3%. One sum of 2 terms, 1.65 us, took 1.78
to 1.84 us from the E-core: at that size the host's launches set the time.
The map ran on the P-cores.

**The open question: moving a winner to a neighbour.** Settled by
`probe/transfer` (32 cells) and the full run: on a grid of powers of two a
winner applies to its neighbour as it stands. 618 of the 632 neighbour plans
tried were valid; the 14 others were blocks of 32 or 64 threads on a
neighbour with fewer outputs. In 141 cells a neighbour's plan beat the cell's
own search by more than the noise, so the transfer step stays: without it,
49 cells would be well outside instead of 62. The beam stops after a round
that gains under 2%, and a plan one step further often sits in the next cell.

**The map.** Default's plan is within 2% of the best in 312 cells, within
10% in 436, and within 25% in 478. Mean reliability, the best time over
Default's, is 0.960. 243 cells fall short of the best by more than their
noise, mostly by a few percent at the launch floor; 62 are well outside.
Another plan's row with Default's own schedule never counts as the best:
that is Default timed twice.
The worst is `strided,1024,16384`, a sum of 16,384 terms over each of 1,024
outputs: 1,277 us as Default's 32-lane tree, 323 us in 32-thread blocks
(3.96). Over all 498 cells Default's plans take 12,292 us, the best 10,461.

**A second pass and a second check** (`recheck/`). After review, every plan
of the `map` phase was checked once more on a second input of strictly
positive terms, so that no plan could pass by skipping a zero term. A plan
that reads another output's terms still passes where the two outputs' sums
agree on both inputs. That rerun of the `map`
phase, on main's recipe, is also its second pass. All 1,614 timed plans
matched on both inputs. Row times differ from the first pass by a median of
0.01%, and 90% lie within 0.978 to 1.043. It finds 65 cells well outside
against 62, worst 3.92, with 57 in common. The 13 that change side all lie
between 1.05 and 1.14, all but one trees over 128 or fewer outputs (the last row below), so
the 1.10 line is that soft there. The regions themselves do not move.

**Each cut-off.**

| Cut-off | Verdict on this GPU | Cells well outside, worst |
|---|---|---|
| `cuda_tree_min_terms`, 32 | Backed: below 32 terms no tree is the best plan, and at 32 and 64 terms the tree or the tile is within 7% of the best | 0 |
| `cuda_sum_block_output_limit`, 4,096 | Backed: past 4,096 outputs of 2 to 8 terms the best plan gains at most 8% over Default's | 0 |
| `cuda_reduction_tile_outputs_per_term`, 128 | Backed: at 2,048 outputs of 32 terms the tile gains 4% over the tree | 0 |
| `cuda_reduction_tile_max_terms`, 256 | At the boundary: at 32,768 outputs of 256 terms the tile took 1.10 of the tree's time; at 65,536 the two tie | 1, 1.10 |
| The tile's 32-term chunks | Wrong at 16 terms: from 4,096 to 32,768 outputs a tile of 16-term chunks beats scalar and 32-thread blocks by 1.15 to 1.51 | 6, 1.51 |
| `cuda_strided_narrow_tree_outputs`, 256, and `cuda_strided_tree_min_terms`, 128 | Wrong at 512 and 1,024 outputs: from 128 terms 16- or 32-thread blocks beat the 32-lane tree by 1.13 to 3.96 (11 cells; 512 outputs of 2,048 to 16,384 terms within noise, 32,768 terms 1.20). The RTX 5070 had the tree ahead there up to 1,024 terms (`docs/performance.md`), so this is a known difference between the GPUs | 12, 3.96 |
| `cuda_strided_tree_output_limit`, 1,024 | Backed: past 1,024 outputs blocks and scalar are within 9% of the best | 0 |
| The tree's size: 16 terms per lane, about 65,536 threads, 32 blocks | Wrong for few outputs: with 128 or fewer outputs and 128 or more terms, the best trees have about one term per lane, up to 32,768 threads, over both layouts | 43, 1.56 |

A recipe change for the cut-offs called wrong here is a separate pull request
with its own before and after numbers, timed on the RTX 5070 too.
