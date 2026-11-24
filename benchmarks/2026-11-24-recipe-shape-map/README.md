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
