# What the floating-point leftovers of #54 would gain

Card #54 listed optimizations that the floating-point exactness rules had
blocked. Five were left: a reciprocal multiply for divisions on CUDA, plain
`fmaxf` min/max trees on CUDA, five graph rewrites, the `schedule.` test group,
and a single-launch CUDA `cumsum`. Every gain on the card was a guess, so this
directory first counts where each would apply on real programs, then bounds
what the CUDA items could gain there.

## The bars, fixed before measuring

- **`fmaxf` trees** change documented behaviour (min/max propagate NaN and
  pick the right operand on signed-zero ties, `docs/operations.md`). They are
  adopted only if plain `fmaxf`/`fminf` makes a real stage at least 5% faster
  in both passes on both GPUs.
- **Reciprocal multiply** changes division's rounding. It is adopted only if
  the cheapest division the hardware has (below) makes a real stage at least
  5% faster in both passes on both GPUs; a realistic reciprocal scheme can only
  gain less.
- **Graph rewrites** are added only if they fire on a real graph and remove
  measurable work.
- A variant that misses a bar on the RTX 5070 misses it, so it needs no run on
  the RTX 3060 Ti.

## Where each item applies

`census.patch` adds an `INTELLECT_CENSUS` switch to `src/compiler/graph.cpp`
that prints, after `optimize`, how often each pattern occurs in each graph
and how many elements it covers. `census_run.sh` runs every example under
`examples/training/` and `examples/basics/`, the suite programs, GPT-2
(`gpt2.cpp`, and `gpt2_chat.cpp` decoding) and SmolLM2-360M and -1.7B decoding
with it; `census/` holds the lines and `census.md` the table
(`census_table.py`). Each cell is firings/elements summed over the graphs the
program optimized.

CENSUS_RESULTS

## What the CUDA items could gain

EXPERIMENT_RESULTS

## Rerunning

Apply `census.patch` or `experiment.patch` to main at `BASE` (they touch
only `src/compiler/graph.cpp`, and `src/backends/cuda/render.cpp` and
`program.cpp`), build the `release` preset, and run from the repository root:

```sh
benchmarks/2026-11-26-fp-leftovers/census_run.sh OUT            # census.patch
benchmarks/2026-11-26-fp-leftovers/stages_run.sh emit OUT       # experiment.patch
python3 benchmarks/2026-11-26-fp-leftovers/affected.py OUT > affected.txt
benchmarks/2026-11-26-fp-leftovers/timed_pass.sh stages 1       # then pass 2
python3 benchmarks/2026-11-26-fp-leftovers/stages_table.py stages affected.txt
```
