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

Over 27 programs and 68 optimized graphs:

- **The rewrites never match.** `x * 0`, `x - x`, `x + 0` (either sign),
  `(x * c1) * c2` and `exp(a - log(b))`, which is what `exp(log_softmax(x))`
  lowers to, occur 0 times. Only `kernel_analysis --case
  attention_exp_log_softmax` writes `exp(log_softmax(x))`, on purpose: it
  times the formulation `nn::softmax` replaced in the transformer example.
  `cumsum` adds `+0` on purpose, so a `x + (+0) -> x` rule would break its
  documented `cumsum([-0]) == +0`. So no rewrite is added (the card's bar).
- **`cumsum` is called by no program.** Only tests call it (`grep -rn cumsum
  examples benchmarks/suite` finds nothing), so its 1 to 9 us extra on small
  CUDA rows, measured in PR #213, costs no real program anything.
- **Constant divisors that are not powers of two are rare.** As graph
  divisions: the suite's `attention-1024x8` divides 8.4M scores by
  `sqrt(128)`, and `spiral` divides 4 scalars. The other constant division is
  inside `mean`: SmolLM2's 960-wide RMS norm divides each row's sum by 960.
- **Divisions by a broadcast value are everywhere**: softmax rows divide by
  their sum and norms by `sqrt(variance + eps)`, in every model.
- **Min and max reductions** appear in every softmax, `layer_norm` (its shift
  by the row's maximum) and loss.

`census.md` has every count.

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
