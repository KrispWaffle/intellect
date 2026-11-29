# Reusing a compiled C kernel at a new batch size

Card #174 proposed leaving the C entry function out of the text the JIT
compiles and keys, so that a `jit()` function called at a new batch size
would hit the module cache. The entry is the only place that holds the stage
ranges `0, N`, and stage functions take their range at run time. The card
inferred, without running anything, that a new batch or row count often
leaves every stage's text unchanged. This directory measures that.

The result is that the card's change hits on none of six workloads. The text
differs in two more places that the card did not name. With those normalized,
most stages keep their text, but four of the six workloads still have stages
whose loop bounds or strides hold the size, and the cache keys the whole
module, so one such stage makes the call miss. Kernels stay compiled per
shape. The module-cache section of `docs/api.md` says why.

## Conditions

- AMD Ryzen 7 7800X3D (8 cores, 16 threads), Linux 7.0, clang 21.1.8,
  2026-11-24. Release build of main `b8f85e1a`; the benchmark commits
  change nothing under `src/`.
- `dump_sources.cpp` installs the `on_compile` capture hook and writes every
  kernel's C source that each workload compiles at each size. `compare.py`
  compares the sizes kernel by kernel and stage by stage (`stages.md`).
- `first_call.cpp` times the first call at the second size, once missing the
  module cache and once hitting the record that the miss stored. A first
  call at the first size, untimed, warms clang and the CPU scan.
  `run_passes.sh` ran 5 rounds of every workload under the exclusive quiet
  lock (`machine.txt` gives the commit and the one-minute load before and
  after: 3.9, left from shared builds the lock had just stopped, and 4.9). Every timed call checks its own result:
  - A miss must run the compiler, measured as the CPU time of the process's
    children, and must add a record under a new key. A hit must run no child
    process, add no key and leave every record's inode as it was, because a
    store renames a new file into place.
  - A forward call's output must be finite and not all zero, and the second
    call must give the same bits. A training step must change a parameter,
    and so must the second step. Every parameter sample must be finite.
  - A forward pass must give the same bits on the hit as on the miss.

  `summarize.py` writes `first_call.md` and fails unless every workload has
  a miss and a hit for each round.

From the repository root:

```sh
B=benchmarks/2026-11-24-kernel-reuse-across-shapes
build/release/intellect $B/dump_sources.cpp DUMP && python3 $B/compare.py DUMP > $B/stages.md
$B/run_passes.sh "$PWD/build/release/intellect" 5 && python3 $B/summarize.py 5 $B/first_call.csv > $B/first_call.md
```

The workloads, with the size that changes:

| Workload | Path | Size |
|---|---|---|
| mlp-forward | `jit()` of `mnist::mlp()` | batch 32, 64, 100 |
| attention-forward | `jit()` of a causal self-attention block over `[N, 16, 32]` | batch 4, 6, 8 |
| mlp-step | `Adam::compile` of the MLP's loss | batch 32, 64, 100 |
| transformer-forward | `jit()` of `examples/training/transformer.hpp` | context 16, 24, 32 |
| transformer-step | `Adam::compile` of its loss, as `benchmarks/suite/training.cpp` | context 16, 24, 32 |
| smollm2-forward | `Kernel::compile` of `smollm::Model::logits`, SmolLM2-135M sizes | prompt 16, 24, 32 |

The stage comparison uses 2 SmolLM2 layers, because every layer renders the
same stages. The timing uses all 30 layers.

## Which stages keep their text

From `stages.md`, comparing each workload's first size with twice it: batch
32 and 64, batch 4 and 8, or 16 and 32 rows. The third size gives the same
module result.

| Workload | Stages | Byte-identical | Name replaced | Locals renumbered | Module |
|---|---:|---:|---:|---:|---|
| mlp-forward | 4 | 2 | 3 | 4 | matches when renumbered |
| attention-forward | 32 | 7 | 28 | 32 | matches when renumbered |
| mlp-step | 37 | 15 | 27 | 29 | differs |
| transformer-forward | 93 | 13 | 22 | 70 | differs |
| transformer-step | 333 | 117 | 147 | 233 | differs |
| smollm2-forward | 64 | 2 | 2 | 41 | differs |

The cache keys a whole module, and a CPU program compiles as one module, so
a hit needs every stage of the call to match. Two things differ besides the
entry:

- A CPU program names each stage's kernel after its output shape, such as
  `kernel_stage_1_matmul_32x128` (`stage_summary` in
  `src/compiler/program_plan.cpp`). The JIT renames it with a `#define`, but
  the key hashes the text before the preprocessor runs.
- The C renderer names locals after linearizer op ids (`idx18`, `tmp74`).
  The ids count ops that the stage text never names, and that count changes
  with the extents, so the MLP's `idx18` at batch 32 is `idx17` at batch 64.

With both normalized, the two forward passes whose batch is the outermost
extent of every stage match whole. In the four other workloads some stages
still hold the size. Each is counted by its first differing line, and
`stages.md` shows the first stage of each kind:

| What differs first | mlp-step | smollm2-forward | transformer-forward | transformer-step |
|---|---:|---:|---:|---:|
| An extent in a loop bound | 5 | 16 | 16 | 69 |
| A stride or divisor in index arithmetic | 2 | 7 | 7 | 20 |
| Different statements | 0 | 0 | 0 | 10 |
| A float constant folded from a size | 1 | 0 | 0 | 1 |

In a training step the batch is the extent that the bias and weight
gradients sum over, the inner extent of the transposes that feed those
gradients, and the `1/N` of the mean loss. A context or prompt length is an
inner extent of attention, where every query reads every key. Making those
stages shape-free means passing extents as run-time arguments, which removes
the constant trip counts that clang vectorizes and strength-reduces. That is
a different renderer, not a small change.

## What a hit would save

From `first_call.md`, medians of 5 rounds in ms. The module column is the
build or the load of the native module. On a miss it includes the JIT
rendering every kernel again, to check that it may split the source across
files. The call renders its kernels once before the cache lookup, so a hit
pays that too. The render column times a second rendering after the call,
which estimates it.

| Workload | Miss | Module build and load on a miss | Hit | A hit saves | Render |
|---|---:|---:|---:|---:|---:|
| mlp-forward | 61 | 60 (98%) | 1.8 | 59 (97%) | 1.2 |
| attention-forward | 118 | 112 (95%) | 7.3 | 110 (94%) | 5.0 |
| transformer-forward | 238 | 224 (94%) | 17 | 220 (93%) | 11 |
| mlp-step | 121 | 115 (95%) | 7.9 | 113 (94%) | 4.2 |
| transformer-step | 691 | 649 (94%) | 51 | 639 (93%) | 32 |
| smollm2-forward | 2,728 | 2,375 (87%) | 437 | 2,291 (84%) | 311 |

For `jit()` functions and training steps, building and loading the module
is 94 to 98% of the first call at a new size, and a hit would remove 93 to
97% of the call.
SmolLM2's forward pass goes through `Kernel::compile` as one kernel that holds
every layer's stages, where rendering and the 57 ms run are a larger share. Graph
construction takes under 0.4 ms everywhere.

## Decision

The JIT keeps compiling per shape. A hit needs three changes, not one: leave
out the entry, keep shapes out of program stage names, and renumber the
locals of every C kernel the renderer writes. Even then, of these six
workloads only the two forward passes whose batch is outermost would hit,
which would save 59 ms (MLP) and 110 ms (attention block). The disk cache
already compiles each shape once per machine and compiler, so the saving is
one compile for each batch size that machine has not seen before. Two
examples call one function at two batch sizes.
`examples/basics/function_jit.cpp` does it to show that a new shape traces
again. `examples/training/emeans.cpp` runs its step at 2,048 and 4,096 rows,
and by its source that step scatters every row into the centroid sums, so
the row count is an extent of that stage, as in a training step.

LLVM IR gains nothing from the card's change. Its kernel is one function
with every loop bound written in, and the JIT calls that function whole, so
there is no separate entry to leave out. CUDA and WGSL write the size into
the bounds check and the grid (`if (tid >= N) return;`,
`src/backends/cuda/render.cpp:351` and `:794`;
`src/backends/webgpu/render.cpp:181`).
