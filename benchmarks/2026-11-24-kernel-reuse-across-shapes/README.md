# Reusing a compiled C kernel at a new batch size

Card #174 proposed leaving the C entry function out of the text the JIT
compiles and keys, so that a `jit()` function called at a new batch size
would hit the module cache. The entry is the only place that holds the stage
ranges `0, N`, and stage functions take their range at run time. The card
inferred, without running anything, that a new batch or row count often
leaves every stage's text unchanged. This directory measures that.

The result is that the card's change hits on none of six workloads. The text
differs in two more places that the card did not name, and in most stages the
size is part of the computation itself. Kernels stay compiled per shape. The
module-cache section of `docs/api.md` says why.

## Conditions

- AMD Ryzen 7 7800X3D (8 cores, 16 threads), Linux 7.0, clang 21.1.8,
  2026-11-24. Release build of main `b8f85e1a`; the benchmark commit
  `6bad44da` changes nothing under `src/`.
- `dump_sources.cpp` installs the `on_compile` capture hook and writes every
  kernel's C source that each workload compiles at each size. `compare.py`
  compares the sizes kernel by kernel and stage by stage (`stages.md`).
- `first_call.cpp` times the first call at the second size, once missing the
  module cache and once hitting the record that the miss stored. A first
  call at the first size, untimed, warms clang and the CPU scan.
  `run_passes.sh` ran 5 rounds of every workload under the exclusive quiet
  lock (`machine.txt` gives the load before and after: 1.1 and 4.3). Each
  round checks that the output is finite and not all zero, that a forward
  pass gives the same bits on the hit as on the miss, and that a training
  step changes a parameter. `summarize.py` writes `first_call.md`.

From the repository root:

```sh
B=benchmarks/2026-11-24-kernel-reuse-across-shapes
build/release/intellect $B/dump_sources.cpp DUMP && python3 $B/compare.py DUMP > $B/stages.md
$B/run_passes.sh "$PWD/build/release/intellect" 5 && python3 $B/summarize.py $B/first_call.csv > $B/first_call.md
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

From `stages.md`, at the first two sizes:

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
extent of every stage match whole. The four other workloads still differ,
because the size is in the computation:

| What differs first | mlp-step | smollm2-forward | transformer-forward | transformer-step |
|---|---:|---:|---:|---:|
| An extent in a loop bound | 5 | 12 | 8 | 53 |
| A stride or divisor in index arithmetic | 2 | 6 | 6 | 27 |
| Different statements | 0 | 4 | 8 | 18 |
| A float constant folded from a size | 1 | 1 | 1 | 2 |

In a training step the batch is the extent that the bias and weight
gradients sum over, the inner extent of the transposes that feed those
gradients, and the `1/N` of the mean loss. A context or prompt length is an
inner extent of attention, where every query reads every key. Making those
stages shape-free means passing extents as run-time arguments, which removes
the constant trip counts that clang vectorizes and strength-reduces. That is
a different renderer, not a small change.

## What a hit would save

From `first_call.md`, medians of 5 rounds in ms. Module is the build or the
load of the native module; render is a second rendering of the kernels the
call compiled.

| Workload | Miss | Module on a miss | Hit | Render, which a hit still pays |
|---|---:|---:|---:|---:|
| mlp-forward | 61 | 60 (98%) | 1.9 | 1.4 |
| attention-forward | 101 | 95 (94%) | 7.4 | 5.1 |
| transformer-forward | 229 | 215 (94%) | 17 | 11 |
| mlp-step | 117 | 111 (95%) | 7.7 | 4.6 |
| transformer-step | 699 | 657 (94%) | 51 | 32 |
| smollm2-forward | 2,749 | 2,389 (87%) | 469 | 298 |

The compile is most of a first call at a new size, so a hit would remove 87
to 98% of it. Graph construction takes under 0.4 ms. `first_call.md` also
gives autograd and planning, the remainder, which is slightly negative for
SmolLM2 because its second rendering takes longer than the first.

## Decision

The JIT keeps compiling per shape. A hit needs three changes, not one: leave
out the entry, keep shapes out of program stage names, and renumber the
locals of every C kernel the renderer writes. Even then, of these six
workloads only the two forward passes whose batch is outermost would hit,
which would save 60 ms (MLP) and 95 ms (attention block). The disk cache
already compiles each shape once per machine and compiler, so the saving is
one compile for each batch size that machine has not seen before. No program
in this repository calls one function at two batch sizes.

LLVM IR gains nothing from the card's change. Its kernel is one function
with every loop bound written in, and the JIT calls that function whole, so
there is no separate entry to leave out. CUDA and WGSL write the size into
the bounds check and the grid (`if (tid >= N) return;`,
`src/backends/cuda/render.cpp:351` and `:794`;
`src/backends/webgpu/render.cpp:181`).
