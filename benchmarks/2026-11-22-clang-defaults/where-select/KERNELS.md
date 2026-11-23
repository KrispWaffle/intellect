# Kernels timed for the WHERE arm rewrite

Chosen on 2026-11-19, before any timing, for card #161's first item. Each
graph holds at least one `WHERE`; the ones marked *arm* have an ADD, SUB, MUL
or DIV that only the select reads, so their C and CUDA text changes. The rest
are controls whose text should not change. Every graph is timed on C, LLVM and
CUDA.

| Name | Graph | Shape | Expected |
|---|---|---|---|
| `sigmoid` | `sigmoid(x)` | x [1024, 1024] | arm (DIV) |
| `huber_grad` | gradient of `huber_loss(p, t)` in `p` | [1024, 1024] | arm (MUL) |
| `bce_logits` | `binary_cross_entropy_with_logits(z, t)` | [1024, 1024] | arm |
| `pow_grad` | gradients of `sum(pow(a, b))` in `a` and `b` | [1024, 1024] | arm (MUL) |
| `maximum_grad` | gradients of `sum(maximum(a, b))` | [1024, 1024] | arm (MUL) |
| `relu_grad` | gradient of `sum(relu(x) * w)` in `x` | [1024, 1024] | control |
| `leaky_relu_grad` | gradient of `sum(leaky_relu(x) * w)` in `x` | [1024, 1024] | control |
| `dropout` | `dropout(x, 0.5)` | [1024, 1024] | control |
| `max_pool_grad` | gradient of `sum(max_pool2d(x, 2) * w)` in `x` | x [8, 64, 64, 64] | control |
| `causal_softmax` | `softmax(where(causal, s, -inf))` | [8, 512, 512] | control |
| `cross_entropy_grad` | gradient of `sparse_categorical_crossentropy(z, labels)` in `z` | [512, 8192] | control |
| `clamp_grad` | gradient of `sum(clamp(x, -1, 1) * w)` in `x` | [1024, 1024] | control |
| `scatter_narrow` | `scatter_add(zeros, ids, v, 0)` | [524288, 8], 1024 ids | arm (ADD) |
| `scatter_axis1` | `scatter_add(zeros, ids, v, 1)` | [256, 4096], 64 ids | arm (ADD) |
| `embedding_grad` | gradient of `sum(gather(table, ids) * w)` in `table` | [8000, 64], 1024 ids | arm (ADD) |
| `pad` | `pad(x, 1 on each side of the last two axes)` | [64, 256, 256] | control |

A kernel "moved" when its median changes by more than the larger of 3% and
the two passes' disagreement on either side.
