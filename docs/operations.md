# Operations and numerical behavior

Inputs are contiguous, row-major float32 arrays. Their shapes are fixed when
you build the expression.

## Broadcasting

Elementwise `+`, `-`, `*`, and `/` broadcast array inputs and scalar constants by aligning
dimensions from the right. Dimensions must match or one must be 1. For example, `[2,1]`
plus `[3]` produces `[2,3]`. Rank-zero arrays also broadcast.
A dimension of 0 can broadcast with 1, producing 0. It cannot broadcast with
a dimension other than 0 or 1.
Negative dimensions and element counts above `INT_MAX` are rejected.

## Matrix multiplication

`matmul(a,b)` and `a->matmul(b)` follow NumPy semantics and require inputs
with at least one dimension.
A left vector is promoted to `[1,K]`, a right vector to `[K,1]`. The contracted
K dimensions must match, leading batch dimensions broadcast, and only the
inserted dimensions are squeezed. Multiplying two vectors gives a rank-zero result.
When K is 0, the result is +0 without reading the inputs. Products and additions
round separately in float32, without FMA or fast math.

## Reductions

Free functions and matching Tensor members provide `sum`, `mean`, `min`, `max`,
and `reduce(a, ReduceKind, axes, keepdims)`. Omitted axes mean all axes;
`sum(a, std::vector<int>{})` is the identity. For generic `reduce`, use
`std::nullopt` for all axes and `std::vector<int>{}` for no axes. An empty
`std::optional<std::vector<int>>{}` (including bare `{}` in that optional
parameter) means all axes, not an empty axis vector.
Negative axes count from the end. Duplicate or out-of-range axes cause an exception.
`sum(a, std::vector<int>{-1}, true)` retains the last dimension with size 1.
Use `reduce(a, ReduceKind::Sum, std::nullopt, true)` to retain all axes.

Sum starts at +0 and visits reduction coordinates in row-major order in
float32. Mean divides the final sum by the float32 reduction size. Empty
reduction domains produce +0 for sum and quiet NaN for mean; min/max reject
an empty domain. Empty axes remain identity operations. Min/max start with the
first element, propagate NaNs, and select the right operand on ties, including
signed zeros. Operations with zero-element outputs do not read or write any buffers.

## Limits

Views, arbitrary strides, symbolic dynamic dimensions and multi-output kernels
are not supported. Invalid kernel names, unknown backends/ABIs and malformed
IR are rejected.

## Floating-point behavior

Kernels use float32 arithmetic. The generator assumes the default
round-to-nearest mode and no fast-math options. Generated C and LLVM IR
do not enforce stricter floating-point settings. Under those
assumptions the optimizer only applies rewrites that are exact for every
input, including NaN, infinities and signed zero (`x*1`, `x/1`, `x+(-0)`,
`x-(+0)`, `2*x -> x+x`, constant folding on the host). It never rewrites
`x*0`, `x-x`, `x+0` or `1/x`.

Generated constants preserve the bits of `-0.0f`, subnormals, infinities, and NaN.
The compiled tests check this bit-for-bit for C, assembly and LLVM on the Windows test host. NaN payloads
are not compared. LLVM execution tests require clang; without it, LLVM output
is still generated and checked as source.

[Back to the README](../README.md)
