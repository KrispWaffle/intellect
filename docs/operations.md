# Operations and numerical behavior

Inputs are contiguous, row-major float32 arrays, or f16, bf16, u8, u4, e2m1,
e4m3 or e8m0 arrays that each load widens to float32 (see
[narrow inputs](#narrow-inputs)).
Their shapes are fixed when you build the expression.

## Broadcasting

Elementwise `+`, `-`, `*`, `/`, `maximum`, `minimum`, `less`, `equal` and `where`
broadcast array inputs and scalar constants by aligning dimensions from the right. Dimensions must match or one must be 1. For example, `[2,1]`
plus `[3]` produces `[2,3]`. Rank-zero arrays also broadcast.
A dimension of 0 can broadcast with 1, producing 0. It cannot broadcast with
a dimension other than 0 or 1.
Negative dimensions are rejected. A shape may hold more than `INT_MAX`
elements, up to `INT64_MAX`, while nothing stores it. Generation rejects a
stored value of more than `INT_MAX` elements, a reduction of more than
`INT_MAX` terms and an index past `INT_MAX`.

## Matrix multiplication

`matmul(a, b)` follows NumPy semantics and requires inputs with at least one
dimension.
A left vector is promoted to `[1,K]`, a right vector to `[K,1]`. The contracted
K dimensions must match, leading batch dimensions broadcast, and only the
inserted dimensions are squeezed. Multiplying two vectors gives a rank-zero result.
When K is 0, the result is +0 without reading the inputs. Products and additions
round separately in float32, without FMA or fast math.

## Gather

`gather(table, ids, axis = 0)` looks up rows of `table` along `axis`, like
`numpy.take`, so an embedding lookup is `gather(embedding, tokens)`. The result
shape is `table.shape[:axis] + ids.shape + table.shape[axis+1:]`. `ids` may have
any shape, including rank 0, and a negative axis counts from the end. Ids are
float32 values, so a table with more than 2^24 rows on `axis` is rejected:
float32 represents every integer only up to 2^24.

An id selects row `k` when it equals `k`, an integer in `[0, rows)`; `-0`
selects row 0. Any other id, such as NaN, an infinity, a fraction, a negative
value or `rows` itself, selects a row of quiet NaN. Kernels have no error
channel, so a bad id shows up the way other invalid arithmetic does. Every
backend checks the id before it loads, so no id reads out of bounds. A lookup
copies the table's bits, including NaN, infinities and `-0`. With a table of
zero rows, every id is invalid; empty ids or an empty row give an empty result.

The table gradient is `scatter_add(expand(tensor(0.0f), shape), ids, g, axis)`,
a scatter-add into a +0 table. Each table element starts at +0 and adds,
in ascending id order (row-major over `ids`), the upstream gradient at every
position whose id selects its row. An invalid id adds nothing to any row, and
the ids get zero gradient. The result is bit-identical to the dense
`sum(where(equal(ids, k), g, 0))` over id positions, NaN and infinities
included: a position whose id differs adds +0 there, which leaves the sum
unchanged because a sum that starts at +0 is never -0. On C, LLVM and
assembly the gradient is a [CPU scatter](performance.md#cpu-scatters): it
writes the +0 table, then adds each position's gradient to the row its id
names. Its work grows with the table plus the ids times the row width, the
cost of a plain loop. On CUDA, a tall table of narrow rows is a
[CUDA walk](performance.md#cuda-walks): the same walk, with a thread for each
column of a group of rows. Other rows of 8 or more, and narrower rows with
enough ids, take a [CUDA scatter](performance.md#cuda-scatters): warps over
each row's columns compare every id with the row once and add the gradient of
each position that names it, without atomics or sorting. Narrower rows keep
one thread per table element, which compares every id with its row.

A gather reads its table and ids from buffers, like a matmul's operands: an
expression in either position takes a stage of its own first, and the gather's
result is stored for its consumers. A gather or scatter reads a broadcast
constant, such as `expand(tensor(0.0f), shape)`, as the constant, with no stage
or buffer.

One reader takes the rows without a stored copy: a reduction whose fused
operand reads the gather once, such as `sum(gather(table, ids) * x, {2})`,
looks each row up in the table inside its own loop
([gathered rows](performance.md#gathered-rows)). The values, the NaN of an id
that names no row included, are the ones a stored gather gives.

## Scatter

`scatter(table, ids, values, axis = 0)` and `scatter_add(table, ids, values,
axis = 0)` are gather's inverses. They return `table` with `values` written
into the rows that `ids` name along `axis`: `scatter` replaces those rows and
`scatter_add` adds to them. `values` must have the shape that
`gather(table, ids, axis)` gives, and the result has the table's shape. They
are `torch.index_copy` and `torch.index_add` for ids of any shape. There is no
elementwise `torch.scatter`, which takes an index for every value.

Ids follow gather's rule: an id names row `k` when it equals `k`, an integer in
`[0, rows)`, and `-0` names row 0. Any other id writes nothing. Positions apply
in row-major order over `ids`. When several name one row, `scatter` keeps the
last position's value, where PyTorch's result is nondeterministic, and
`scatter_add` adds each value to the table element in turn, in float32. So
adding 1 and then 1 to 2^24 gives 2^24, where adding their sum would give
2^24 + 2. An element that no id names keeps the table's bits, `-0` and NaN
included, and `scatter` copies the values' bits. Empty ids return the table.

The gradients are PyTorch's. For an upstream gradient `g`, `scatter_add` passes
`g` to the table and `scatter` passes `g` with the rows that ids name set to
+0. Each position's values get `gather(g, ids, axis)`, the gradient of the row
it writes, so with repeated ids every position gets that row's gradient, even
in `scatter`, where only the last one reaches the result. An invalid id writes
nothing, so its values get +0, where `gather` would give NaN. The ids get zero
gradient. The values gradient builds `arange(rows)` on the host to tell valid
ids apart, so its kernel takes one extra input binding.

On C, LLVM and assembly a scatter is a [CPU scatter](performance.md#cpu-scatters),
which copies the table and then applies each id position to its row. On CUDA,
a tall table of narrow rows is a [CUDA walk](performance.md#cuda-walks): the
same walk, with a thread for each column of a group of rows. Other CUDA
scatters are a [CUDA scatter](performance.md#cuda-scatters) when their rows are wide
enough: warps over each row's columns copy it and apply the positions whose id
names it. Narrower CUDA rows, and WebGPU, compute each result element in its
own thread, which compares every id with its row, so a scatter there does one
comparison per table element and id position. Every backend gives each element the same updates in the same
order, so they agree bit for bit. A scatter reads its
table, ids and values as a gather reads its operands, so the +0 values of
`scatter`'s table gradient take no buffer.

A scatter into a [resident](api.md#updating-captured-tensors) `jit()` tensor
that is the tensor's new value need copy no table at all: a C or WebGPU
program, and a CUDA or Nerve one when asked,
[updates the tensor in place](api.md#states-updated-in-place), and the stage
is an [in-place scatter](performance.md#in-place-scatters), with the same
bits.

## Reductions

`sum`, `mean`, `min`, `max` and `reduce(a, ReduceKind, axes, keepdims)` build
reductions. Omitted axes mean all axes;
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

Under `Default`, the default schedule, C and LLVM kernels split a sum or
mean of 16 or more terms over a run of trailing axes, such as a row, into `n`
partial sums, which the native compiler can keep in vector registers: 8, and 16
from 128 terms. Numbering the terms in the row-major order
above, term `r` adds into partial sum `s[r % n]`, each partial sum adds its
terms in ascending order from +0, and `s[j + h]` then adds into `s[j]` for
`h = n/2, n/4, ..., 1`; for 8 partial sums that is
`((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7))`. Mean divides that total
by the reduction size. A sum that splits and whose terms call `exp`, `log`,
`tanh`, `erf`, `pow`, `sin` or `cos` adds into 8 partial sums. An explicit plan may ask for another power of two `n` of
partial sums ([loop transformations](performance.md#loop-transformations)),
added the same way. Split sums round differently from `Baseline` but give the same
bits on every call, and a sum of `-0` terms is still +0. On CUDA `Default`
reassociates sums and means in [tree reductions](cuda.md#tree-reductions) and
[row groups](performance.md#cuda-row-groups), and on WebGPU in
[workgroup reductions](webgpu.md#generate-wgsl); assembly
keeps the sequential order. So under `Default` a sum or mean may round
differently from `Baseline` on every backend but assembly, while min, max and
every other operation keep `Baseline`'s bits; `Baseline` is the mode that
keeps the sequential order everywhere. The
[mode contract](performance.md#graph-optimization-versus-schedules) bounds the
difference. [CPU split sums](performance.md#cpu-split-sums) has
the CPU selection rules and measurements.

## Argmax, argmin and cumsum

`argmax(x, axis, keepdims = false)` and `argmin` return the index of the first
maximum (minimum) along `axis` as float32 values, like gather ids, so
`argmax(logits, -1)` gives greedy predictions. As in PyTorch, NaN counts as
both the maximum and the minimum, so a row holding NaN gives the index of its
first NaN. `-0` and `+0` tie, so the first of them wins, and a row of `-inf`
gives 0. An empty axis throws, as in PyTorch, and so does an axis longer than
2^24, beyond which float32 cannot represent every index. The result has no
gradient. Each is `min(where(hit, positions, inf), axis)`, where `hit` marks the
elements equal to the row's `max` (`min`), or its NaNs when that is NaN, so it
reduces each row twice.

`cumsum(x, axis)` returns running sums: element `i` along `axis` is the sum
of `x[0]` to `x[i]` in float32, starting from +0 like `sum`. So `cumsum` of
`[-0]` is `+0`, as in PyTorch, and a NaN in `x` makes its own sum and every
later one in the row NaN. `cumsum` is a log-step scan. For `k` = 1, 2, 4
and so on below the axis length `n`, one step adds to each element the value
`k` positions before it, or `-0` within `k` of the start, which is exact
because `x + (-0)` is `x` for every `x`. A last addition of +0 starts the sums
at +0. So element `i` adds its terms as a tree, not in ascending order, and can
round differently from a sequential sum and from PyTorch, whose CPU kernel
accumulates float32 in double. Where partial sums overflow, the order also
decides which sums are infinite or NaN: `[inf, -FLT_MAX, -FLT_MAX, FLT_MAX]`
gives `[inf, inf, NaN, inf]`. The gradient is the same scan run from the end
of the axis, so position `j` gets the sum of the upstream gradient at positions
`j` to the end. On an axis of length 1 it is the upstream gradient itself, as in PyTorch,
so an upstream `-0` stays `-0`.

An axis of length `n` costs `ceil(log2 n)` additions per element plus the +0,
about 10 per element at `n` = 1024. The steps are elementwise additions, so
every backend and schedule computes the same bits. Each step is its own stage,
with the +0 in the last, and every step but the last stores a buffer the size
of the input, so `cumsum` takes `ceil(log2 n)` stages, or one when `n` is 1,
and `ceil(log2 n) - 1` scratch buffers. A step reads only the one before it,
so a CUDA kernel with its default scratch sharing and a C program's storage
plan hold two of them at a time (measured for `n` from 256 to 50,000); a C,
LLVM or assembly kernel from `Kernel::compile`, and a CUDA kernel with
`reuse_scratch` off, allocate each. On CUDA each step is a launch: on an
RTX 5070 the scan took 1 to 9 us more per call than the single-launch
quadratic sum it replaced, for one row up to `n` = 1024 and 64 rows up to
`n` = 256 ([#213](https://github.com/KrispWaffle/intellect/pull/213)). A
single-launch scan is not built, since no example, suite program or model
decoding calls `cumsum`
([census](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-26-fp-leftovers.md)).

`argmax` and `argmin` build `arange(n)` on the host, so their kernels take the
positions as one extra input binding.

## Math and comparisons

`exp`, `log`, `tanh`, `erf`, `sin`, `cos`, `sqrt`, `abs`, `relu`, `clamp` and
unary `-` apply elementwise and keep the shape. `pow(a, b)` raises `a` to `b`
elementwise and broadcasts like the other binary operations; `pow(a, y)` with a
float `y` is `pow(a, tensor(y))`. `relu(x)` is `maximum(x, 0)`,
`clamp(x, lo, hi)` is `minimum(maximum(x, lo), hi)` and `-x` is `x * -1`. `maximum` and `minimum`
follow the min/max reductions: a NaN lhs propagates and ties select the rhs.
`less(a, b)` and `equal(a, b)` return `1.0f` where the comparison holds and
`0.0f` elsewhere, so they can be used as masks. A NaN operand compares false.

Because ties select the rhs, `clamp` returns the bound for a value equal to it,
so `clamp(-0, 0, hi)` is `+0` where PyTorch returns `-0`. NaN stays NaN,
`clamp(x, 0, inf)` equals `relu(x)` bit for bit, and with `lo > hi` every other
value becomes `hi`, as in PyTorch. The gradients of `clamp(x, 0, inf)` and
`relu(x)` differ at NaN and +inf; see
[Gradients and training](api.md#gradients-and-training). `abs` clears the sign bit, so `abs(-0)` is
`+0`.

`where(condition, a, b)` broadcasts all three inputs and selects `a` for a
nonzero condition (including NaN), otherwise `b`. Both signed zeros are false.
Selection preserves the chosen value without multiplying the unchosen value
by zero. Both input expressions may still be evaluated.

`sqrt` is correctly rounded and `abs` is exact on every backend. In C
kernels, `exp`, `log`, `tanh`, `erf`, `sin` and `cos` are intellect's
own float32 functions, `intellect_expf` to `intellect_cosf`, which each
kernel defines before its stages and the native compiler inlines. They are
straight-line float and integer arithmetic with no library call or branch,
so a loop around a call vectorizes. They give the same bits with any
compiler that rounds float32 operations to nearest and does not contract
them, which the JIT's flags ensure
([floating-point behavior](#floating-point-behavior)), and the host's
`intellect_math::Host` gives the same bits too. Each is within 1 ulp of the
exact result, measured against a float64 reference:

| Function | Worst error | Measured over |
|---|---:|---|
| `exp` | 0.952 ulp | every float32 input |
| `log` | 0.628 ulp | every float32 input |
| `tanh` | 0.514 ulp | every float32 input |
| `erf` | 0.764 ulp | every float32 input |
| `sin` | 0.904 ulp | every float32 input |
| `cos` | 0.936 ulp | every float32 input |

The functions follow SLEEF 4.0.0's float32 functions of 1-ulp accuracy
(`xexpf`, `xlogf_u1`, `xtanhf`, `xerff_u1`, `xsinf_u1`,
`xcosf_u1` in `src/libm/sleefsimdsp.c`, with the double-float arithmetic of
`src/common/df.h` on its path without fused multiply-add), under the Boost
Software License 1.0, whose text `src/render/math_functions.hpp` carries.
They differ from SLEEF in three places. `tanh(x)` is `x` below 2^-13, where
SLEEF's division is 1 ulp off, and 1 from `13 ln 2`, where SLEEF's 1 from
`12.5 ln 2` is 1 ulp off. `erf(x)` is `x + 0.128379167 x` below
`1e-4`, which rounds a subnormal result once where SLEEF's double-float
product rounds it twice, 1.98 ulp off. And every select is a select, never a
branch, with each float-to-int conversion of a value bounded first, because
C leaves an out-of-range conversion undefined. tinygrad's
`tinygrad/codegen/decomp/transcendental.py` (MIT licence) ports the same SLEEF
code but computes `exp(x)` as `exp2(x * log2(e))`: rounding the product to
float32 errs by up to half an ulp of it, which multiplies the result by up to
`2^(2^-24 |x log2 e|)`, tens of ulps for results near the float32 range.
intellect keeps SLEEF's Cody-Waite reduction.

C kernels call the C library's `powf`, since SLEEF's double-float `pow`
ported the same way ran no faster than it at `-march=native` on a Ryzen 7
7800X3D and at 0.68 of its speed on a Core i7-12700
([Math function measurements](performance.md#math-function-measurements)).

A compiler that knows a call's argument while it builds a C kernel, such as a
`stateless_uniform` draw from a constant seed, may evaluate the call itself,
through the same float32 arithmetic, so the result has the kernel's bits.

LLVM IR calls the target's math library: the `llvm.exp`, `llvm.log`,
`llvm.pow`, `llvm.sin` and `llvm.cos` intrinsics, and `tanhf` and `erff`
because LLVM before 19 has no `llvm.tanh` intrinsic and LLVM has no `erf`
intrinsic. CUDA calls CUDA's: `expf`, `logf`, `tanhf`, `erff`, `powf`,
`sinf` and `cosf`. Each library's error bounds differ from intellect's
functions', so LLVM's and CUDA's results can differ from C's by a few ulps.
intellect's functions pay only in vector lanes: LLVM IR compiles for the
baseline x86-64 target, where SSE2's four lanes run all but `exp` slower than
the C library, and a GPU's own functions are 3 to 11 times as fast as them
([Math function measurements](performance.md#math-function-measurements)).
A compiler that knows a library call's argument while it builds an LLVM
kernel, or a C kernel's `powf`, may evaluate the call itself, correctly rounded, so the result can
differ from the library's by the library's error: clang 18 does so for
`tanhf` and `llvm.exp` with a constant argument. `codegen.fuzz` accepts either
result where a call's argument equals such a value. The tests hold every
backend within `1e-6 * max(1, |reference|)` of a float64 reference. The
bit-for-bit guarantees below do not cover these functions across backends.
`tanh` and `erf` return `+-1` for large `|x|` without overflow and keep the
sign of `-0`. `tanh` stays accurate near zero, including subnormals, and
`erf` stays accurate down to `FLT_MIN`; below it, `erf(x)` is a subnormal
that cannot hold `2/sqrt(pi) x` to full precision.

`pow` follows C's `powf` at special values, as PyTorch does. `pow(x, 0)` is 1
even for NaN `x`, `pow(1, y)` is 1 even for NaN `y`, and `pow(-1, +-inf)` is 1.
A negative finite base with a finite non-integer exponent gives NaN. An odd
integer exponent keeps the sign of a negative base or `-0`, through overflow
and underflow: `pow(-0, -1)` is `-inf` and `pow(-2, -201)` is `-0`. Results
beyond the float32 range overflow to infinity.

C kernels write `pow` with a constant exponent of 1 as `x`, 2 as `x * x`, -1
as `1 / x` and 0.5 as `fabsf(sqrtf(x))`, or `+inf` for `-inf`, exactly or
correctly rounded as a C compiler writes them from `powf`; every other
exponent calls `powf`. In LLVM IR clang compiles an exponent of 2
as `x * x`, -1 as `1 / x` and 0.5 as a square root, and exponents 0 and 1
become `1` and `x`. A correctly rounded result can differ from
the library's `powf` by 1 ulp, and the square root of a
finite negative base gives a NaN with the sign bit clear where glibc's `powf`
sets it. This was measured over every float32 input with clang 21.1 and
glibc 2.43, and on sampled inputs with clang 18.1 and glibc 2.39. Another
compiler may replace other exponents, so `codegen.fuzz` compares
constant-exponent `pow` within 1 ulp.

`sin` and `cos` stay accurate for arguments as large as `FLT_MAX` and near
multiples of pi, and give NaN at infinities. `sin` keeps the sign of `-0` and
stays accurate near zero, including subnormals.

The x86 assembly backend has no `exp`, `log`, `tanh`, `erf`, `pow`, `sin` or
`cos` and rejects them with an error naming the C or LLVM backend.

## Softmax and logsumexp

`nn::softmax(x, axis = -1)`, `nn::log_softmax(x, axis = -1)` and
`nn::logsumexp(x, axis = -1, keepdims = false)` are expressions of `max`, `exp`,
`sum`, `log` and division over one axis. They run on C, LLVM IR and CUDA, and
the x86 assembly backend rejects them like `exp` and `log`. They follow PyTorch,
including rows of infinities and NaN:

- `softmax` and `log_softmax` subtract the row max before `exp`. A row whose
  max is infinite or NaN is NaN everywhere: an all `-inf` row, a row holding
  `+inf`, or a row holding NaN. A `-inf` entry in a row with a finite max gives
  softmax `+0` and log_softmax `-inf`.
- `logsumexp` subtracts a finite shift, then adds it back. The shift is the
  row max when finite, `FLT_MAX` for a `+inf` max and zero for a `-inf` max.
  This keeps finite entries from overflowing in `exp`, including their backward
  path beside `+inf`. A row holding NaN gives NaN. Otherwise an all `-inf` row
  gives `-inf` and a row holding `+inf` gives `+inf`.
- Over an empty axis, `softmax` and `log_softmax` return the empty input and
  `logsumexp` returns `-inf`. These results call neither `exp` nor `log`, so the
  assembly backend accepts them.

Gradients come from the same expressions and also match PyTorch on those rows.
They are NaN for the softmax and log_softmax rows above. The logsumexp gradient
is the upstream gradient times `exp(x - logsumexp(x))`, so `[1000, +inf, FLT_MAX]` gets
`[0, NaN, 0]` and an all `-inf` row gets NaN. The max is detached and gets no
gradient, because the result does not depend on the shift in exact arithmetic.

Each step rounds in float32, and `exp` and `log` round as described above, so
results can differ by a few ulps between backends. The tests hold C, LLVM and
CUDA within `1e-6 * max(1, |reference|)` of PyTorch's float64 formulas.

## Activations

`nn::sigmoid(x)`, `nn::silu(x)`, `nn::gelu(x)` and `nn::gelu_tanh(x)` are
elementwise expressions of `exp`, `tanh`, `erf`, `where` and arithmetic. They
run on C, LLVM IR and CUDA, and the x86 assembly backend rejects them like
`exp`.

- `sigmoid(x)` is `1 / (1 + exp(-x))`. It is computed as `1 / (1 + e)` for
  `x >= 0` and `e / (1 + e)` for `x < 0`, with `e = exp(-|x|)`. `e` stays in
  `(0, 1]`, so no forward or backward step overflows for any finite `x`. Large
  negative values give `+0` or a subnormal, large positive values give 1, and
  the gradient there is 0. `sigmoid(-inf)` is 0 and `sigmoid(inf)` is 1.
- `silu(x)` is `x * sigmoid(x)`. As in PyTorch, `silu(-inf)` is NaN
  (`-inf * 0`) and the gradient is NaN at both infinities. Unlike PyTorch, the
  gradient is also not finite when the float32 product of `x` and the upstream
  gradient overflows, which for an upstream gradient near 1 takes `|x|` near
  `FLT_MAX`.
- `gelu(x)` is `0.5 x (1 + erf(x / sqrt(2)))`, PyTorch's default `gelu`.
  Like PyTorch's kernel, it multiplies by `1/sqrt(2)` instead of dividing by
  `sqrt(2)`. Large positive values return `x`, and large negative values and
  `-0` return `-0`, as PyTorch's float64 kernel and its scalar float32 path do;
  its vectorized float32 CPU path returns `+0` there. As in PyTorch,
  `gelu(-inf)` is NaN and the gradient is NaN at both infinities. Unlike
  PyTorch, the gradient is also NaN once the float32 product of `x / 2` and
  the upstream gradient overflows, which needs an upstream gradient above 2 in
  magnitude.
- `gelu_tanh(x)` is `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`, which
  is PyTorch's `gelu(x, approximate="tanh")`. Large positive values return `x`
  and large negative values return `-0`. As in PyTorch, `gelu_tanh(-inf)` is
  NaN and the gradient is NaN at both infinities. The gradient is also NaN
  once the float32 `x * x` overflows (`|x|` above about `1.8e19`), as in
  PyTorch's float32 kernel.

NaN inputs give NaN values and gradients. Each step rounds in float32, and
`exp`, `tanh` and `erf` round as described above. The tests hold C, LLVM and
CUDA within `1e-6 * max(1, |reference|)` of float64 formulas, and the C backend
within `4 * 2^-23 * max(1, |reference|)` of PyTorch in float64.

`nn::leaky_relu(x, negative_slope = 0.01)` is `x` where `x > 0` and
`negative_slope * x` elsewhere, PyTorch's `leaky_relu`. It is computed as
`x * where(x > 0, 1, negative_slope)`, so it needs no math library and runs on
every backend, including x86 assembly. Each value and gradient is one float32
product, rounded as in PyTorch's float32 kernel. NaN stays NaN, `-0` gives
`negative_slope * -0`, and with `negative_slope` 0, `-inf` gives NaN
(`-inf * 0`), as in PyTorch. The gradient is the upstream gradient where
`x > 0` and the upstream gradient times `negative_slope` elsewhere, including
at 0 and at NaN, as in PyTorch.

## Normalization

`nn::layer_norm(x, normalized_shape, weight, bias, eps)` and
`nn::rms_norm(x, normalized_shape, weight, eps)` are expressions of `max`,
`mean`, `sqrt`, division and arithmetic over the trailing axes that
`normalized_shape` names, called a row here:

- `layer_norm` is `(x - mean) / sqrt(var + eps) * weight + bias` with the
  biased variance, the mean of the squared deviations. Each row whose range
  is finite is first shifted by its detached max, so a constant row centers to
  exactly 0 and returns `bias` exactly, as PyTorch's kernel does. `x - mean(x)` would leave
  the mean's rounding, multiplied by `1/sqrt(eps)`. The shift does not change
  the exact result and gets no gradient.
- `rms_norm` is `x / sqrt(mean(x^2) + eps) * weight`, with `eps` nullopt meaning
  float32's epsilon, `2^-23`. A zero row stays zero.
- Each element is divided by its row's root. Multiplying by one reciprocal per
  row instead, as PyTorch's kernels do, made SmolLM2-360M decoding 0.9% to
  1.0% faster on an RTX 5070 and 0.5% to 0.7% on an RTX 3060 Ti, where the
  training steps read 1% to 3% slower and GPT-2 decoding up to 1.1% slower,
  so the norms keep the division
  ([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-26-fp-leftovers.md)).
- NaN and infinities follow PyTorch's formulas. A `layer_norm` row holding
  either is NaN, and so is an `rms_norm` row holding NaN. An `rms_norm` row
  holding an infinity is NaN there and signed zero elsewhere.
- Squares are summed in float32, and they overflow above about `1.8e19`. A
  `layer_norm` row that deviates from its mean by more returns `bias`, where
  PyTorch's float32 kernel returns NaN. An `rms_norm` row holding a larger
  element returns signed zeros, as PyTorch's float32 kernel does.
- An empty batch, or a `normalized_shape` holding 0, gives an empty result.

The tests hold the C backend within `4 * 2^-23 * max(1, |reference|)` of
PyTorch in float64 for values and `8 * 2^-23 * max(1, |reference|)` for the
gradients of the input, weight and bias, including rows offset by `1e4`, a
spread of `1e18` and a single normalized element. A `layer_norm` row whose
variance is 0 or far below `eps`, such as a constant row or a spread of
`1e-20`, has an input gradient of about `(g - mean(g)) / sqrt(eps)` for
upstream `g`, so float32 rounding of `g` is amplified by `1 / sqrt(eps)`. Those
rows are held within `2^-23 / sqrt(1e-5) * max(1, |reference|)`. PyTorch's own
float32 kernel misses that bar on such rows.

## Convolution and pooling

`nn::conv2d(x, weight, bias = nullptr, stride = 1, padding = 0, dilation = 1, groups = 1)`,
`nn::max_pool2d(x, kernel_size, stride = kernel_size, padding = 0, dilation = 1, ceil_mode = false)`
and
`nn::avg_pool2d(x, kernel_size, stride = kernel_size, padding = 0, ceil_mode = false, count_include_pad = true)`
follow `torch.nn.functional` on `x` `[N, C, H, W]`. Each spatial argument is an
`int` for both axes or a `{height, width}` pair, and `weight` is
`[out, C / groups, kH, kW]`. They are expressions of `pad`, `slice`,
`reshape`, `expand`, `sum` and elementwise operations, so they run on every
backend, x86 assembly included. The pools' gradients come from those
operations, and `conv2d`'s from a rule of its own.

- An axis of `size` gives `(size + 2 padding - dilation (kernel - 1) - 1) / stride + 1`
  outputs, rounded down. With `ceil_mode` it rounds up, unless the last window
  would start after the input. Fewer than one output
  throws `std::invalid_argument`, and so do a kernel, stride, dilation or
  `groups` below 1, negative padding, `groups` that do not divide the weight's
  outputs, input channels other than `C / groups` times `groups`, and a bias
  other than `[out]`. As in PyTorch, the pools take an empty batch but reject
  an empty channel or spatial axis and padding above half the kernel.
- `conv2d` pads `x` with +0 and computes each output as one sum: from +0, it
  adds the products of input and weight in this loop order, outermost first:
  the group's input channels, kernel rows, kernel columns. The bias comes
  last. Padding takes part in the products, so an infinite or NaN weight that
  meets padding gives NaN, as an explicit zero `pad` before `conv2d` would.
  Every backend and schedule adds in this order, except that CUDA `Default`
  may sum an output of 32 or more products as a
  [tree](performance.md#cuda-tree-reductions) when there are at most 1,024
  outputs. PyTorch adds in another order, so results differ from it by
  rounding.
- `conv2d`'s gradients come from a rule of its own, not from the operations
  above, and each is one sum in a fixed order. With `g` the gradient of the
  output, the weight's adds `x` times `g` from +0 in the loop order batch,
  output rows, output columns, with padding as +0 inputs. The input's adds
  `g` times the weight from +0 in the loop order: the group's output channels,
  kernel rows from last to first, kernel columns from last to first. It reads
  `g` spread over the input's positions, with `stride - 1` zeros between
  neighbors and zeros past each edge, and a tap that falls on such a zero
  multiplies the weight by +0. That is exact for finite weights; an infinite
  or NaN weight makes the input gradient NaN wherever it meets such a zero,
  where PyTorch adds only the products that exist. CUDA `Default` may sum these
  as trees too, under the same condition. The bias's gradient is that of an
  `add`.
- `max_pool2d` keeps each window's first maximum in row-major order, and a NaN
  takes over from any value, so a window holding NaN gives its last NaN. The
  kept element gets the gradient: the first of tied maxima and the last NaN,
  as in PyTorch. Padding is `-inf`, so a window whose input elements are all
  `-inf` keeps its first position even when that is padding, and its gradient
  is lost; PyTorch sends it to the first input element. The selection adds
  `-0` once per other window position, so the result keeps the kept
  element's bits, except that a NaN may come back as another NaN, as with
  `concat`.
- `avg_pool2d` sums each window from +0 in row-major order, padding as +0, and
  divides by the window's size within the padded input, or within the input
  without `count_include_pad`. A `ceil_mode` window's part past the padded
  input never counts. That is PyTorch's float32 sum and division, so a window
  of `-0` averages to +0.

`conv2d` reads the padded input through a window view, `[N, C, kH, OH, kW, OW]`
built from `reshape`, `expand` and `slice` alone, multiplies it by the weight
with broadcasting and sums the product, which no schedule stores, so the
forward is one reduction. Every backend stores
[a pad the sum reads more than once](performance.md#reduction-prologues), as
overlapping windows or several output channels per group read it, so such a
padded convolution with one group takes 3 stages forward with a bias and 2
without. One that reads each padded element once, such as a 1x1 convolution
with one output channel per group, reads its pad in the sum and takes 2 and 1.
With more groups the sum is reshaped, which takes a stage of its own when
there is no bias. Backward, the input and weight gradients take one sum each.
The weight gradient reads the padded input through a view of its own, so a
step that also computes the output stores the padded input once and both sums
read it in place, and the input gradient's sum reads the spread upstream
gradient from a stored buffer when it reads it more than once. Convolutions of
one input with the same geometry share one window view, which each reads in
place. No schedule stores the products. On CUDA, a convolution whose input
draws random numbers, as `nn::dropout` does, or is read through a `permute`
that spreads neighboring threads' loads, and that has no pad it reads more than
once per element, stores that input instead, such as the dropout's output or
the permuted input, and the sum reads it in place
([reduction prologues](performance.md#reduction-prologues)).

With stride 1, padding 1 and the default options, a 3x3 pool takes 2
stages forward, the padded input and then the windows read from it. Backward
through `sum(y * y)`, `avg_pool2d` takes 6 stages and `max_pool2d` 4: the
padded input, the kernel position each window keeps, `y`, and the input
gradient. With a 7x7 kernel and padding 3 they take 10 and 4, on every
backend. For each kernel position, the upstream gradient `2y` and the input
gradient both read the mask of windows whose kept maximum sits there, one
comparison of the stored kept position with a constant, so each of the two
stages evaluates the mask instead of reading it stored
([stored and recomputed values](performance.md#stored-and-recomputed-values)).
A backward that does not read `y`, such as through `sum(y)`, takes 3.

The shared numeric cases hold every backend, x86 assembly and CUDA included, bit
for bit to references that add in the orders above, including NaN, infinities,
signed zeros, ties, `ceil_mode` and an empty batch. Against PyTorch in float64,
the tests hold the C backend within `4 * 2^-23 * max(1, |reference|)` for
`conv2d` values and `8 * 2^-23 * max(1, |reference|)` for its gradients, each
one float32 sum of up to 60 products. `max_pool2d` values match exactly, and pooling
gradients and `avg_pool2d` values stay within `2 * 2^-23 * max(1, |reference|)`.

## Shape operations

- `reshape(a, shape)` keeps the row-major element order. One dimension may be
  `-1` and is inferred. `flatten(a, start_dim)` merges `start_dim` and every
  later dimension into one, so `flatten(x, 1)` turns `[N,1,28,28]` into `[N,784]`.
- `permute(a, order)` reorders axes: output axis `d` is input axis `order[d]`.
  `transpose(a, axis0, axis1)` swaps two axes; the defaults swap the last two.
- `expand(a, shape)` broadcasts to a larger shape under the broadcasting rules.
- `slice(a, axis, start, stop, step = 1)` takes `a[..., start:stop:step, ...]`
  on `axis` with Python's rules, as PyTorch does: a negative `start` or `stop`
  counts from the end, both clamp to `[0, n]`, and `start >= stop` gives an
  empty axis. `step` must be positive.
- `pad(a, widths, value = 0)` surrounds `a` with `value`, like NumPy's constant
  `pad`: `widths` holds one `{before, after}` pair per axis, both nonnegative.
  Padding an empty tensor gives `value` everywhere.
- `concat(tensors, axis = 0)`, `stack(tensors, axis = 0)` and
  `split(a, size, axis = 0)` or `split(a, sizes, axis = 0)` follow `torch.cat`,
  `torch.stack` and `torch.split`. `concat` needs equal ranks and equal extents
  off `axis`. `stack` needs equal shapes and inserts the new axis at `axis`,
  which counts over the result's rank. `split` returns slices: chunks of `size`
  elements, the last possibly shorter, or the given `sizes`, which must sum to
  the axis length. An empty axis splits into one empty chunk.

`slice` and `pad` copy their operand's bits, and `pad` writes `value`'s bits,
NaN payloads included. `concat` pads each part with `-0` and adds the parts,
which is exact because `x + -0` is `x` for every `x`, signed zeros and
infinities included. A NaN stays NaN, but its payload follows the arithmetic
NaN rules: CUDA returns its canonical NaN. `stack` is a `concat` of reshapes.

A movement that would change nothing returns its operand, and so do a `slice`
or `pad` that covers it and a `concat` or `split` of one part. Movements copy
nothing in every schedule mode: fused loops read the operand at the broadcast
index for `expand`, the same flat index for `reshape`, and the permuted index
for `permute`. An operand that is an expression is evaluated at that index.
On the CPU, those indices are sums of [loop indices](performance.md#cpu-loop-nests). A
value below a fused `reshape` or `permute` that also has another consumer, or
that two stages read, is evaluated once per path unless the plan stores it,
and the plan stores it when evaluating it twice costs more than a store
([stored and recomputed values](performance.md#stored-and-recomputed-values)).
A node that reads a value
twice, as `d * d` does, evaluates it once and counts as one consumer, so
`transpose(d * d)` is one stage. A fused `slice` reads its
operand at `start + step * c` on each axis, and a fused `pad` at `c - before`,
selecting `value` where that falls outside the operand. Index arithmetic has no
signed values, so `pad` tests `c - before` as an unsigned int and reads a
clamped index. The same rule applies below a `slice` or `pad` that has
another consumer. Reshapes, permutes, slices and broadcasts of an input, of a
stored result, or of a shared `pad`, which is stored, cost no more than the
load a stored copy would: each consumer reads that data in place, as every
window of the pools reads the stored padded input. A `pad` that a sum reads more than once per element
is stored too, so the sum's terms read it in place. Such a view of stored data
is read in place even when two stages evaluate it, as two convolutions of one
input share a window view. A matmul never reads a `slice` or `pad` in place, and neither
does a CUDA [row group](performance.md#cuda-row-groups): a matmul operand
takes a stage of its own, and a reduction over a slice or pad of its rows runs
as ordinary reduction stages.
A matmul reads a contiguous `reshape` of an input or of a matmul or reduction
result in place on every schedule. Only a CUDA tile also reads a transposed
operand in place, such as `k` in `matmul(q, transpose(k))`; other schedules copy
it first, because their strided reads measured slower than the copy. CUDA
`Default` tiles an ordinary 2D matmul with at least 32 output rows
and columns, a batched one of that size whose right operand is a view, and any
matmul from the
[size threshold](performance.md#the-tile-size-threshold), to read such an
operand in place, except that it copies the transposed left operand of a 2D
matmul whose right operand is not a view too, and tiles the copy, for the
shapes where that was faster
([strict tiled matmul](performance.md#strict-tiled-matmul)). A
`reshape` of a transposed operand, even one that only adds a size-1 axis, is
copied, and so is a chain over any other expression, because a matmul reads
each operand element many times. Reduction operands outside a
[fused prologue](performance.md#reduction-prologues) or a CUDA
[row group](performance.md#cuda-row-groups), shared intermediates and
returned outputs also still materialize, so a `reshape` or `permute` in one of
those positions takes a stage of its own.

## Random numbers

`stateless_uniform(seed, shape, stream = 0)` draws uniform floats in `[0, 1)`
inside the kernel, so a draw costs no host work or transfer. `seed` is a tensor
with one element and `stream` an unsigned 32-bit integer. Element `i`, its
row-major index in `shape`, is `(h >> 8) * 2^-24`, where

```text
h = mix(mix(i) ^ mix(mix(bits(seed)) ^ stream))
```

on unsigned 32-bit integers, `bits(seed)` is the seed's float32 bit pattern and
`mix` is lowbias32 from [hash-prospector](https://github.com/skeeto/hash-prospector):
`x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; x ^= x >> 16`.
Each value is a multiple of 2^-24 below 1, which float32 holds exactly.

The value depends only on the seed's bits, the stream and the index, never on
how the expression reads it: a view, a broadcast, a reduction loop or a CUDA
row group gets the same bits on every backend and schedule. The compiled tests
hold C, LLVM, assembly and CUDA to this formula bit for bit. An ARRAY seed can
change between runs of one compiled kernel, which draws anew; `+0` and `-0`
are different seeds. On one stream, different seed bits give different draws.
Pairs on different streams share their mixed key with probability 2^-32, and
then draw the same values. No gradient flows to `seed`.

## Integer and boolean values

Every value a kernel computes is float32, by design. Token ids, class labels, gather and scatter
ids and the indices `argmax` and `argmin` return are float32 integers, exact up
to 2^24 in magnitude. Comparisons return `1.0f` or `0.0f`, and `where` treats
any nonzero condition as true, so a mask is a float32 tensor of zeros and
ones. There is no integer or boolean dtype and no integer arithmetic: `/`
divides in float32 and does not truncate. u8 and u4 inputs hold unsigned
integers, but each load widens them to float32 as well. `nn::load` widens
integer and BOOL safetensors to float32 unless asked to keep an unsigned
integer's bytes as u8, u4, e2m1, e4m3 or e8m0 codes, keeps F16, BF16 and
F8_E4M3 as
[narrow inputs](#narrow-inputs) unless asked to widen them, and rejects
values float32 cannot hold exactly (see [checkpoint files](api.md#checkpoint-files)). Computing in float16 or
bfloat16 is future work.

## Narrow inputs

An input can keep its elements in a narrow storage type, and every kernel load
of an element widens it exactly to float32. `tensor(shape, StorageType::F16,
bits)` or `StorageType::BF16` keeps 16-bit float patterns: subnormals, `-0`,
infinities and NaN payloads keep their values, and a signaling NaN stays
signaling. `packed(shape, StorageType::U8, bytes)` keeps one unsigned integer
per byte, and `StorageType::U4` two per byte, element `i` in bits
`(i & 1) * 4` of byte `i >> 1`, the order in which MLX packs its 4-bit weights;
each widens to its integer value. `StorageType::E2M1`, `E4M3` and `E8M0` keep
the OCP microscaling formats that NVFP4 and MXFP8 weights are built from, and
`packed()` takes their bytes too. E2M1 packs two 4-bit floats a byte in U4's
order, which is NVFP4's: a sign, two exponent bits and one mantissa bit, so
±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4 and ±6, with no infinity or NaN. E4M3 is one
8-bit float a byte, PyTorch's `float8_e4m3fn`: a sign, four exponent bits with
bias 7 and three mantissa bits, up to ±448, with no infinity, and NaN where
the seven bits after the sign are all ones. E8M0 is one power of two a byte,
2^(code - 127). Every one of their values is a float32, so each widens
exactly: an E4M3 NaN widens to its sign and `0x7FF00000`, as PyTorch widens
it, E8M0's 0 to 2^-127, a float32 subnormal, and E8M0's 255, its NaN, to the
quiet NaN `0x7FC00000`, where PyTorch gives the signaling `0x7F800001`.
On WebGPU this holds within WGSL's
[floating-point latitude](webgpu.md#numerical-behavior), which every adapter
the tests run keeps exact. Nothing else changes. Operations compute in float32 as on any input, and the plan does not
depend on storage, so the kernel gives the same bits as the same graph on the
`widen()`ed tensors, while reading a half, a quarter or an eighth of the input
bytes.
Generated C, LLVM IR and CUDA widen with integer operations and one exact
multiply by 2^112 for f16, which needs subnormals to survive (no
flush-to-zero; NVRTC runs with `--ftz=false`), and read a u4 or e2m1 element
as its byte shifted and masked; an integer converts to float32 exactly. e2m1
and e4m3 build a normal value's bits with integer operations, and a subnormal
one, which float32 holds as a normal number, as its mantissa converted and
scaled exactly, so their widening never touches a float32 subnormal. e8m0
shifts its code into float32's exponent. WebGPU may flush subnormals and
assume no infinity or NaN in float arithmetic, so WGSL widens bf16 with
integer operations and `bitcast`, and f16 likewise, apart from a subnormal `m`
times 2^-24, which it computes exactly as `f32(m)` times 2^-24, and e2m1, e4m3
and e8m0 as C does; it reads each narrow input as packed `u32` words of 32 / b
elements of b bits. WGSL lets an implementation flush a subnormal that
`bitcast` produces, so a bf16 subnormal and e8m0's 2^-127 are exact on WebGPU
only where the implementation keeps them, as every adapter the tests run
does; see
[numerical behavior](webgpu.md#numerical-behavior). C, LLVM, CUDA and WGSL
read narrow inputs; `generate()` refuses them for assembly, and its error names
`widen()`, which widens on the host, and for f16, bf16 and e4m3 also
`nn::load(path, nn::HalfFloats::Widen)`.

SmolLM2-1.7B with its bf16 weights kept decodes within 1e-4 of the largest
logit of PyTorch's float32 run on the same weights, on the CPU, CUDA and
WebGPU, and no farther from PyTorch's bf16 run than that run is from float32;
[benchmarks/studies/2026-11-18-smollm2-bf16-pytorch.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-18-smollm2-bf16-pytorch.md)
has the comparison and its tolerances.

## Quantized weights

`nn::dequantize(q, scales, biases, group)` is MLX's affine dequantization in
float32: element `j` of the last axis of `q`, codes such as a u4 input, gives
`q[..., j] * scales[..., j / group] + biases[..., j / group]`, a multiply and
an add each rounded to float32, and null `biases` add nothing. MLX's
`mx.dequantize` returns its scales' dtype, so with bf16 scales its values
round once more.
`nn::load` keeps the U32 words of an MLX checkpoint as u4 codes when asked (see
[checkpoint files](api.md#checkpoint-files)), so its weights stay packed in
memory and on the device. On Linux and macOS the codes are the file's own
pages, which the OS gives back once a GPU holds its copy. A reduction reads dequantized codes as it goes: a
decode step's `sum(dequantize(q, s, b, g) * x, {1})` is one stage over the
codes. A [gather table](#gather) or matmul operand that is an expression takes
a stage of its own that stores it in float32, so gather `q`, `scales` and
`biases` with the same ids and dequantize the gathered rows, which keeps the
table packed. `examples/webgpu/smollm.hpp` does both for weights stored under
MLX's names, `NAME.weight` beside `NAME.scales` and `NAME.biases`. A reduction
over the dequantized rows reads their codes from the table as well: in
`sum(dequantize(gather(q, ids), gather(scales, ids), nullptr, 16) * x, {2})`,
a mixture of experts' mat-vec, no stage stores the picked rows as float32.

NVFP4 and MXFP8 weights, as Inkling-2-Mini's experts ship, scale blocks of
the last axis, and `nn::dequantize` without biases computes them. An NVFP4
weight is `dequantize(q, scales, nullptr, 16) * factor`: e2m1 codes
`q [..., k]`, one e4m3 scale per 16 of them, `[..., k / 16]`, and one float32
factor per expert, which Inkling stores as `amax / denominator`. An MXFP8
weight is `dequantize(values, scales, nullptr, 32)`: e4m3 values and one e8m0
power of two per 32 of them. Each e2m1 code times its e4m3 scale, and each
e4m3 value times a power of two that does not overflow, is exact in float32,
so only NVFP4's factor rounds. The safetensors file stores e2m1 codes, two a
byte, and e8m0 scales as U8, so `nn::load` keeps them only when its
`integers` callback names their types, while F8_E4M3 tensors load as e4m3
unless `HalfFloats::Widen` widens them:

```cpp
auto weights = nn::load(path, nn::HalfFloats::Keep, nn::Float32s::Keep, [](const std::string &name) {
  if (name.ends_with("_weight")) return StorageType::E2M1;        // NVFP4 codes, U8 [..., k / 2]
  if (name.ends_with("_weight_scale")) return StorageType::E8M0;  // MXFP8 scales, U8 [..., k / 32]
  return StorageType::F32;
});
```

One expert of each kind dequantizes to the bits transformers'
`Inkling2LoopDequantizeExperts` gives in float32, on the CPU, CUDA, Nerve and
WebGPU
([benchmarks/studies/2026-11-24-inkling-dequantize.md](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-24-inkling-dequantize.md)).

Kernels compute a quantized model like any float32 graph: the benchmark
suite's SmolLM2 check decodes with u4 weights within 1e-4 of a double host
forward pass on the same weights dequantized to float32, on the CPU, CUDA,
Nerve and WebGPU. The quantized model is not the float model,
though: 4-bit codes move its logits far more than float32 rounding does, so
compare a quantized model with its float one before relying on it.

## Hand-written CUDA operations

`cuda_op(op, inputs, output_shape)` is a `CUDA_OP` node: a CUDA function you
wrote yourself, run as a stage of its own over its inputs' stored values. Its
source decides every bit of its output, so nothing on this page describes it,
and only CUDA and Nerve run it; every other backend refuses it at `generate()`. See
[hand-written operations](cuda.md#hand-written-operations).

## Limits

Views that share storage, arbitrary strides, symbolic dynamic dimensions and
multi-output kernels are not supported. Invalid kernel names, unknown backends/ABIs and malformed
IR are rejected.

## Floating-point behavior

Kernels use float32 arithmetic. The generator assumes the default
round-to-nearest mode and no fast-math options. Generated C and LLVM IR
do not enforce stricter floating-point settings. The JIT compiles them with
`-fno-fast-math -ffp-contract=off -fno-math-errno`, and C with
`-fno-unroll-loops -mllvm -slp-vectorize-hor=false`
([why](performance.md#the-vectorizer-and-the-partial-sums)) and, on x86-64,
`-march=native`, with `-mtune=generic` as well
without AVX-512 (`-march=native` only when every
core reports the same instruction sets that clang emits, see [the module cache](api.md#module-cache)),
which give the same bits as the baseline target. Compile `intellect emit` C with the first three flags to get
the same bits, because GCC contracts multiply-adds into FMA by default, which
changes plain arithmetic and intellect's math functions alike. Generated code
never reads `errno`, and `-fno-math-errno` lets clang vectorize `sqrtf`; it
also lets clang compile LLVM IR's `llvm.pow` with an exponent of 0.5 as a
square root, as [described above](#math-and-comparisons).
The optimizer folds `+`, `-`, `*` and `/` of two constants on the host and
makes no other rewrites.

Generated constants preserve the bits of `-0.0f`, subnormals, infinities, and NaN.
The `c`, `asm-windows`, `asm-sysv` and `llvm` groups check this bit for bit. NaN payloads
are not compared. LLVM execution tests require clang; without it, LLVM output
is still generated and checked as source.

[Documentation home](index.md)
