# GCC 13, VRP and C maximum

Card #148: GCC 13 at `-O2` runs out of memory compiling one stage of fuzz
seed 5020's C kernel. The stage takes `relu(x)` and then `maximum(relu(x), x)`,
which the C renderer writes as

```c
float r = (x > 0.0f || x != x) ? x : 0.0f;
float m = (r > x || r != r) ? r : x;
```

## Cause

`reduced.c` is the smallest C that shows it. `gcc -O2 -c reduced.c` with GCC
13.3.0, 13.4.0 or 13.5.0 (`../2026-11-19-compiler-memory`) allocates until memory runs out: run alone, cc1 held 17.8 GB
at 30 s, 37.9 GB at 60 s and 54.4 GB at 90 s. The last dump written is
`vrp2`. Under `ulimit -v 4000000`, cc1 stops after about 5 s with `out of
memory`, in `block_range_cache::set_bb_range` called from
`ranger_cache::propagate_cache` and `simplify_using_ranges::fold_cond` in
`execute_ranger_vrp`. GCC 12.4.0, 14.4.0, 15.3.0 and 16.2.0 compile it in
under a second, as GCC 13 does at `-O1`, `-O3` and `-Os`. Any one of
`-fno-tree-vrp`, `-fno-thread-jumps`, `-fno-tree-loop-vectorize` or
`-fno-expensive-optimizations` avoids it.

The JIT's default 60 s compile timeout ends the compile with an error, after
cc1 has taken about 38 GB on this machine.

## Fix

Generated C marks each stage that takes a maximum or minimum with
`__attribute__((optimize("no-tree-vrp")))` for GCC 13 only. GCC applies only
the last optimize attribute of a function, so a stage that also carries the
`no-tree-loop-vectorize` attribute of `../2026-11-17-c-lane-vectorizer` gets
one attribute that names both on GCC 13.
Every other compiler preprocesses the 46 kernels below to the same text as
before.

`sweep.py` writes 3000 random stage loops of maxima, minima, relus and
arithmetic. On GCC 13.3 main's form failed to compile 18 of them, and none
with the attribute (`sweep-gcc13.txt`). As an attribute, `no-tree-loop-vectorize`
still failed 3 and the other two flags none.

## Measurements

One thread pinned to performance core 2 of the Intel Core i7-12700, Linux
6.8, a Release build, the JIT's flags, GCC 13.3.0. `gcc13_vrp.cpp` builds 46
Default C kernels that take a maximum or minimum: elementwise relu, maximum,
minimum, clamp and relu of a sum; row and column max and min, softmax,
log-softmax and argmax; matmuls and convolutions followed by relu. Each is
compiled as main wrote it and as a variant. Both builds must give the same
bits, and a time is the median of 7 batches of about 2 ms. Two passes of
each variant and one control (main's source on both sides) were fixed
beforehand. They ran when no other build, test or GPU job ran; rows saw at
most 2.9 other CPUs busy (`other_cpus`).

With the renderer's attribute, GCC 13.3 compiles 45 of the 46 kernels to the
same assembly as main (`--dump`, then `gcc -S` at the JIT's flags). The one it
changes, the relu stage of `conv_relu_n8_c32_hw32`, which also carries the
vectorizer's attribute, ran 1.001 and 1.002 times main's time. Across all 46,
the renderer's two passes (`renderer-*.csv`) gave 0.926 to 1.036 and 0.789 to
1.020, and the control gave 0.961 to 1.152.

Earlier passes chose the flag: two passes of each of three flags, over the 44
kernels the corpus held then (all but the 16 and 32 matmuls). Each put an
optimize attribute on every stage of main's source that takes a maximum or
minimum:

| Flag | Files | Variant / main, lower of the two passes |
|---|---|---|
| `no-tree-vrp` | `no-tree-vrp-*.csv` | at most 1.016; control 0.937 to 1.047 (`attribute-control.csv`) |
| `no-expensive-optimizations` | `no-expensive-optimizations-*.csv` | at most 1.028 (log-softmax 4096x64) |
| `no-thread-jumps` | `no-thread-jumps-*.csv` | clamp 1.72 to 1.85, argmax 1.21 to 1.69 |

These passes put their attribute after the vectorizer's, so on the two
convolutions, whose relu stage carries both, they also turned the loop
vectorizer back on.

The renderer could instead test NaN first, `(a != a || a > b) ? a : b`, which
selects the same operand for every input and also avoids the failure
(`spelling-*.csv`, columns `old_ms` and `new_ms`). It changes the code every
compiler gets. On GCC 13.3 it made elementwise maximum and minimum up to 10
times faster but clamp up to 15% slower. On GCC 15.3, which vectorizes main's
form, it made relu 2.3 to 3.5 times slower and most row and column maxima
1.5 to 3.8 times slower.

Rerun, from this directory, with a Release build of `intellect` on PATH:

```sh
COMPILERS=/usr/bin/gcc ARGS="--variant renderer" ./run_passes.sh renderer-pass1 renderer-pass2
COMPILERS=/usr/bin/gcc ARGS="--variant renderer --control 1" ./run_passes.sh renderer-control
python3 sweep.py /usr/bin/gcc --programs 3000 --seed 3
```

GCC 12.4.0, 13.4.0, 14.4.0, 15.3.0 and 16.2.0 are conda-forge's
`gcc_impl_linux-64`, installed into a scratch prefix with micromamba.
