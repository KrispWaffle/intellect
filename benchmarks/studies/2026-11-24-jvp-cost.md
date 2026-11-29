# The cost of jvp() against vjp() (#176)

`jvp()` differentiates the vjp with respect to its cotangent, so its graph is a
backward pass of a backward pass. This directory checks whether that graph is
larger or slower than it needs to be, on one model: a one-hidden-layer MLP,
`y = gelu(x W1) W2` with `x` of 64 x 256, `W1` of 256 x 1024 and `W2` of 1024 x
256, differentiated with respect to `W1`.

- `vjp`: `vjp(y, {W1}, u)[0]`, 256 x 1024.
- `jvp`: `jvp(y, {W1}, {t})`, 64 x 256.
- `forward`: the forward-mode expression written by hand,
  `(gelu'(x W1) * (x t)) W2`, the floor for `jvp`.

## Conditions

- Release preset, the CPU (C backend, 16 threads), clang 21.1.8. The program
  clears `compile_cache_directory`, so every compile runs clang.
- A row is the median of 5 compiles (`Kernel::compile`, and `generate()` timed
  alone) and of 30 runs after 3 warm-ups. Each run writes into a NaN-poisoned
  buffer and must leave every value finite. Each process also checks
  `sum(jvp * u) == sum(vjp * t)` within 1e-4 of the sum's magnitude, and the
  `jvp` against `forward` within 1e-3. It exits 1 otherwise.
- `run_passes.sh` runs each row in its own process, two passes, the second in
  reverse order. Each run holds `/tmp/intellect-quiet.lock` exclusively, then
  `/tmp/intellect-gpu.lock`, after the one-minute load fell below 1.5.
  `passes.log` records the load each run started at.

```sh
./run_passes.sh /path/to/build/release/intellect
```

## Ryzen 7 7800X3D, 2026-11-24

All six runs exited 0 and started at loads of 1.22 to 1.34. Pass 1, then pass 2:

| Graph | Nodes | Stages | Source | generate() | Compile | Run |
| --- | --- | --- | --- | --- | --- | --- |
| `vjp` | 28 | 5 | 146 KB | 3.6, 3.7 ms | 1085, 1109 ms | 0.80, 0.86 ms |
| `jvp` | 33 | 5 | 94 KB | 2.6, 2.7 ms | 55, 55 ms | 0.36, 0.35 ms |
| `forward` | 23 | 3 | 136 KB | 3.5, 3.4 ms | 827, 847 ms | 0.37, 0.38 ms |

The estimated scalar work per stage (`stage_work` in the CSVs) says where it
goes. The `jvp` runs the same three matmuls as `forward`, about 111 million
instructions each (`x W1`, `x t` and the product with `W2`), plus two
elementwise stages of 1.6 million. `forward` folds `gelu'` into a matmul's
loop, which makes the 0.8 s compile, and runs no faster. The double backward
adds ten nodes over the hand-written expression and no arithmetic that
matters, so there is nothing to shrink. `vjp`'s output is four times larger,
and its matmul over the batch reads `x` transposed.
