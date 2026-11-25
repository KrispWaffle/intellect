| Workload | Sizes | Kernels | Stages | Raw | Named | Numbered | Stage bytes, numbered | Module, numbered |
|---|---|---:|---:|---:|---:|---:|---:|---|
| attention-forward | 4, 6 | 32 | 32 | 7 | 29 | 32 | 100% | matches |
| attention-forward | 4, 8 | 32 | 32 | 7 | 28 | 32 | 100% | matches |
| mlp-forward | 32, 64 | 4 | 4 | 2 | 3 | 4 | 100% | matches |
| mlp-forward | 32, 100 | 4 | 4 | 2 | 3 | 4 | 100% | matches |
| mlp-step | 32, 64 | 37 | 37 | 15 | 27 | 29 | 74% | differs |
| mlp-step | 32, 100 | 37 | 37 | 15 | 27 | 29 | 74% | differs |
| smollm2-forward | 16, 24 | 1 | 64 | 1 | 1 | 41 | 84% | differs |
| smollm2-forward | 16, 32 | 1 | 64 | 2 | 2 | 41 | 84% | differs |
| transformer-forward | 16, 24 | 93 | 93 | 13 | 58 | 70 | 85% | differs |
| transformer-forward | 16, 32 | 93 | 93 | 13 | 22 | 70 | 85% | differs |
| transformer-step | 16, 24 | 333 | 333 | 117 | 208 | 233 | 67% | differs |
| transformer-step | 16, 32 | 333 | 333 | 117 | 147 | 233 | 67% | differs |

What differs first in each stage that differs when numbered, at the base size and twice it:

| What differs | mlp-step | smollm2-forward | transformer-forward | transformer-step |
|---|---:|---:|---:|---:|
| a float constant folded from a size | 1 | 0 | 0 | 1 |
| a stride or divisor in index arithmetic | 2 | 7 | 7 | 20 |
| an extent in a loop bound | 5 | 16 | 16 | 69 |
| different statements | 0 | 0 | 0 | 10 |

The first stage of each kind, numbered:

a float constant folded from a size, mlp-step, `kernel_stage_15_where_32x10` and `kernel_stage_15_where_64x10`:

```c
float tmp#10 = -0x1p-5f;
float tmp#10 = -0x1p-6f;
```

a stride or divisor in index arithmetic, mlp-step, `kernel_stage_20_matmul_784x128` and `kernel_stage_20_matmul_784x128`:

```c
int idx#75 = i#0 * 64;
int idx#75 = i#0 * 128;
```

an extent in a loop bound, mlp-step, `kernel_stage_13_reduce_sum_scalar` and `kernel_stage_13_reduce_sum_scalar`:

```c
for (int i#17 = 0; i#17 < 4; i#17++) {
for (int i#17 = 0; i#17 < 8; i#17++) {
```

different statements, transformer-step, `kernel_stage_201_matmul_32x32` and `kernel_stage_201_matmul_32x32`:

```c
int idx#33 = i#0 * 16;
float tmp#33 = 0.0f;
```
