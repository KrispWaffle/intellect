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

What differs first in each stage that differs when numbered, at the first two sizes:

| What differs | mlp-step | smollm2-forward | transformer-forward | transformer-step |
|---|---:|---:|---:|---:|
| folded: float constant from a size | 1 | 1 | 1 | 2 |
| index: stride or divisor in index arithmetic | 2 | 6 | 6 | 27 |
| loop bound: extent in a for | 5 | 12 | 8 | 53 |
| structure: different statements | 0 | 4 | 8 | 18 |
