| result | better | pass | main | fmax / main | constmul / main | recipmul / main | divmul / main |
|---|---|---:|---:|---:|---:|---:|---:|
| kernels.matmul-1024 (GFLOP/s) | higher | 1 | 8770.39 | 1.000 | 1.001 | 1.001 | 1.000 |
| kernels.sum-8192x8192-axis1 (GB/s) | higher | 1 | 622.645 | 1.001 | 1.000 | 1.001 | 1.000 |
| kernels.attention-1024x8 (ms) | lower | 1 | 0.579454 | 0.975 | 0.994 | 0.980 | 0.969 |
| kernels.matmul-1024 (GFLOP/s) | higher | 2 | 8765.7 | 1.001 | 1.001 | 1.001 | 1.001 |
| kernels.sum-8192x8192-axis1 (GB/s) | higher | 2 | 623.064 | 1.000 | 1.000 | 1.000 | 1.000 |
| kernels.attention-1024x8 (ms) | lower | 2 | 0.579705 | 0.974 | 0.993 | 0.979 | 0.969 |
| llm.gpt2-124m-decode (tok/s) | higher | 1 | 178.271 | 1.005 | 1.000 | 1.001 | 1.002 |
| llm.smollm2-360m-decode (tok/s) | higher | 1 | 346.582 | 1.004 | 1.001 | 1.011 | 1.013 |
| llm.gpt2-124m-decode (tok/s) | higher | 2 | 178.661 | 1.000 | 0.998 | 0.998 | 1.000 |
| llm.smollm2-360m-decode (tok/s) | higher | 2 | 346.809 | 1.003 | 1.001 | 1.011 | 1.013 |
| training.mnist-step (ms) | lower | 1 | 0.356369 | 1.007 | 0.971 | 0.990 | 0.969 |
| training.transformer-step (ms) | lower | 1 | 0.980308 | 0.987 | 0.974 | 1.004 | 0.989 |
| training.mnist-step (ms) | lower | 2 | 0.341872 | 1.057 | 1.053 | 1.042 | 1.041 |
| training.transformer-step (ms) | lower | 2 | 0.978123 | 0.976 | 0.996 | 0.972 | 0.992 |
