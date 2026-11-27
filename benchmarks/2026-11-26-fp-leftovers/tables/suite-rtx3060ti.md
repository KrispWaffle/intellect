| result | better | pass | main | fmax / main | constmul / main | recipmul / main | divmul / main |
|---|---|---:|---:|---:|---:|---:|---:|
| kernels.matmul-1024 (GFLOP/s) | higher | 1 | 4623.22 | 1.000 | 0.993 | 0.998 | 0.992 |
| kernels.sum-8192x8192-axis1 (GB/s) | higher | 1 | 419.364 | 0.999 | 0.999 | 0.999 | 0.999 |
| kernels.attention-1024x8 (ms) | lower | 1 | 1.15412 | 0.969 | 1.003 | 0.974 | 0.976 |
| kernels.matmul-1024 (GFLOP/s) | higher | 2 | 4589.93 | 1.003 | 1.001 | 1.002 | 1.005 |
| kernels.sum-8192x8192-axis1 (GB/s) | higher | 2 | 418.831 | 1.000 | 1.001 | 1.001 | 1.001 |
| kernels.attention-1024x8 (ms) | lower | 2 | 1.15339 | 0.969 | 0.997 | 0.979 | 0.972 |
| llm.gpt2-124m-decode (tok/s) | higher | 1 | 61.1853 | 0.997 | 0.995 | 0.995 | 0.996 |
| llm.smollm2-360m-decode (tok/s) | higher | 1 | 217.605 | 0.999 | 0.999 | 1.008 | 1.013 |
| llm.gpt2-124m-decode (tok/s) | higher | 2 | 60.8593 | 1.004 | 1.001 | 1.003 | 1.001 |
| llm.smollm2-360m-decode (tok/s) | higher | 2 | 216.703 | 1.003 | 1.000 | 1.016 | 1.020 |
| training.mnist-step (ms) | lower | 1 | 0.68645 | 0.888 | 0.894 | 0.883 | 1.061 |
| training.transformer-step (ms) | lower | 1 | 1.1759 | 0.997 | 0.999 | 1.013 | 1.018 |
| training.mnist-step (ms) | lower | 2 | 0.605818 | 1.165 | 1.056 | 1.140 | 1.015 |
| training.transformer-step (ms) | lower | 2 | 1.17476 | 1.011 | 1.016 | 0.995 | 0.992 |
