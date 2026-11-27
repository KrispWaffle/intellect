| case | pass | stage | main ms | fmax / main | constmul / main | recipmul / main | divmul / main |
|---|---:|---|---:|---:|---:|---:|---:|
| ka_attention | 1 | 0 MATMUL | 0.4083 | 1.001 | 0.998 | 1.003 | 1.001 |
| ka_attention | 1 | 2 MATMUL | 0.4014 | 1.001 | 0.997 | 1.003 | 1.003 |
| ka_attention | 1 | 1 DIV | 0.3830 | 0.869 | 1.000 | 0.898 | 0.896 |
| ka_attention | 1 | 3 RESHAPE | 0.0211 | 0.977 | 0.988 | 0.977 | 0.979 |
| ka_attention | 1 | whole call (host-call GPU median) | 1.2073 | 0.959 | 1.000 | 0.972 | 0.970 |
| ka_attention | 2 | 0 MATMUL | 0.4096 | 0.992 | 0.995 | 0.994 | 0.997 |
| ka_attention | 2 | 2 MATMUL | 0.4024 | 0.992 | 0.995 | 0.995 | 1.000 |
| ka_attention | 2 | 1 DIV | 0.3840 | 0.864 | 0.995 | 0.893 | 0.893 |
| ka_attention | 2 | 3 RESHAPE | 0.0207 | 0.998 | 0.995 | 1.008 | 1.002 |
| ka_attention | 2 | whole call (host-call GPU median) | 1.2134 | 0.954 | 0.994 | 0.962 | 0.964 |
| ka_loss | 1 | 1 ADD | 0.0338 | 0.879 | 1.000 | 1.000 | 1.000 |
| ka_loss | 1 | 2 REDUCE | 0.0041 | 1.000 | 1.000 | 1.000 | 1.000 |
| ka_loss | 1 | 0 GATHER | 0.0040 | 1.024 | 1.016 | 1.032 | 1.008 |
| ka_loss | 1 | whole call (host-call GPU median) | 0.0399 | 0.894 | 1.000 | 1.000 | 1.000 |
| ka_loss | 2 | 1 ADD | 0.0338 | 0.879 | 1.000 | 1.000 | 1.000 |
| ka_loss | 2 | 2 REDUCE | 0.0041 | 1.000 | 1.000 | 1.000 | 1.000 |
| ka_loss | 2 | 0 GATHER | 0.0039 | 1.025 | 1.025 | 1.025 | 1.049 |
| ka_loss | 2 | whole call (host-call GPU median) | 0.0399 | 0.892 | 1.000 | 1.000 | 1.000 |
| ka_norm | 1 | 0 ADD | 0.0266 | 1.000 | 1.000 | 0.962 | 0.962 |
| ka_norm | 1 | whole call (host-call GPU median) | 0.0276 | 1.000 | 1.002 | 0.957 | 0.954 |
| ka_norm | 2 | 0 ADD | 0.0266 | 1.000 | 1.000 | 0.965 | 0.962 |
| ka_norm | 2 | whole call (host-call GPU median) | 0.0275 | 1.002 | 1.001 | 0.959 | 0.962 |

| suite kernels result | pass | main | fmax / main | constmul / main | recipmul / main | divmul / main |
|---|---:|---:|---:|---:|---:|---:|
| kernels.matmul-1024 | 1 | 4630.24 | 0.999 | 0.997 | 0.997 | 0.998 |
| kernels.sum-8192x8192-axis1 | 1 | 419.301 | 1.000 | 0.999 | 1.000 | 1.000 |
| kernels.attention-1024x8 | 1 | 1.15281 | 0.969 | 0.999 | 0.975 | 0.973 |
| kernels.matmul-1024 | 2 | 4618.29 | 1.000 | 0.999 | 1.001 | 1.000 |
| kernels.sum-8192x8192-axis1 | 2 | 419.063 | 1.000 | 1.000 | 1.000 | 1.000 |
| kernels.attention-1024x8 | 2 | 1.15444 | 0.968 | 0.997 | 0.974 | 0.971 |
