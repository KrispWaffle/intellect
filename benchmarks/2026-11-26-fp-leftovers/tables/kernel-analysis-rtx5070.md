| case | pass | stage | main ms | fmax / main | constmul / main | recipmul / main | divmul / main |
|---|---:|---|---:|---:|---:|---:|---:|
| ka_attention | 1 | 2 MATMUL | 0.2499 | 1.016 | 1.000 | 1.016 | 1.008 |
| ka_attention | 1 | 0 MATMUL | 0.2352 | 0.995 | 0.992 | 0.992 | 0.992 |
| ka_attention | 1 | 1 DIV | 0.2253 | 0.936 | 0.991 | 0.936 | 0.937 |
| ka_attention | 1 | 3 RESHAPE | 0.0082 | 0.746 | 1.000 | 0.750 | 0.750 |
| ka_attention | 1 | whole call (host-call GPU median) | 0.7080 | 0.988 | 0.998 | 0.986 | 0.987 |
| ka_attention | 2 | 2 MATMUL | 0.2499 | 1.016 | 1.000 | 1.015 | 1.008 |
| ka_attention | 2 | 0 MATMUL | 0.2333 | 1.000 | 1.000 | 1.000 | 1.000 |
| ka_attention | 2 | 1 DIV | 0.2232 | 0.945 | 1.000 | 0.945 | 0.945 |
| ka_attention | 2 | 3 RESHAPE | 0.0082 | 0.749 | 1.004 | 0.749 | 0.753 |
| ka_attention | 2 | whole call (host-call GPU median) | 0.7061 | 0.991 | 1.000 | 0.988 | 0.989 |
| ka_loss | 1 | 1 ADD | 0.0164 | 0.875 | 1.000 | 1.000 | 1.000 |
| ka_loss | 1 | 2 REDUCE | 0.0037 | 1.103 | 1.000 | 1.103 | 1.103 |
| ka_loss | 1 | 0 GATHER | 0.0029 | 1.000 | 1.000 | 0.989 | 0.989 |
| ka_loss | 1 | whole call (host-call GPU median) | 0.0175 | 0.881 | 0.996 | 1.000 | 0.998 |
| ka_loss | 2 | 1 ADD | 0.0164 | 0.875 | 1.000 | 1.000 | 1.000 |
| ka_loss | 2 | 2 REDUCE | 0.0038 | 0.975 | 1.076 | 0.975 | 1.076 |
| ka_loss | 2 | 0 GATHER | 0.0029 | 0.989 | 0.989 | 0.989 | 1.000 |
| ka_loss | 2 | whole call (host-call GPU median) | 0.0174 | 0.888 | 1.006 | 1.002 | 1.004 |
| ka_norm | 1 | 0 ADD | 0.0121 | 1.008 | 1.008 | 1.005 | 1.008 |
| ka_norm | 1 | whole call (host-call GPU median) | 0.0144 | 0.998 | 1.002 | 0.958 | 0.866 |
| ka_norm | 2 | 0 ADD | 0.0122 | 0.997 | 1.000 | 0.997 | 0.997 |
| ka_norm | 2 | whole call (host-call GPU median) | 0.0144 | 1.000 | 0.993 | 0.873 | 0.860 |

| suite kernels result | pass | main | fmax / main | constmul / main | recipmul / main | divmul / main |
|---|---:|---:|---:|---:|---:|---:|
| kernels.matmul-1024 | 1 | 8774.09 | 1.001 | 1.001 | 0.999 | 1.001 |
| kernels.sum-8192x8192-axis1 | 1 | 622.064 | 1.000 | 1.002 | 1.001 | 1.001 |
| kernels.attention-1024x8 | 1 | 0.579639 | 0.975 | 0.994 | 0.979 | 0.968 |
| kernels.matmul-1024 | 2 | 8773.26 | 1.001 | 1.000 | 1.000 | 1.000 |
| kernels.sum-8192x8192-axis1 | 2 | 622.168 | 1.001 | 1.002 | 1.001 | 0.998 |
| kernels.attention-1024x8 | 2 | 0.579314 | 0.974 | 0.994 | 0.979 | 0.969 |
