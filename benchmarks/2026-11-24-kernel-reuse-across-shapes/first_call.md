Median (range) of 5 rounds, ms.

| Workload | Cache | Total | Module | Render | Autograd, plan | Run | Graph |
|---|---|---:|---:|---:|---:|---:|---:|
| mlp-forward | miss | 61 (61 to 63) | 60 (59 to 61) | 1.4 (1.2 to 1.5) | -0.0 (-0.1 to 0.2) | 0.1 (0.1 to 0.1) | 0.0 (0.0 to 0.0) |
| mlp-forward | hit | 1.9 (1.9 to 2.0) | 0.4 (0.4 to 0.4) | 1.2 (1.2 to 1.2) | 0.2 (0.2 to 0.4) | 0.1 (0.1 to 0.1) | 0.0 (0.0 to 0.0) |
| attention-forward | miss | 101 (101 to 117) | 95 (95 to 111) | 5.1 (4.9 to 5.2) | 0.6 (0.4 to 0.7) | 0.2 (0.2 to 0.2) | 0.0 (0.0 to 0.0) |
| attention-forward | hit | 7.4 (7.3 to 7.5) | 1.5 (1.5 to 1.6) | 4.9 (4.9 to 5.0) | 0.8 (0.6 to 0.9) | 0.2 (0.2 to 0.2) | 0.0 (0.0 to 0.0) |
| transformer-forward | miss | 229 (226 to 262) | 215 (213 to 248) | 11 (11 to 12) | 1.6 (1.3 to 2.5) | 0.3 (0.2 to 0.9) | 0.0 (0.0 to 0.0) |
| transformer-forward | hit | 17 (17 to 17) | 3.7 (3.6 to 3.7) | 11 (11 to 11) | 2.0 (1.9 to 2.3) | 0.2 (0.2 to 0.3) | 0.0 (0.0 to 0.1) |
| mlp-step | miss | 117 (108 to 123) | 111 (101 to 116) | 4.6 (4.1 to 4.9) | 1.5 (1.0 to 1.8) | 0.3 (0.3 to 0.4) | 0.1 (0.0 to 0.1) |
| mlp-step | hit | 7.7 (7.6 to 8.3) | 1.6 (1.5 to 1.7) | 4.0 (4.0 to 4.0) | 1.8 (1.7 to 2.4) | 0.3 (0.3 to 0.3) | 0.1 (0.0 to 0.1) |
| transformer-step | miss | 699 (671 to 715) | 657 (629 to 673) | 32 (31 to 32) | 8.8 (8.6 to 9.4) | 0.7 (0.7 to 0.9) | 0.0 (0.0 to 0.0) |
| transformer-step | hit | 51 (50 to 53) | 9.4 (9.3 to 11.1) | 32 (32 to 34) | 8.5 (6.7 to 9.0) | 0.8 (0.6 to 0.8) | 0.0 (0.0 to 0.1) |
| smollm2-forward | miss | 2749 (2644 to 2764) | 2389 (2287 to 2409) | 298 (297 to 307) | -0.1 (-12.0 to 4.8) | 57 (56 to 59) | 0.3 (0.3 to 0.3) |
| smollm2-forward | hit | 469 (468 to 472) | 115 (114 to 116) | 301 (299 to 303) | -4.8 (-8.0 to -2.7) | 57 (57 to 58) | 0.3 (0.3 to 0.3) |

| Workload | Module share of a miss | A hit's total as a share of a miss |
|---|---:|---:|
| mlp-forward | 98% | 3% |
| attention-forward | 94% | 7% |
| transformer-forward | 94% | 8% |
| mlp-step | 95% | 7% |
| transformer-step | 94% | 7% |
| smollm2-forward | 87% | 17% |
