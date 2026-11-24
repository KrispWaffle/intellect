Median (range) of 5 rounds, ms.

| Workload | Cache | First call | Module build and load | Second rendering, after the call | Second call | Graph |
|---|---|---:|---:|---:|---:|---:|
| mlp-forward | miss | 61 (60 to 63) | 60 (59 to 61) | 1.2 (1.2 to 1.3) | 0.1 (0.1 to 0.1) | 0.0 (0.0 to 0.0) |
| mlp-forward | hit | 1.8 (1.7 to 1.8) | 0.4 (0.4 to 0.4) | 1.2 (1.2 to 1.2) | 0.1 (0.1 to 0.1) | 0.0 (0.0 to 0.0) |
| attention-forward | miss | 118 (101 to 120) | 112 (95 to 114) | 5.0 (4.9 to 5.1) | 0.2 (0.2 to 0.2) | 0.0 (0.0 to 0.0) |
| attention-forward | hit | 7.3 (7.3 to 7.4) | 1.6 (1.6 to 1.6) | 4.9 (4.9 to 5.0) | 0.2 (0.2 to 0.2) | 0.0 (0.0 to 0.0) |
| transformer-forward | miss | 238 (227 to 251) | 224 (213 to 237) | 11 (11 to 12) | 0.2 (0.2 to 0.3) | 0.0 (0.0 to 0.0) |
| transformer-forward | hit | 17 (17 to 18) | 3.7 (3.7 to 3.7) | 11 (11 to 11) | 0.2 (0.2 to 0.3) | 0.0 (0.0 to 0.0) |
| mlp-step | miss | 121 (119 to 131) | 115 (112 to 124) | 4.2 (4.1 to 4.2) | 0.3 (0.3 to 0.3) | 0.0 (0.0 to 0.1) |
| mlp-step | hit | 7.9 (7.7 to 8.0) | 1.6 (1.5 to 1.7) | 4.1 (4.0 to 4.7) | 0.3 (0.3 to 0.3) | 0.1 (0.0 to 0.1) |
| transformer-step | miss | 691 (686 to 706) | 649 (645 to 665) | 32 (31 to 32) | 0.7 (0.6 to 0.8) | 0.0 (0.0 to 0.0) |
| transformer-step | hit | 51 (51 to 52) | 11 (10 to 11) | 32 (31 to 32) | 0.8 (0.6 to 0.8) | 0.0 (0.0 to 0.1) |
| smollm2-forward | miss | 2,728 (2,645 to 2,826) | 2,375 (2,291 to 2,473) | 311 (304 to 312) | 57 (56 to 66) | 0.3 (0.3 to 0.4) |
| smollm2-forward | hit | 437 (435 to 440) | 84 (82 to 86) | 302 (302 to 341) | 57 (57 to 60) | 0.3 (0.3 to 0.4) |

| Workload | Module build and load, share of a miss | Time a hit saves |
|---|---:|---:|
| mlp-forward | 98% | 59 ms, 97% |
| attention-forward | 95% | 110 ms, 94% |
| transformer-forward | 94% | 220 ms, 93% |
| mlp-step | 95% | 113 ms, 94% |
| transformer-step | 94% | 639 ms, 93% |
| smollm2-forward | 87% | 2,291 ms, 84% |
