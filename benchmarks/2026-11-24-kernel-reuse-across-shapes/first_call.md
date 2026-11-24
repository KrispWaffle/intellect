Median (range) of 5 rounds, ms.

| Workload | Cache | First call | Module | Render, timed apart | Second call | Graph |
|---|---|---:|---:|---:|---:|---:|
| mlp-forward | miss | 61 (60 to 62) | 59 (59 to 61) | 1.2 (1.2 to 1.2) | 0.1 (0.1 to 0.1) | 0.0 (0.0 to 0.0) |
| mlp-forward | hit | 1.9 (1.8 to 1.9) | 0.4 (0.4 to 0.4) | 1.2 (1.1 to 1.2) | 0.1 (0.1 to 0.1) | 0.0 (0.0 to 0.0) |
| attention-forward | miss | 118 (104 to 125) | 112 (98 to 119) | 5.0 (4.9 to 5.2) | 0.2 (0.2 to 0.2) | 0.0 (0.0 to 0.0) |
| attention-forward | hit | 7.3 (7.2 to 7.3) | 1.6 (1.5 to 1.6) | 4.9 (4.8 to 5.0) | 0.2 (0.2 to 0.2) | 0.0 (0.0 to 0.0) |
| transformer-forward | miss | 245 (237 to 257) | 232 (223 to 243) | 11 (11 to 12) | 0.3 (0.2 to 0.3) | 0.0 (0.0 to 0.1) |
| transformer-forward | hit | 18 (17 to 18) | 3.7 (3.6 to 3.7) | 11 (11 to 11) | 0.2 (0.2 to 0.3) | 0.0 (0.0 to 0.1) |
| mlp-step | miss | 128 (118 to 139) | 120 (112 to 132) | 4.4 (4.1 to 4.4) | 0.3 (0.3 to 0.3) | 0.0 (0.0 to 0.1) |
| mlp-step | hit | 8.0 (7.6 to 8.1) | 1.6 (1.5 to 1.6) | 3.9 (3.9 to 4.0) | 0.3 (0.3 to 0.3) | 0.1 (0.1 to 0.1) |
| transformer-step | miss | 703 (699 to 722) | 662 (658 to 681) | 32 (32 to 33) | 0.7 (0.6 to 0.8) | 0.0 (0.0 to 0.0) |
| transformer-step | hit | 52 (51 to 52) | 11 (11 to 11) | 32 (32 to 32) | 0.7 (0.6 to 0.8) | 0.0 (0.0 to 0.0) |
| smollm2-forward | miss | 2,698 (2,638 to 2,749) | 2,339 (2,286 to 2,391) | 312 (308 to 321) | 57 (56 to 58) | 0.3 (0.3 to 0.4) |
| smollm2-forward | hit | 437 (434 to 438) | 84 (83 to 84) | 303 (299 to 332) | 57 (57 to 60) | 0.3 (0.3 to 0.4) |

| Workload | Module share of a miss | Time a hit saves |
|---|---:|---:|
| mlp-forward | 98% | 97% |
| attention-forward | 95% | 94% |
| transformer-forward | 94% | 93% |
| mlp-step | 94% | 94% |
| transformer-step | 94% | 93% |
| smollm2-forward | 87% | 84% |
