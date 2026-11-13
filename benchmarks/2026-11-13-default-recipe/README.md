# Rules of the default recipe, scored on recorded sweeps

Card #93, step 4: `ScheduleMode::Default` picks each stage's transformations
in one function, `default_recipe` in `src/compiler/recipe.cpp`. Two of its
rules replace thresholds that were set for handwritten kernels. Nothing here
was measured anew: the scripts score candidate rules on the times that
earlier sweeps recorded, and use only ratios within one shape of one sweep.

A rule is accepted when, on the recorded shapes, it picks the fastest timed
variant on at least as many shapes as the rule it replaces, its pick is on no
shape more than 5% slower than that rule's, and it is simpler to state.

| File | What |
|---|---|
| `cpu_matmul_rule.py` | which C and LLVM matmuls take lanes, on the 220 shapes per backend of `../2026-11-12-cpu-matmul-lanes` |
| `cpu-matmul-rule.txt` | its output for the four one-thread passes: every rule's score, and each of the 151 shapes the selected rule decides differently, with its scalar and lanes times |
| `cpu-matmul-rule-threads16.txt` | the same for the two 16-thread passes, 24 shapes per backend |
| `cuda_matmul_rule.py` | which CUDA matmuls take a tile, on the scalar, `shared_tile(stage, 1)` and `shared_tile(stage, 4)` times of `../2026-11-13-cuda-ragged-tiles` and `../2026-11-12-cuda-shared-tiles` |
| `cuda-matmul-rule-ragged.txt`, `cuda-matmul-rule-shared.txt` | its output for the 178 and the 270 shapes, with every shape the selected rule and the wider candidate decide differently |

```sh
python3 cpu_matmul_rule.py ../2026-11-12-cpu-matmul-lanes/pass[1-4].csv
python3 cpu_matmul_rule.py ../2026-11-12-cpu-matmul-lanes/threads16-pass[12].csv
python3 cuda_matmul_rule.py ../2026-11-13-cuda-ragged-tiles/ragged-pass[12].csv
python3 cuda_matmul_rule.py ../2026-11-12-cuda-shared-tiles/shared-pass[12].csv
```

## Results

**C and LLVM matmuls.** Lanes along a row wherever 8 divides N, the widest of
32, 16 and 8 that does, else 4 lanes from K = 32, replace a table of minimum
M, K and N per backend and a K floor for batches.

| Rule | C: slower pick, largest loss | LLVM: slower pick, largest loss | Slower than the tables by at most |
|---|---|---|---|
| the tables | 105 of 220, 20.82 | 69 of 220, 22.05 | |
| the selected rule | 14, 2.70 | 9, 3.35 | 1.00 on both |
| lanes on every matmul | 4, 1.43 | 8, 1.54 | 1.43 and 1.54 |

The selected rule decides 91 C and 60 LLVM shapes differently, and its pick
is the faster in every counted pass of every one. The one shape that loses
its lanes is LLVM's 2D 300x17x300, card #89: 0.0840 ms scalar against 0.1188
ms in 4 lanes.

**CUDA matmuls.** A 2D matmul takes the batched threshold, batches x M x N x
K >= 2^24, in place of K >= 128 and M N K >= 2^27. On the shapes whose pick
has a time:

| Rule | Padded sweep: not the fastest, largest loss | Shared sweep: not the fastest, largest loss | Slower than the replaced rule by at most |
|---|---|---|---|
| the replaced rule | 84 of 178, 5.14 | 85 of 248, 5.28 | |
| one threshold of 2^24 (selected) | 82 of 178, 2.33 | 84 of 248, 3.07 | 1.00 |
| 64x64 tile from 32 blocks, else 16x16 tile from 2^24 | 70 of 178, 2.06 | 73 of 235, 1.80 | 1.01 |

The selected rule changes 17 shapes, each in 0.19 to 0.86 of the scalar
stage's time. The last rule would also tile small batches such as
12x128x64x128, but 9 of the shapes it changes have no time for the padded
64x64 tile in either sweep, so it is not taken.

`docs/performance.md` has the tables under "When a matmul takes lanes" and
"The tile size threshold".
