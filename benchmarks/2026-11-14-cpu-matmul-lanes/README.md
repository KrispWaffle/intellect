# CPU matmul lanes on a second CPU

Card #95: the C and LLVM lane rule of #141, lanes along a row where 8
divides N (the widest of 32, 16 and 8 that does), else 4 lanes from K = 32,
was chosen on one CPU (Ryzen 7 7800X3D, GCC 15.2.0, clang 21.1.8,
`../2026-11-12-cpu-matmul-lanes`). This is the same 220 shapes per backend
on a second CPU, with the variant the schedule search of #93 found one move
from the rule: lanes in two rows.

Intel Core i7-12700, one thread pinned to performance core 2, Linux 6.8, a
Release build, GCC 13.3.0 compiling C kernels and clang 18.1.3 compiling LLVM
kernels at the JIT's `-O2`, at `3ca1ea6`. Three passes, fixed beforehand,
each row timed while the program held the machine's quiet lock exclusively
(`passes.log`). Medians of 7 batches of about 5 ms, variant order rotating;
every checked call alternates two input sets into an output poisoned with
NaN and must match the scalar stage bit for bit. A shape's time is the
median of its three passes, whose times lie within 0.7% of each other at the
median and 5.1% at the 90th percentile. This machine keeps 0.5 to 1 CPU busy
with nothing built or tested, so a row counts with up to 1.5 other CPUs busy
(the Ryzen sweep used 0.5); all 1,320 rows count.

| File | Holds |
|---|---|
| `lanes_sweep.cpp` | the program, a port of the Ryzen's without the deleted block kernels; its header lists the variants |
| `run_passes.sh` | compiles it once and runs one pass per name |
| `pass{1,2,3}.csv`, `*.log`, `passes.log` | the passes; `narrow2` is timed from pass 2 |
| `cpu-matmul-rule.txt` | `../2026-11-13-default-recipe/cpu_matmul_rule.py` on these passes, `QUIET=1.5` |
| `lane_rule.py`, `lane-rule.txt` | rules scored against #141's |

```sh
INTELLECT=../../build/release/intellect ./run_passes.sh pass1 pass2 pass3
QUIET=1.5 python3 ../2026-11-13-default-recipe/cpu_matmul_rule.py pass1.csv pass2.csv pass3.csv
python3 lane_rule.py pass1.csv pass2.csv pass3.csv
```

## #141's rule on this CPU

| Rule | C: slower pick, largest loss | LLVM: slower pick, largest loss |
|---|---|---|
| the tables #141 replaced | 99 of 220, 11.74 | 60 of 220, 11.60 |
| #141's rule | 63, 2.65 | 34, 4.13 |
| the same on the Ryzen | 14, 2.70 | 9, 3.35 |

The rule still beats the tables it replaced on both backends, but where the
Ryzen ran every one of the 91 C and 60 LLVM shapes it changed faster, here
27 C shapes and 10 LLVM ones run slower than under the tables: LLVM's by at
most 5%, C's by up to 1.35. Each of those C shapes has lanes equal to N, 16
or 32, and they are the machines' one large disagreement:

- With GCC 13.3, lanes that span the whole row run 5 to 8 times slower than
  half as many: 32x32x32 takes 0.0107 ms in 32 lanes and 0.0014 in 16, and
  every one of the 74 C shapes whose lanes equal N runs in 0.13 to 0.56 of
  the time with half the lanes (`lane-rule.txt`, "lanes stop below N").
  Compiled at the JIT's flags, the 32-lane kernel of 32x32x32 is 1,002 lines
  of assembly with 277 stack accesses, the 16-lane one 176 lines with 2:
  where a group of lanes is the whole row its column offset is the constant
  0, and GCC 13 spills.
- With GCC 15.2 on the Ryzen the same kernels were the fastest: halving the
  lanes there cost 1.10 to 1.60 times (median 1.19, 78 shapes).

Both machines run the same C source, so the difference is the compiler, not
the CPU; GCC 15 was not installed here to confirm that on one CPU. A plan
cannot follow the compiler that will run it (`generate()` works without
one), so `Default` keeps #141's lanes, and the spill is a case for the C
renderer. LLVM agrees with the Ryzen within 5%.

## Lanes in two rows

`col2` is the rule's L lanes and then 2 lanes along the rows, whose two rows
share each load of the right operand: the search's
`unroll(0,32)+split(0,16)+unroll(0,2)` on 512^3.

| Where L is 8 or more and below N, 2 dividing M | Shapes | Two rows / L lanes | Median | More than 3% slower |
|---|---:|---|---:|---:|
| C | 105 | 0.63 to 0.99 | 0.96 | 0 |
| LLVM | 105 | 0.65 to 1.60 | 1.16 | 93 |

The Ryzen sweep timed the same move as `t2x8` against `flat8` on 5 such C
shapes, at 0.73 to 0.79, and the search found 0.84 on C's 512^3 there; on
LLVM it timed 0.81 to 0.88 on the 5 shapes and 0.95 on 512^3. Here clang
lost on most shapes and won only on the largest squares (0.65 on 1024^3,
0.88 on 512^3). So `Default` takes the two rows on C only, and only where
the lanes stay below N. Built on lanes that span the row, two rows took 0.79
to 0.94 of their time on the 74 C shapes here, still several times slower
than half the lanes, and no sweep times them on GCC 15.
