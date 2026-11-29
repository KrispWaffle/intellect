# Strict CUDA sum layouts against trees and the scalar path

Measured for #93 and #39 before `Default` took CUDA tree sums: what each strict
layout costs against the path that replaces it. RTX 5070, CUDA 12.8, Release,
at `d0403cb`. GPU-event medians of 7 samples after one warm-up, variant order
rotating, two passes of each program with the rounds fixed beforehand. Every
call reads the other of two input sets than the call before; a strict layout
must match the 256-thread scalar path bit for bit, and a tree must repeat its
own result bit for bit and stay within `2 n u sum|x|` (u = 2^-24) of it.

| Program | Question | Data |
|---|---|---|
| `strict_sums.cpp` | scalar32, the 32x32 tile and staged4096 against trees and the 256-thread scalar path, on the shapes their thresholds cite and below 32 terms | `strict-sums-pass*.csv` |
| `row_groups.cpp` | `CudaRow` against `CudaTreeRow` on the norm, attention and loss graphs of `kernel_analysis` | `row-groups-pass*.csv` |
| `tree_lanes.cpp` | how many lanes a tree should take, over trailing and leading axes, for sums and maxima | `tree-lanes-pass*.csv` |
| `thread_blocks.cpp` | `Local(0, 32)` against scalar32, the layout it replaces (one pass) | `thread-blocks.csv` |

`run_passes.sh` runs the passes under the machine's GPU lock (`PROGRAMS`
selects the programs), `passes.log` records each pass's exit status and the
load average, and `analyze.py` prints the tables. The programs need the
schedules that this change removed, so they compile only at `d0403cb`, this
change's parent. The passes ran one revision of that commit earlier, which
differed from it in one comment and one docs paragraph.

What they showed, in microseconds, means of the two passes:

- From 64 terms a tree takes at most staged4096's time: 1.24 against 1.25 at
  64 terms, 2.15 against 617 at 262,144 and 3.15 against 2,521 at 1,048,575.
  Below 32 terms staged4096 and the 256-thread scalar path are within 2%, at
  the cost of one launch (1.2).
- With only its row groups switched to `CudaTreeRow`, every graph takes 0.70 to
  1.00 of its time with `CudaRow`.
- scalar32 beat its replacement on 10 of 70 shapes: sums of 16 and 31 terms at
  1,024 and 4,096 outputs (1.23 against 1.54 to 1.62), sums over other than
  trailing axes at 2,048 to 4,096 outputs (0.74 to 0.96 of the 256-thread
  path's time), and at 1,024 outputs over other than trailing axes, where the
  64-lane tree lost (20.05 against 12.47 at 1,024 terms) but a 32-lane tree
  won (9.81). `Local(0, 32)` matches scalar32 within 3% on those shapes (8% on
  one), with the same bits.
- Over the leading axis a 32-lane tree, whose block holds 8 outputs, takes
  0.45 to 0.65 of a wider tree's time from 256 outputs; at 128 outputs and
  below the wider tree is level or ahead.
- The 32x32 tile loses to a tree on every shape the docs cited for it, and
  beats it on 64-term sums of 65,536 and 131,072 outputs (12.04 against 15.46,
  22.70 against 30.05).
- The largest difference between a tree and the strict sum was 0.205 of the
  bound `2 n u sum|x|`.
