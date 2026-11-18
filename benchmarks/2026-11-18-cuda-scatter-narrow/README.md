# CUDA scatters on narrow rows: the walk against the ballot kernel and the scalar stage

Card #121 asked whether a CUDA scatter on narrow rows should walk the id
positions, as the CPU scatter does, instead of running the ballot kernel
(`CudaScatter`) or the scalar stage. #96's sweep saw a hand-written walk beat
the ballot kernel on rows of 2 to 8 on an RTX 5070, but never timed the scalar
stage, which main keeps for rows of 1 and for rows of 2 to 7 with width x ids
below 256.

`narrow_sweep.cpp` times `scatter_add(expand(0), ids, values, 0)` into
`[rows, width]` tables with the scatter stage forced to each kernel the
compiler emits: `scalar`, `cuda_scatter` (the ballot kernel) and `cuda_walk`
(this card's walk, from its linearized stage), and records the kind `Default`
selects. The ids are those of
`../2026-11-10-embedding-backward/scatter_sweep.cpp`,
`(i * 7919) % max(1, rows / 3)`.

{{SETUP}}

Each kernel is compiled with `CudaJitKernel`. A sample is one
`run_batched_into` batch of about 20 ms, timed between two GPU events. Before
each sample the kernel runs once through `run_device` into a device buffer
poisoned with NaN, and that output must equal a host loop bit for bit; a walk
with its add made a multiply fails that check (`reject.log`). Kernels take
turns in a rotating order, and a row is the median of 7 samples in ms per
call. `run_passes.sh` compiles the program once, runs the rejection check, and
runs each pass once the machine has had no compiler, CMake, CTest or NVCC
process, no GPU compute process and a 1-minute load below 2.5 for three checks
30 s apart, holding `/tmp/intellect-quiet.lock` and `/tmp/intellect-gpu.lock`.

| File | Holds |
|---|---|
| `narrow_sweep.cpp` | the program |
| `run_passes.sh` | compiles it once and runs one pass per name |
| `pass1.csv`, `pass2.csv`, `passes.log` | the passes and the load around each |
| `compile.log`, `reject.log` | the compile and the rejection check |
| `analyze.py`, `analysis.txt` | every shape, against main's rule |

```sh
INTELLECT=<release build>/intellect ./run_passes.sh pass1 pass2
python3 analyze.py pass1.csv pass2.csv > analysis.txt
```

{{RESULT}}
