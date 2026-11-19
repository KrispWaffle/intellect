# The CUDA walk outside its rule and along later axes

Card #161 sets the rule that sends a CUDA `scatter_add` to the walk
(`CudaWalk`) from timings on two GPUs. #121's sweep
(`../2026-11-18-cuda-scatter-narrow`) timed the walk on the RTX 3060 Ti and
`Default` takes it only where it won there for every id count. That sweep
also saw it win on 45 shapes outside the rule: 8 and 2,048 ids, tables of
2^23 elements, and shorter tables at some id counts. The walk now also takes
a scatter along any axis, but `Default` still sends a later-axis scatter to
today's kernel. This sweep times both ranges. Shapes it does not time stay on
today's kernel.

`walk_sweep.cpp` times `scatter_add(expand(0), ids, values, axis)` with the
scatter stage forced to each kernel the compiler emits: `scalar`,
`cuda_scatter` (the ballot kernel) and `cuda_walk`. It records the kind
`Default` selects. Today's kernel is the one main's rule picks without the
walk: `cuda_scatter` for rows of at least 8 elements, or 2 to 7 elements with
width x ids of at least 256, else `scalar`.

## Shapes

The list was fixed before any timing. It has 1,270 shapes.

1. Axis 0, table `[R, D]`: D in {1, 2, 3, 4, 5, 6, 7, 8, 12, 16}; R the
   powers of two from 2^13 while R x D is at most 2^23, plus the vocabulary
   sizes 32000, 50257, 128256 and 151936; ids in {4, 8, 16, 64, 256, 1024,
   2048, 4096}. That is 125 tables and 1,000 shapes.
2. Axis 1, table `[S, R, D]`: S in {2, 8, 32, 128}; R the powers of four from
   2^10 while S x R x D is at most 2^23; D in {1, 2, 4, 8, 16}; ids in {16,
   256, 1024}. Also `[B, V]` along axis 1 with B in {8, 64} and V in {32000,
   50257}, with the same ids. That is 90 tables and 270 shapes.

The ids are `(i * 7919) % max(1, R / 3)`, as in #121, so they repeat. The
values are a fixed function of their index.

## Method

Each kernel is compiled with `CudaJitKernel`. A sample is one
`run_batched_into` batch of about 20 ms, timed between two GPU events. The
runtime's test hook fills the kernel's device output with `0xde` bytes before
each batch, and the host buffer it downloads into holds NaN. Each timed
batch's output must equal a host loop bit for bit. The loop adds each id's
values in id order, as a scatter does. A walk whose add is made a multiply
fails that check (`reject.log`). Kernels take turns in a rotating order, and
a row is the median of 7 samples in ms per call.

`run_passes.sh` compiles the program once and runs the rejection check. It
then runs each pass as 6 chunks, the shapes whose place in the list is k
modulo 6. A chunk starts once the machine has had no compiler, CMake, CTest
or NVCC process, no GPU compute process and a 1-minute load below 2.5 for
three checks 30 s apart. Each chunk holds `/tmp/intellect-quiet.lock` and
`/tmp/intellect-gpu.lock` for at most 10 minutes.

| File | Holds |
|---|---|
| `walk_sweep.cpp` | the program |
| `run_passes.sh` | compiles it once and runs one pass per name |
| `analyze.py` | every shape on each GPU, and the shapes the walk wins on every GPU |
| `GPU/pass1.csv`, `GPU/pass2.csv` | the passes: S, R, D, axis, ids, `Default`'s kind, kernel, median ms |
| `GPU/passes.log` | each chunk's exit, rows, wait, run time and load |
| `GPU/compile.log`, `GPU/reject.log` | the compile and the rejection check |
| `GPU/analysis.txt` | `analyze.py`'s output for that GPU |

## RTX 3060 Ti

RTX 3060 Ti (driver 575.57.08, CUDA 12.9 NVRTC with the library's options),
Intel Core i7-12700, Linux 6.8, GCC 13.3 for the host program, release build
of this branch before its review fixes, which changed the library only in
names, comments, the verifier's Local-loop check and the schedule cache's key,
none of which the walk's kernel text or launch depends on. Two passes were fixed
beforehand. An untimed pass with one sample a row came first. It warmed
`~/.nv/ComputeCache` and confirmed that every kernel matched the host loop on
every shape. Its chunks are the `warm` lines in `passes.log`.

```sh
SAMPLES=1 INTELLECT=../../build/release/intellect ./run_passes.sh rtx3060ti warm
rm rtx3060ti/warm.csv rtx3060ti/warm.log
INTELLECT=../../build/release/intellect ./run_passes.sh rtx3060ti pass1 pass2
python3 analyze.py rtx3060ti > rtx3060ti/analysis.txt
```

A chunk ran 169 to 190 s, so a pass held the locks for about 18 minutes
in six pieces. The harness that ran the first attempt at pass 2 stopped it
after three chunks. Pass 2 was then rerun whole, and `passes.log` keeps both
attempts. The passes agree within 9.4% on every shape and within 5% on 1,182
of 1,270. Over all 3,810 rows, the median pass 2 time is 1.00 of pass 1's,
and 90% lie between 0.97 and 1.03. `analysis.txt` takes the slower pass.

`Default` takes the walk on 96 shapes and is never slower there than today's
kernel. The walk ran under 0.9 of today's kernel on 719 shapes, listed at the
end of `analysis.txt`.

**What sets the walk's time.** At most 4,096 threads each visit every id
position once per slice, so the walk's time grows with ids x slices and
hardly with rows. With 1,024 ids and 8 slices it took 283 us on
`[8, 65536, 1]`, 292 us on `[8, 32000, 1]` and 284 us on `[8, 16384, 2]`.
Today's kernels grow with the table, so the walk wins on tall tables and
loses on short ones.

**Axis 0 outside the rule.** Of 904 shapes, the walk ran under 0.9 of today's
kernel on 508 and over 1.1 on 289, median 0.81.

- Tables of 2^23 elements win at every id count from 8 up, at most 0.82:
  `[8388608, 1]` with 1,024 ids took 0.211 ms against 17.0 ms for the scalar
  stage. With 4 ids they took 0.98 of the scalar stage on rows of 1, 2 and
  4, and 0.41 and 0.81 of the ballot kernel on rows of 8 and 16.
- 2,048, 4,096 and 8 ids win on all 24 tables whose rows and threads the
  rule takes, at most 0.43, 0.41 and 0.73 of today's kernel:
  `[4194304, 2]` with 4,096 ids took 0.647 ms against 47.6 ms for the ballot
  kernel, and `[1048576, 1]` with 8 ids 0.62 of the scalar stage.
- 4 ids win on 58 shapes. Against the ballot kernel, on rows of 8 to 16,
  they win on every table from 8,192 rows except 50,257 rows, at 0.30 to
  0.81. Against the scalar stage they win on some tables from 32,000 rows,
  at 0.63 to 0.89.
- 65,536 rows win at 4 to 7 of the 8 id counts for each width, some only
  narrowly: 0.85 to 0.99 of the scalar stage on rows of 1. The ballot
  kernel beat the walk at 65,536 rows of 8 with 256 ids (1.17).
- 128,256 rows win at every id count for rows of 1 to 5, 8 and 12:
  `[128256, 4]` with 1,024 ids took 0.36 of the ballot kernel.
- Short tables lose. On `[8192, 1]` the walk took 1.14 of the scalar stage
  with 4 ids and 5.55 with 4,096. `[32768, 16]` with 256 ids took 2.12 of
  the ballot kernel.
- Row counts with few small divisors lose because they get few threads.
  50,257 is 29 x 1733, so rows of 3 or more get 29 threads a column:
  `[50257, 6]` with 4 ids took 7.67 of the scalar stage. 151,936 is
  2^7 x 1187 and loses up to 3.15 on rows of 4 to 7. The rule's bound of
  3,072 threads already excludes these.

**Later axes.** Today's kernel takes all 270 shapes. The walk ran under 0.9
of today's kernel on 115 and over 1.1 on 138, median 1.23.

- From 65,536 rows up, it won on 83 of 84 shapes. `[2, 4194304, 1]` with
  1,024 ids took 0.248 ms against 17.0 ms for the scalar stage, and
  `[32, 65536, 4]` with 1,024 ids 0.18 of the ballot kernel. The exception
  is `[2, 65536, 16]` with 256 ids (1.05).
- `[B, V]` vocabulary tables win on 11 of 12, at 0.38 to 0.80 of the scalar
  stage. The exception is `[64, 50257]` with 16 ids (0.93).
- At 16,384 rows the walk is close to today's kernel either way: 21 of 54
  shapes under 0.9 and 23 over 1.1, from 0.46 to 2.53.
- At 1,024 and 4,096 rows it never won by 0.9 and lost by up to 18.4 times:
  `[128, 1024, 8]` with 256 ids took 1.23 ms against 0.067 ms for the
  ballot kernel.

## RTX 5070

Run the same passes on anja (Ryzen 7 7800X3D, RTX 5070, driver 595) with a
release build of this branch at the commit that adds this directory. The commands need a POSIX shell with
`flock`, `pgrep`, `timeout`, `nvidia-smi` and `/proc/loadavg`. The rounds are
fixed: one untimed warm pass with one sample a row, then two passes of 7
samples a row.

```sh
git fetch origin feat/cuda-walk-later-axes-161
git checkout --detach "$(git log FETCH_HEAD --diff-filter=A --format=%H -1 -- benchmarks/2026-11-19-cuda-walk-rule/walk_sweep.cpp)"
cmake --preset release -DBUILD_TESTING=OFF -DINTELLECT_ENABLE_CUDA=ON
cmake --build --preset release --parallel --target intellect
cd benchmarks/2026-11-19-cuda-walk-rule
SAMPLES=1 INTELLECT=../../build/release/intellect ./run_passes.sh rtx5070 warm
rm rtx5070/warm.csv rtx5070/warm.log
INTELLECT=../../build/release/intellect ./run_passes.sh rtx5070 pass1 pass2
python3 analyze.py rtx5070 > rtx5070/analysis.txt
python3 analyze.py rtx3060ti rtx5070 | sed -n '/on every GPU/,$p'
```

Send back `rtx5070/pass1.csv`, `rtx5070/pass2.csv`, `rtx5070/passes.log`,
`rtx5070/compile.log` and `rtx5070/reject.log`. The last command prints the
shapes where the walk ran under 0.9 of today's kernel on both GPUs, from
which #161 sets the rule.
