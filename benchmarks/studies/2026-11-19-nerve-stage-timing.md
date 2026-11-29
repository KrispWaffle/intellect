# Nerve stage timing: its cost, and how it compares with CUDA's

Measured for #135, which adds `NerveOptions::stage_timing`. With the option
off, Nerve runs as fast as before: one launch, a 64-launch chain and a
32-stage training step all stay within their run-to-run spread of `main`.
With it on, the training step costs 2.1 µs more (66.3 to 68.4 µs, 3%). A
single `run_device` costs 5.2 µs instead of 2.2 µs, mostly because a timed run
waits for its launch instead of returning once it is queued. Each stage's time
reads 1.1 to 2.1 µs less than the CUDA backend's for the same kernels.

## Conditions

- Intel Core i7-12700, RTX 3060 Ti (Ampere, sm_86, driver 575.57.08), GCC
  13.3, Linux 6.8. NVRTC 12.9.
- `main` at `31d045b`, the branch at `c2aca5e`. Each is a Release build of
  `intellect_core` in a worktree of its own, and the programs here link
  against it.
- `run_passes.sh` waits until no build or test runs and the one-minute load
  is under 2.5 for three checks 20 s apart. It then holds
  `/tmp/intellect-quiet.lock` and `/tmp/intellect-gpu.lock` exclusively for
  three interleaved passes. The load was 1.4 at the start and 1.6 at the end.
  `compare` ran the same way, at a load of 1.0.
- Rounds were fixed beforehand. Each line of `passes.txt` is the median of 7
  rounds of 2000 calls for a chain, or 500 steps for the training step, after
  200 or 100 warm-up calls.

## Programs

- `bench chain <n> [on]` runs an n-launch kernel through `run_device` on device
  buffers, with each launch adding the input to the output. After the timed
  calls it checks the output's total, which counts every launch of every
  call, so a call that launched nothing fails the run. Built with
  `-DSTAGE_TIMING`, `on` turns stage timing on and the program checks that
  the last call recorded one time per launch; a timed call whose timestamps
  did not all land throws.
- `bench step 3 [on]` trains a three-layer MLP with Adam through
  `nn::compile_resident`: 32 stages on Nerve. It checks each of the 100
  warm-up steps' losses against a CPU step within 1e-4, and that the timed
  steps moved the loss.
- `compare` runs five kernels with stage timing on both backends: spins of
  known length, `log_softmax`, `layer_norm` and two matmuls. It runs each
  kernel on device buffers and fills the output with NaN before every call.
  It checks that both backends' outputs agree, and that every sampled call
  returns its backend's result. It prints each stage's median over 201 runs, with each
  backend in a block of its own, then Nerve again with a CUDA run before each
  of its runs.

Build, from the repository root, with `$MAIN` and `$BRANCH` each a Release
build tree of `intellect_core` at those commits:

```sh
d=benchmarks/2026-11-19-nerve-stage-timing
flags="-O2 -std=c++20 -DINTELLECT_ENABLE_CUDA=1 -DINTELLECT_ENABLE_NERVE=1 -I/usr/local/cuda/include"
libs="-L/usr/local/cuda/lib64 -ldl -lnvrtc -lcuda -lpthread"
c++ $flags -I$MAIN/../../src $d/bench.cpp $MAIN/libintellect_core.a $libs -o $d/bench-main
c++ $flags -DSTAGE_TIMING -Isrc $d/bench.cpp $BRANCH/libintellect_core.a $libs -o $d/bench-branch
c++ $flags -DSTAGE_TIMING -Isrc $d/compare.cpp $BRANCH/libintellect_core.a $libs -o $d/compare-branch
$d/run_passes.sh $d/passes.txt
flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock $d/compare-branch
```

## Cost with the option off and on

Medians of the three passes, in µs per call (`passes.txt`):

| Case | `main` | branch, off | branch, on |
|---|---|---|---|
| 1 launch | 2.23, 2.23, 2.23 | 2.24, 2.23, 2.25 | 5.57, 5.24, 5.25 |
| 64 launches | 60.99, 61.89, 62.33 | 61.23, 61.32, 62.47 | 67.92, 68.27, 67.94 |
| 32-stage training step | 66.09, 66.43, 66.28 | 66.13, 66.37, 66.18 | 68.09, 68.67, 68.36 |

- **Off.** Every branch median lies inside the range of `main`'s rounds in
  the same pass (`passes.txt` lists each pass's minimum and maximum). With
  the option off, the launch descriptors, the command slot and the result of
  six graphs, and the descriptors of a linked pair, hash the same at `main`
  and at the branch head `df02318` (`identity-main.txt`, `identity-branch.txt`).
- **On, training step.** A program waits for its launches with or without
  stage timing, so this row isolates what timing adds: 2.1 µs a step, about
  65 ns a stage. That is the start timestamp's command, a release per launch
  into host memory, clearing and reading 33 timestamps, and reporting them.
- **On, `run_device`.** Untimed, a call returns once its launches are queued,
  so 2.2 µs is the queue's throughput. A timed call waits for its launches
  and reads their timestamps before it returns. The 64-launch chain pays the
  same wait once per 64 launches: 6.5 µs, 10%.

The branch measured is `c2aca5e`. The branch head adds one change on this
path since: a run clears its previous times when it starts instead of just
before it launches, which is the same single call in another place.

`identity.cpp` reads Nerve's private state, so it builds against a copy of
`src/backends/nerve` with `Device`'s private members made public and a
`ProgramAccess::dump` that returns a kernel's descriptor bytes
(`control.host + blocks_at`, `stride` bytes per launch). Compile the copy's
four `.cpp` files and `identity.cpp`, put the copy's include directory before
`src`, and link a debug `libintellect_core.a` after them, once at each commit.

## Stage times on Nerve and on CUDA

Medians of 201 runs, in µs (`compare.txt`):

| Kernel and stage | CUDA | Nerve | Nerve after a CUDA run |
|---|---|---|---|
| spins 1x, stage 0 | 122.88 | 121.25 | 190.75 |
| spins 3x, stage 1 | 363.52 | 361.47 | 355.33 |
| spins 1x, stage 2 | 122.88 | 120.83 | 118.78 |
| 20 short spins, stage 0 | 4.10 | 2.34 | 84.93 |
| 20 short spins, each later stage | 4.10 | 2.05 | 2.05 |
| `log_softmax` 1024x1024, one stage | 29.70 | 28.61 | 112.83 |
| `layer_norm` 512x1024, one stage | 27.65 | 26.50 | 110.94 |
| matmul, stage 0 | 20.48 | 18.85 | 104.93 |
| matmul, stage 1 | 20.48 | 18.43 | 19.46 |

- **The same kernels, 1.1 to 2.1 µs apart.** Each Nerve stage reads 1.1 to 2.1 µs
  less than CUDA's. A CUDA stage runs from the event before it to the event
  after it, so it can also span the host issuing the next launch and the event.
  A Nerve launch starts the next one from its descriptor on the GPU, with
  nothing in between.
- **The same clock.** Single runs on both backends read in steps of
  1.024 µs (4.10 = 4 x 1.024, 2.05 = 2 x 1.024): the GPU stamps the end of a
  launch to that resolution. Nerve stamps the run's start to 32 ns, so its
  first stage can read a fraction of a step.
- **A context switch lands in the first stage.** When a CUDA run comes before
  each Nerve run, Nerve's first stage reads about 80 µs more, and its later
  stages do not. The host stamps the start before the GPU switches from the
  CUDA context to Nerve's, so the switch counts as part of the first launch.
  CUDA's own first stage does not show it, which suggests CUDA records its
  start event on the engine, after the switch. Stamping Nerve's start on the
  compute engine would need a separate method for each generation
  (`SET_REPORT_SEMAPHORE_A` to `_D` on Ampere, `SET_REPORT_SEMAPHORE_*` at
  0x158 on Blackwell), and the Blackwell one cannot be checked on this
  machine. `docs/nerve.md` states the effect instead. A program that uses
  Nerve alone does not see it, as the second column shows.
- The spins count clock cycles, so their times follow the SM clock. The 3x
  spin read 355 µs after a CUDA run against 361 µs alone, a clock difference,
  not a timing one.
