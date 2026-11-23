# Nerve's launches and training step against CUDA, libcuda and tinygrad

Measured for #132 and step 1 of #167, at `main` (`2390260`). The same kernels
run on Nerve, on the CUDA backend directly and with graphs, on raw libcuda
directly and as one graph, and through tinygrad's runtime; the same resident
Adam step runs on Nerve and on the CUDA backend.

At `main`, on the RTX 3060 Ti and the RTX 5070:

- **One launch.** A Nerve launch that is waited for takes 4.82 µs on the RTX
  3060 Ti, against 4.14 µs for a libcuda graph, and 4.31 µs on the RTX 5070,
  against 4.50 µs: Nerve is faster on the RTX 5070 only. The CUDA backend
  takes 6.5 to 7.4 µs on both.
- **64 dependent launches.** Nerve takes 71.01 µs on the RTX 3060 Ti and 53.52
  µs on the RTX 5070, against 57.11 and 42.93 µs for a libcuda graph and
  63.24 and 48.29 µs for the CUDA backend's graphs. #130 closes much of this
  gap.
- **The Adam step.** Nerve takes 124.69 µs on the RTX 3060 Ti and 64.63 µs
  on the RTX 5070, against 132.14 and 65.56 µs for the CUDA backend's direct
  launches and 115.15 and 61.14 µs for its graphs. Every one of the 2,750
  losses is the same, bit for bit, on all three paths on each GPU.
- **tinygrad.** On CUDA, from Python, 7.4 to 7.6 µs for one launch and 13 to 15
  µs per launch in a chain. Its NV backend does not open the RTX 3060 Ti on
  driver 575; on the RTX 5070 it takes 38.64 µs for one launch.

## Conditions

- Intel Core i7-12700, RTX 3060 Ti (Ampere, sm_86, 38 SMs, driver
  575.57.08), GCC 13.3, Linux 6.8, CUDA 12.9 (NVRTC and toolkit), tinygrad
  0.14.0 on Python 3.12.
- AMD Ryzen 7 7800X3D, RTX 5070 (Blackwell, sm_120, 48 SMs, driver
  595.99.02), GCC 15.2, tinygrad 0.14.0, run by the same script
  (`rtx5070-main.txt`).
- A Release build of `intellect_core` at `main`; `bench.cpp` links against it.
- `run_passes.sh` takes its turn through `/tmp/intellect-quiet.wanted`, then
  holds `/tmp/intellect-quiet.lock` and `/tmp/intellect-gpu.lock` exclusively
  for each of three passes, so no build, test or other timing ran during a
  pass. On the RTX 3060 Ti the one-minute load average fell from 2.84 to 1.27
  over the three passes, from work that ended before the first. On the RTX
  5070 the first two passes started at 2.86 and 3.19, with another job just
  begun elsewhere, and ended at 1.1 to 1.2. Each file records the load at the
  start and end of each pass.
- Rounds are fixed in the programs: a chain path runs 200 warm-up calls, then
  7 rounds of 2,000 calls, and a step path 50 warm-up steps, then 9 rounds of
  300. The paths take turns round by round within one process. Each line is
  the median round; the tables give the median of the three passes' medians.

## Paths

| Path | A call |
|---|---|
| nerve, waits | `NerveKernel::run_device`, then a wait until the launches finish |
| nerve, queued | `run_device` alone, which returns once the launches are queued; one wait per round |
| cuda backend, direct | `CudaJitKernel::run_device`, which returns when the launches finish |
| cuda backend, graphs | the same with `CudaJitOptions::graphs` |
| libcuda direct, waits / queued | `cuLaunchKernel` for each launch on one stream, then `cuStreamSynchronize` / one per round |
| libcuda graph, waits / queued | `cuGraphLaunch` of the captured launches, then `cuStreamSynchronize` / one per round |
| tinygrad CUDA launch by launch | tinygrad's runtime calls each program, then `synchronize()` / one per round |
| tinygrad NV launch by launch, one queue | the same on NV; or every launch of a call in one hardware queue, as tinygrad's graph submits them |

Every path runs the same CUDA source. Nerve and libcuda load the cubin NVRTC
makes with Nerve's options; the CUDA backend loads PTX; tinygrad compiles the
source with its own NVRTC options, to PTX on CUDA and to a cubin on NV. Every
path has buffers of its own. On NV, tinygrad's queued calls wait whenever
they could fill half of the arena it takes launch arguments from, which it
reuses without waiting for the GPU (`tinygrad_chain.py`).

## Kernels and checks

- **Add-one chain.** Launch s reads the 4,096 floats launch s - 1 wrote and
  adds one, in 32 blocks of 128 threads. The output is 1 + s for every
  element after s launches.
- **Mean chain.** Launch s writes `(b[(i + 1) % n] - mean(b)) + in[i]`, so
  every block reads every element every block of the launch before wrote.
- **Adam step.** A 784-128-10 ReLU MLP with softmax cross-entropy, batch 64,
  through `nn::compile_resident`: 31 stages on Nerve.
- Each chain path first runs one call into an output filled with NaN, which
  must then match the host's arithmetic bit for bit. The last launch of every
  call adds one to a counter on the GPU. Every round starts with a NaN output
  and a zero counter, and after it the output must match the host's and the
  counter must hold the round's calls.
- The step's first five losses match a CPU step within 1e-4. Every session
  must take exactly its 2,750 steps, every round must report one function call
  and one program run per step, every loss must equal the CUDA backend's
  direct launches bit for bit, and the loss must fall to under half its start.
- `run_passes.sh` fails when a run or a pass fails, or when any of its 30
  pass and case sections is missing or gives fewer results than it should: 8
  per chain, 9 for the step, 2 per tinygrad CUDA chain, and 4 per tinygrad NV
  chain unless tinygrad printed that it could not open the device.

## Results at `main`

### RTX 3060 Ti

Medians of three passes, in µs per call (`rtx3060ti-main.txt`, `.csv`):

| Path | 1 launch | 64 add-one | 64 mean |
|---|---:|---:|---:|
| nerve, waits | 4.82 | 71.01 | 148.51 |
| nerve, queued | 2.44 | 68.59 | 146.41 |
| cuda backend, direct | 7.44 | 105.53 | 198.60 |
| cuda backend, graphs | 7.21 | 63.24 | 154.47 |
| libcuda direct, waits | 4.51 | 101.76 | 182.82 |
| libcuda direct, queued | 1.82 | 98.30 | 189.24 |
| libcuda graph, waits | 4.14 | 57.11 | 134.85 |
| libcuda graph, queued | 1.63 | 54.57 | 132.16 |
| tinygrad CUDA, waits | 7.38 | 932.18 | 945.95 |
| tinygrad CUDA, queued | 4.12 | 929.49 | 938.63 |

| Adam step | Step | Function call | Program `run()` |
|---|---:|---:|---:|
| Nerve | 124.69 | 123.74 | 116.26 |
| CUDA backend, direct | 132.14 | 131.10 | 122.50 |
| CUDA backend, graphs | 115.15 | 114.11 | 105.39 |

### RTX 5070

Medians of three passes, in µs per call (`rtx5070-main.txt`, `.csv`):

| Path | 1 launch | 64 add-one | 64 mean |
|---|---:|---:|---:|
| nerve, waits | 4.31 | 53.52 | 110.55 |
| nerve, queued | 1.42 | 50.42 | 107.05 |
| cuda backend, direct | 7.25 | 93.27 | 113.32 |
| cuda backend, graphs | 6.50 | 48.29 | 103.61 |
| libcuda direct, waits | 4.95 | 88.13 | 106.86 |
| libcuda direct, queued | 1.31 | 84.92 | 103.25 |
| libcuda graph, waits | 4.50 | 42.93 | 94.94 |
| libcuda graph, queued | 2.05 | 40.94 | 92.20 |
| tinygrad CUDA, waits | 7.63 | 807.75 | 822.63 |
| tinygrad CUDA, queued | 4.26 | 805.97 | 817.48 |
| tinygrad NV launch by launch, waits | 38.64 | 2653.91 | 2654.24 |
| tinygrad NV launch by launch, queued | 35.10 | 2648.92 | 2642.19 |
| tinygrad NV one queue, waits | 36.77 | 1933.85 | 1994.83 |
| tinygrad NV one queue, queued | 32.24 | 1874.23 | 1881.21 |

| Adam step | Step | Function call | Program `run()` |
|---|---:|---:|---:|
| Nerve | 64.63 | 63.79 | 56.64 |
| CUDA backend, direct | 65.56 | 64.65 | 56.17 |
| CUDA backend, graphs | 61.14 | 60.22 | 51.74 |

### What they show

- **Passes agree.** On the RTX 3060 Ti half of the Nerve, CUDA and libcuda
  rows' three pass medians lie within 0.5% of each other and all within 2.7%;
  tinygrad's lie within 6.7%. On the RTX 5070 half lie within 1.1% and all
  within 6.8%, the widest being the CUDA backend's single graph launch in the
  first pass, which started at a load of 2.86; tinygrad's lie within 4.5%.
- **Where a step's time goes.** The step is the function call plus about 1
  µs of training bookkeeping. The call minus `run()` is the host's part:
  uploads of the inputs that changed, the loss's download and checks. It is
  7.5 µs on Nerve and 8.7 µs on CUDA graphs on the RTX 3060 Ti, 7.2 and 8.5
  µs on the RTX 5070. Each changed input and the download are a copy-engine
  submission and wait on Nerve, 3.2 to 3.5 µs each on the RTX 3060 Ti
  ([the transfers measurement](../2026-11-22-nerve-step-transfers/README.md)).
  `run()` is the stages: 116.3 µs on Nerve and 105.4 on CUDA graphs on the
  RTX 3060 Ti, 56.6 and 51.7 µs on the RTX 5070.
- **Waiting.** A single launch that waits costs 2.4 to 2.7 µs more than the
  queued rate on Nerve and on libcuda on the RTX 3060 Ti, and 2.5 to 3.6 µs on
  the RTX 5070: the launch's run and the wait for it. Nerve's queued rate,
  2.44 µs on the RTX 3060 Ti and 1.42 µs on the RTX 5070, is host work: each
  submission writes its
  commands and the ring entry through write-combined memory, fences, and
  reads the put index back across PCIe before the doorbell
  (`Device::submit`) (inferred from the code; not profiled).
- **The 64-launch add-one chain.** Nerve links its launches on the GPU as a
  libcuda graph does, so its gap to the graph is per link: 13.9 µs over 63
  links on the RTX 3060 Ti, 10.6 µs on the RTX 5070. #130 finds the cause on
  the RTX 3060 Ti and about half of it on the RTX 5070: every Nerve descriptor
  invalidated its constant buffers
  ([the barrier study](../2026-11-22-nerve-chain-barrier/README.md)).
- **libcuda's queued mean chain.** On the RTX 3060 Ti, queued direct launches
  of the mean chain take longer than waited ones, 189.24 against 182.82 µs, in
  every pass; on the RTX 5070 they do not. That row is libcuda's; nothing here
  depends on it, and it was not explained.
- **tinygrad.** Its runtime calls `cuLaunchKernel` through ctypes, about 14.6
  µs per launch here; the chains measure Python, not the GPU. On this GPU its
  NV backend stops while opening the device (`nv-error-rtx3060ti.txt`):
  `NVA06C_CTRL_CMD_GPFIFO_SCHEDULE` returns `NV_ERR_INVALID_ARGUMENT`.
  tinygrad 0.14.0 uses its structures from driver 570 below driver 580, and
  Nerve, which makes the same call successfully, needs driver-575 layouts
  for two other structures, so a layout difference is the likely cause
  (inferred). On the RTX 5070 with driver 595 tinygrad's NV backend runs: one
  launch takes 38.64 µs, and a 64-launch chain 2,654 µs launch by launch and
  1,934 µs in one hardware queue, about 41 and 30 µs per launch from Python.

## Reproduce

```sh
cmake --preset release -DINTELLECT_ENABLE_CUDA=ON -DCUDA_cuda_driver_LIBRARY=/usr/lib/x86_64-linux-gnu/libcuda.so
cmake --build --preset release --parallel 4 --target intellect_core
python3 -m venv tinygrad-venv && tinygrad-venv/bin/pip install tinygrad==0.14.0 numpy
benchmarks/2026-11-22-nerve-launches-and-step/run_passes.sh build/release tinygrad-venv/bin/python out
```

`bench chain add|mean <stages> [path...]` and `bench step` run one case;
`bench dump add|mean <stages> <dir>` writes a chain for
`tinygrad_chain.py <dir> CUDA|NV`.
