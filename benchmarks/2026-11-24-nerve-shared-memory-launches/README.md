# Nerve: the next launch's constants, prefetched as libcuda's graph links do

Settles #183. On the RTX 3060 Ti, 64 chained launches of the mean kernel took
147.72 µs on Nerve against 133.43 µs in a libcuda graph of the same cubin, and
the Adam step 118.67 µs against CUDA graphs' 115.64 µs. In the mean chain the
difference is between and at the start of launches on the GPU (below). The
cause was not shared memory. libcuda's graph links bind the next
launch's constant buffer 0 as constant buffer 5 and have the GPU prefetch it
while the current launch runs. Nerve did not, so in a chain of distinct
kernels with more than about 100 KiB of code, each launch waited about 0.2 µs
for its parameters. Nerve now binds and prefetches the next launch's constants
the same way (`start_next` in `src/backends/nerve/jit.cpp`). The mean chain
takes 132.40 µs, 1.2% less than the libcuda graph, and the step 110.03 µs, 5%
less than CUDA graphs. On the RTX 5070 the mean chain went from 105.35 to
95.17 µs, level with a libcuda graph's 94.93 within the spread between passes,
and the step from 55.84 to 53.06 µs, 13% less than CUDA graphs.

## Result

RTX 3060 Ti (i7-12700, driver 575.57.08, CUDA 12.9), medians of three passes
of [the launch benchmark](../2026-11-22-nerve-launches-and-step/README.md)
(same program and rounds), main's Nerve against this branch in one window, in
µs per call (`passes-rtx3060ti/summary.txt`, `passes.txt`):

| Case | Nerve at main | Nerve here | libcuda graph | CUDA backend, graphs |
|---|---:|---:|---:|---:|
| 1 launch, waited for | 4.59 | 4.60 | 4.12 | 7.13 |
| 64 add-one launches | 56.49 | 57.01 | 57.06 | 62.36 |
| 64 mean launches | 147.72 | 132.40 | 134.05 | 153.61 |
| Adam step | 118.67 | 110.03 | | 115.79 |
| Adam step, program `run()` | 117.25 | 108.65 | | 105.92 |

- The libcuda and CUDA columns are from the same passes as "Nerve here". In
  the passes with main's Nerve they read 4.10, 56.72, 133.43, 115.64 and
  105.78 µs.
- **Mean chain.** 15.3 µs less over 63 links, 0.24 µs each.
- **Add-one chain.** Unchanged within the spread of its passes (56.43 to 57.11
  µs over both builds): 64 launches of the small add-one kernel did not wait
  for their constants (below).
- **Step.** 8.64 µs less, over the 30 links between its 31 stages. Its `run()`
  is still 2.7 µs longer than a CUDA graph's; the step is shorter because its
  host part is (0.5 against 8.8 µs, [the transfers study](../2026-11-22-nerve-step-transfers/README.md)).
- Every round matched the host bit for bit, every loss equals CUDA's, and the
  pass medians of each Nerve row lie within 1.1% of each other. On the mean
  chain Nerve's slowest pass here (132.78 µs) is faster than the libcuda
  graph's fastest (133.17 µs).

RTX 5070 (Ryzen 7 7800X3D, driver 595.99.02), the same `passes.sh` at this
branch's head `72a11319`, nothing else on the machine
(`passes-rtx5070/summary.txt`, `passes.txt`):

| Case | Nerve at main | Nerve here | libcuda graph | CUDA backend, graphs |
|---|---:|---:|---:|---:|
| 1 launch, waited for | 4.23 | 4.24 | 4.47 | 6.54 |
| 64 add-one launches | 42.92 | 43.01 | 42.89 | 48.15 |
| 64 mean launches | 105.35 | 95.17 | 94.93 | 103.61 |
| 64 mean launches, queued | 101.93 | 91.66 | 92.21 | |
| Adam step | 55.84 | 53.06 | | 61.26 |
| Adam step, program `run()` | 54.49 | 51.72 | | 51.95 |

- **Mean chain.** 10.18 µs less over 63 links, 0.16 µs each. Waited for, Nerve
  is 0.24 µs behind the libcuda graph, inside the spread between passes:
  Nerve's passes read 94.85, 95.17 and 95.20 µs, the graph's 94.62, 94.93 and
  94.98. Queued, Nerve is 0.55 µs ahead.
- **Add-one chain.** Unchanged (passes 42.91 to 43.05 µs over both builds).
- **Step.** 2.78 µs less. Its `run()` is now 0.23 µs shorter than a CUDA
  graph's, and the step 13% shorter, most of it the host part (0.5 against
  8.4 µs).

## What libcuda's graph links do

For a graph of 4 dependent mean launches, the chain-barrier study's traces
(`../2026-11-22-nerve-chain-barrier/trace-same-kernel-*.txt`, decoded by its
`decode.py`) give each launch these constant buffers. Addresses are shortened
to their low bits:

| Launch | Constant buffer 0 | Constant buffer 5 | Prefetch on 5 |
|---|---|---|---|
| RTX 3060 Ti, head descriptor (no grid) | | `...10900` | `CONSTANT_BUFFER_PREFETCH_POST` |
| launch 0 | `...10900` | `...12400` | `CONSTANT_BUFFER_PREFETCH_POST` |
| launch 1 | `...12400` | `...13f00` | `CONSTANT_BUFFER_PREFETCH_POST` |
| launch 2 | `...13f00` | `...15a00` | `CONSTANT_BUFFER_PREFETCH_POST` |
| launch 3 (last) | `...15a00` | | |
| RTX 5070, launch k | its own | launch k + 1's constant buffer 0 | `CONSTANT_BUFFER_PREFETCH = PREFETCH_POST` |

- Constant buffer 5 of each launch is constant buffer 0 of the next, with the
  same size: 6,400 bytes on the RTX 3060 Ti and 960 on the RTX 5070. The last
  launch binds none.
- **How the fields are known.** NVIDIA's descriptor headers name them:
  `NVC6C0_QMDV03_00_CONSTANT_BUFFER_PREFETCH_POST(i)` is bit 1073 + 64i in
  `clc6c0qmd.h` (Ampere), and `NVCEC0_QMDV05_00_CONSTANT_BUFFER_PREFETCH(i)`
  is bits 1858:1857 + 4i in `clcec0qmd.h` (Blackwell), where `PREFETCH_POST`
  is 2. That the buffer is the next launch's comes from the addresses in the
  traces. "Prefetched once the launch has started" is our reading of
  `POST`; the measurements below agree with it.
- **Why slot 5.** libcuda uses it. NVRTC's cubins use constant buffers 0 and 2
  to 4 (`cuobjdump -elf` of a kernel with `__constant__` data, a jump table,
  doubles and libm calls), and `nerve.unit` now checks that for both
  generations. Nerve refuses a kernel that binds buffer 5 itself.
- The chain-barrier study's table of fields tried left out constant buffers
  1, 5 and 7. Binding them to unrelated memory with libcuda's sizes
  (`NERVE_EXTRA_CBUFS` below) prefetches nothing a launch uses, and changed
  nothing. A launch also prefetches its own code
  (`PROGRAM_PREFETCH`); libcuda points that at the next launch's code too.
  Doing the same on Nerve changed nothing (`NERVE_PREFETCH_NEXT`).

## How it was found

### Not shared memory

`variants.cpp` times 64-launch chains of kernels that each differ from the
add-one kernel in one way, on Nerve and as a libcuda graph in one process.
Each round's output must equal libcuda's bit for bit. Two passes at main and
at this branch (`variants-rtx3060ti.txt`, `run.sh`), in µs per call (the mean
of the two passes) and the difference per launch in each pass:

| Kernel (64 launches) | What differs from add-one | Nerve at main | libcuda graph | Difference per launch | Nerve here | libcuda graph | Difference per launch |
|---|---|---:|---:|---:|---:|---:|---:|
| `add` | nothing | 60.38 | 60.12 | +0.001 / +0.006 | 60.35 | 60.05 | +0.004 / +0.005 |
| `add_dynamic` | 512 bytes of dynamic shared memory, unused | 59.81 | 59.77 | +0.002 / -0.001 | 60.11 | 59.91 | +0.003 / +0.003 |
| `add_shared` | stages through shared memory and a barrier | 61.92 | 61.78 | +0.002 / +0.003 | 61.52 | 61.42 | +0.002 / +0.001 |
| `add_sync` | a barrier | 60.10 | 59.97 | +0.002 / +0.003 | 60.09 | 59.83 | +0.005 / +0.003 |
| `add_64` | 64-thread blocks | 62.72 | 62.55 | +0.003 / +0.002 | 62.55 | 62.42 | +0.006 / -0.002 |
| `add_256` | 256-thread blocks | 59.05 | 59.27 | -0.005 / -0.003 | 59.22 | 59.34 | -0.003 / -0.001 |
| `spin_16` | 16 dependent multiply-adds | 64.38 | 66.06 | -0.029 / -0.024 | 64.25 | 65.94 | -0.025 / -0.028 |
| `spin_24` | 24 dependent multiply-adds | 69.28 | 68.62 | +0.009 / +0.011 | 68.94 | 68.36 | +0.008 / +0.010 |
| `spin_256` | 256 dependent multiply-adds | 141.28 | 127.97 | +0.208 / +0.207 | 127.37 | 127.43 | -0.000 / -0.001 |
| `marks` | 64 multiply-adds with clock reads | 90.81 | 76.42 | +0.223 / +0.226 | 78.14 | 77.31 | +0.014 / +0.013 |
| `jumps_32` | jumps over 2 KiB of unused code 32 times | 84.75 | 70.67 | +0.220 / +0.220 | 72.81 | 72.28 | +0.008 / +0.008 |
| `straight_1024` | 1,024 multiply-adds unrolled, 32 KiB of code | 361.08 | 332.76 | +0.441 / +0.444 | 333.30 | 334.26 | -0.015 / -0.015 |
| `sum` | each thread sums 32 loads | 131.23 | 123.56 | +0.120 / +0.120 | 116.37 | 124.11 | -0.123 / -0.119 |
| `mean` | the mean kernel: sum, shared-memory reduction | 153.24 | 145.40 | +0.121 / +0.124 | 138.53 | 145.95 | -0.116 / -0.116 |
| `mean_64` | the mean kernel, 64-thread blocks | 184.28 | 168.69 | +0.244 / +0.243 | 167.80 | 169.45 | -0.026 / -0.026 |
| `mean_256` | the mean kernel, 256-thread blocks | 142.44 | 127.69 | +0.231 / +0.230 | 128.81 | 128.28 | +0.008 / +0.009 |

- At main, kernels that declare or use shared memory, or wait at a barrier,
  tie like add-one. A kernel with no shared memory and one load, 256
  dependent multiply-adds (`spin_256`), trailed by more than the mean kernel.
- Here every variant is within 0.014 µs a launch of the libcuda graph or
  faster. The mean chain is now 0.116 µs a launch faster.

### Where the time goes

In probe mode each block's thread 0 records its SM, `clock64` and
`%globaltimer` when it starts and ends, in the last of 200 back-to-back
calls. The first call after an upload is cold and misleading. `marks` also
reads `clock64` after its first dependent operation. At main, 64 launches
(`probes-rtx3060ti.txt`):

| Kernel | Path | Block, cycles | To the first operation, cycles | From one launch's last block to the next's first, ns |
|---|---|---:|---:|---:|
| `add` | Nerve | 413 | | 780 |
| | libcuda graph | 416 | | 845 |
| `marks` | Nerve | 1,075 | 426 | 959 |
| | libcuda graph | 952 | 307 | 813 |
| `mean` | Nerve | 2,768 | | 1,008 |
| | libcuda graph | 2,913 | | 845 |

- The SMs used and the blocks per SM are the same on both paths. The SM clock
  estimated from cycles over global-timer time is 1,658 MHz on Nerve and 1,605
  MHz on libcuda for `marks`, within what the timer's 32 ns steps allow over
  blocks this short, and Nerve's is not the lower one.
- In `marks`, Nerve's blocks reach their first operation about 120 cycles
  later. From there on they run cycle for cycle with libcuda's.
- The link between launches is about 150 to 200 ns longer. The global timer
  ticks in steps of about 32 ns, so differences under about 50 ns are noise.
- Host polling plays no part. Nerve polls host memory. With a host thread
  reading GPU memory during Nerve's wait (`VARIANTS_READ_GPU_MEMORY`), and with
  libcuda's waits sleeping instead of polling (`VARIANTS_BLOCKING_SYNC`),
  nothing changed. Neither did each path alone in its process (`VARIANTS_ALONE`).

### It depends on the chain's code

| Chain of `marks` (about 3 KiB of code each) | Nerve, to the first operation | libcuda graph |
|---|---:|---:|
| 8 launches | 300 | 301 |
| 16 | 303 | 303 |
| 32 | 306 | 306 |
| 48 | 412 | 307 |
| 64 | 426 | 307 |
| 128 | 447 | 310 |
| 64 launches of one function (`VARIANTS_SAME`) | 321 | 321 |

- The extra wait appears between 32 and 48 launches, roughly 90 to 140 KiB of
  distinct code (the same kernel without its clock reads compiles to 2,688
  bytes), and 64 launches of a single function tie. With one function the 64 descriptors
  and constant buffers are still distinct, so they alone do not cause it.
- Padding 2 KiB of unused code between the add-one stages (`VARIANTS_PAD`)
  gives the add-one chain the same extra wait: 532 against 416 cycles a block,
  959 against 813 ns a link. Laying the stages out in launch order
  (`VARIANTS_REVERSE`) changes nothing.
- The byte for byte same code runs in both: `code_dump.cpp` reads back the
  code libcuda loaded and finds it equal to the cubin's text, followed by
  about 2 KiB of zeros per function.
- Inferred, not documented by NVIDIA: the cache that holds a launch's
  constants also holds instructions, so a chain whose code no longer fits
  pushes each launch's constants out before it runs. A prefetch issued while
  the previous launch runs hides that.

### What else was tried

Each setting is a knob in `knobs.py`, applied to main's `jit.cpp` or to
`device.cpp`, probed on the same three kernels at 64 launches
(`probes-rtx3060ti.txt`). libcuda's values come from its traces, from
`objects.cpp`'s log of the objects and controls it creates through the
kernel module, and from `code_dump.cpp`'s trace of its context setup:

| Setting | `marks`: to the first operation, cycles | `marks`: link, ns | `mean`: link, ns |
|---|---:|---:|---:|
| Nerve at main | 426 | 959 | 1,008 |
| libcuda graph | 307 | 813 | 845 |
| `REQUIRE_SCHEDULING_PCAS`, as libcuda sets (`NERVE_PCAS=1`) | 425 | 1,008 | 1,024 |
| invalidate the texture caches too, as libcuda does (`NERVE_TEXTURE=1`) | 426 | 1,008 | 1,024 |
| `PROGRAM_PREFETCH_TYPE` `PREFTECH_POST`, as libcuda sets (`NERVE_PREFETCH_TYPE=1`) | 429 | 1,122 | 1,122 |
| prefetch 8 more 256-byte blocks of code (`NERVE_PREFETCH_EXTRA=8`) | 425 | 991 | 1,024 |
| prefetch no code (`NERVE_PREFETCH_NONE=1`) | 429 | 1,073 | 1,089 |
| prefetch the next launch's code with `PREFTECH_POST`, as libcuda does (`NERVE_PREFETCH_NEXT=1`) | 425 | 1,024 | 1,024 |
| the same over 8 more blocks, libcuda's size (`NERVE_PREFETCH_NEXT=1 NERVE_PREFETCH_EXTRA=8`) | 426 | 1,024 | 1,008 |
| constant buffer 0 declared 6,400 bytes, as libcuda's (`NERVE_CB0_SIZE=6400`) | 426 | 1,008 | 1,008 |
| constant buffers 1, 5 and 7 with libcuda's sizes over the loaded code, prefetch on 5 (`NERVE_EXTRA_CBUFS=1`) | 418 | 975 | 1,008 |
| no finished-stage release on interior launches (`NERVE_INTERIOR_RELEASE=0`) | 426 | 1,024 | 1,024 |
| descriptors 2 KiB apart, as libcuda's (`NERVE_STRIDE=2048`) | 425 | 1,024 | 1,008 |
| and constant buffer 0 1 KiB after its descriptor (`NERVE_QMD_BYTES=1024 NERVE_STRIDE=2048`) | 425 | 1,008 | 1,024 |
| descriptors 64 KiB after the code (`NERVE_BLOCKS_GAP=65536`) | 426 | 1,008 | 1,008 |
| code in memory of its own, not mapped for the host (`NERVE_CODE_SEPARATE=1`) | 426 | 1,024 | 1,008 |
| 2 MiB pages for all GPU memory, code included (`NERVE_HUGE_FROM=0`) | 426 | 1,024 | 1,008 |
| no debugger object (libcuda creates one too) (`NERVE_DEBUGGER=0`) | 426 | 1,024 | 1,024 |
| a synchronous subcontext (`NERVE_SUBCONTEXT_SYNC=1`) | 425 | 1,008 | 1,024 |
| compute preemption CILP, as libcuda sets (`NERVE_PREEMPTION=2`) | 426 | 1,024 | 1,008 |
| a 2,048 µs timeslice, as libcuda sets (`NERVE_TIMESLICE=2048`) | 426 | 1,024 | 1,024 |
| the debugger's exception mask, as libcuda sets (`NERVE_EXCEPTION_MASK=0x3a`) | 426 | 1,008 | 1,024 |
| libcuda's two register writes through the context firmware (`NERVE_REG_419E84=1 NERVE_REG_17E2AC=1`) | 426 | 1,024 | 1,008 |
| `SET_RESERVED_SW_METHOD07` 1, as libcuda sends (`NERVE_SW_METHOD07=1`) | 426 | 1,008 | 1,008 |
| a trap handler address, as libcuda sets one (`NERVE_TRAP_HANDLER=1`) | 425 | 991 | 1,024 |
| all of the above that libcuda sets, together | 413 | 975 | 1,057 |
| **the next launch's constant buffer 0 as buffer 5, prefetched (`NERVE_PREFETCH_CB_NEXT=1`)** | 306 | 829 | 813 |
| **this branch's library** | 306 | 813 | 829 |

- **All of them together.** Every descriptor and context setting libcuda
  uses, except the constant-buffer prefetch, left 413 cycles to the first
  operation.
- **Diagnosis only.** Without the barrier at each link (`NERVE_LINK_MEMBAR=0`)
  every Nerve link is about 200 ns shorter, after short and long kernels alike;
  the barrier stays (#130). Without the data cache invalidate the results are
  wrong.
- **Could not be tried.** libcuda's local memory size (`SHADER_LOCAL_MEMORY_HIGH_SIZE`
  0x640) overruns the stack Nerve allocates, `SELF_COPY_ON_COMPLETION` needs a
  graph's replay buffers, and UVM refused to register a channel when Nerve's
  memory started at libcuda's high addresses. Each made the GPU or the driver
  fail, so none was measured.
- Control memory, where Nerve keeps code, descriptors and constant buffers, is
  cached like any buffer: a pointer chase through it, through a 2 MiB buffer
  and through a 16 MiB buffer with 2 MiB pages costs 215 cycles a load in all
  three (`variants latency 4096`).

## Correctness

- **Stress** (`stress-rtx3060ti.txt`, `stress-rtx5070.txt`, `stress.sh`, the
  chain-barrier study's program): 0 stale reads in 8.39e10 checks over 10,000
  calls with Nerve's settings on each GPU, the count at which the RTX 5070
  showed 96 with the barrier off (#130). The control without the data cache
  invalidate read 97,833,855 on the RTX 3060 Ti and 251,809,305 on the RTX
  5070, so the stress sees stale reads when they happen.
- **Tests.** `nerve.unit`, `nerve.hardware`, `nerve.storage` and
  `nn.resident_training.nerve` pass on both GPUs (`tests-rtx5070.txt`). The hardware tests
  chain stages, link programs and rebind inputs between runs, which
  rewrites the constants a link prefetches.

## Reproduce

```sh
cmake --preset release -DINTELLECT_ENABLE_CUDA=ON -DCUDA_cuda_driver_LIBRARY=/usr/lib/x86_64-linux-gnu/libcuda.so
cmake --build --preset release --parallel 8 --target intellect_core
d=benchmarks/2026-11-24-nerve-shared-memory-launches
$d/passes.sh build/release b8f85e1a out          # the launch benchmark, main's Nerve against this tree
$d/run.sh build/release b8f85e1a variants.txt    # the variant chains, two passes
$d/probes.sh build/release b8f85e1a probes.txt   # every probe and knob
$d/stress.sh build/release stress.txt            # the stale-read stress
```

- `passes.sh`, `run.sh` and `probes.sh` take `/tmp/intellect-quiet.wanted`,
  then the exclusive quiet lock and the GPU lock, once per pass or setting.
  `stress.sh` takes the shared quiet lock and the GPU lock. Each fails on a
  wrong or missing result.
- "Main's Nerve" links main's `src/backends/nerve/jit.cpp` ahead of this
  tree's archive. This change touches only that file and a field the old
  file does not read in `abi.hpp`.
- `code_dump.cpp` (`LD_PRELOAD` the chain-barrier study's `trace.so`) and
  `objects.cpp` (an `LD_PRELOAD` library) record what libcuda loads and
  creates; their sources describe how to run them.
