# Nerve: the barrier between chained launches, and constant-buffer invalidation

Settles #130. Nerve's launch descriptors keep their memory barrier: each
launch that starts another carries `CWD_MEMBAR_TYPE_L1_MEMBAR`, and the last
carries `L1_SYSMEMBAR`. Without the barrier the stress below reads stale data
on the RTX 5070: 96 stale reads in 8.4e10 checks, where the RTX 3060 Ti showed
none. libcuda puts the same two barriers on the launches of a CUDA graph on
both GPUs.

What made Nerve's chains slower than libcuda's was something libcuda's graphs
do not do: every Nerve descriptor invalidated its constant buffers. That is
gone (`src/backends/nerve/jit.cpp`). Over 64 add-one launches:

- **RTX 3060 Ti.** 71.01 to 57.11 µs, as fast as a libcuda graph of the same
  cubin (57.28 µs) and faster than the CUDA backend's graphs (62.59 µs).
- **RTX 5070.** 53.52 to 47.92 µs, as fast as the CUDA backend's graphs (48.31
  µs) and still 4.9 µs slower than a libcuda graph (43.04 µs). On Blackwell
  libcuda's graphs also set a field Nerve's descriptors do not (below).

## What libcuda sends

`trace.cpp` is an `LD_PRELOAD` library. It watches the ioctls that map memory
for the host (`NV_ESC_RM_MAP_MEMORY` and the `mmap` after it,
`NV_ESC_RM_ALLOC_MEMORY`) and for the GPU (`UVM_MAP_EXTERNAL_ALLOCATION`), and
the ones that create channels and compute objects. A launch makes no ioctl, so
`trace_dump` walks each channel's GPFIFO ring from the put index the last
`trace_mark` saw to libcuda's current one, turns each entry's GPU address back
into the memory libcuda wrote, and records the segment, along with every launch
descriptor a segment or an earlier descriptor names. `launches.c` makes the
calls and `decode.py` names every method and descriptor field from NVIDIA's
headers, each descriptor by the version its own major and minor fields give.
`nerve_launches.cpp` makes the same dependent launches on Nerve.

For four dependent launches of one small kernel, `descriptors-libcuda-*.txt`
and `descriptors-nerve-*.txt` (`trace-*.txt` hold the raw records; the
RTX 3060 Ti has driver 575.57.08, the RTX 5070 595.99.02) show:

| | libcuda, stream | libcuda, CUDA graph | Nerve |
|---|---|---|---|
| How a launch reaches the GPU | its descriptor inline in its own segment | one segment with a head descriptor; the launches' descriptors were written once at instantiation | one segment naming the first descriptor |
| What starts launch k + 1 | on Ampere the host, after a release; on Blackwell two descriptors with no grid that the launch's `QMD_DECREMENT_DEPENDENCE` releases | `DEPENDENT_QMD0` of launch k | `DEPENDENT_QMD0` of launch k |
| Barrier at the end of a launch that starts another | `L1_SYSMEMBAR` | `L1_MEMBAR` | `L1_MEMBAR` |
| Barrier at the end of the last launch | `L1_SYSMEMBAR` | `L1_SYSMEMBAR` | `L1_SYSMEMBAR` |
| `CWD_MEMBAR_TASK_CHASING_ENABLE` (Blackwell only) | no | on each `L1_MEMBAR` link | no |
| `FREE_CTA_SLOTS_EMPTY_SM` | 0 on Ampere, 12 on Blackwell | 0 on Ampere, 12 on Blackwell | 0 |
| Data cache invalidated at each launch | shader data and texture data | shader data and texture data | shader data |
| Constant buffer 0 invalidated at each launch | yes | no | no (yes before this change) |

A stream launch writes its parameters into constant buffer 0 again and
invalidates it. A graph's launches each bind a constant buffer 0 of their own,
written once at instantiation, and a replay invalidates none of them: the
constant cache does not hand one launch another's parameters. Nerve does what
a replay does. When the host writes code, a descriptor or a constant buffer,
the device marks its caches stale (`Device::caches_stale`), and the next
launch starts with `INVALIDATE_SHADER_CACHES_NO_WFI` including the constant
cache.

`same_kernel.cpp` runs one cubin both ways: a mean chain that `bench dump`
wrote, as a libcuda graph and on Nerve. `descriptors-same-kernel-*.txt` shows
the same barriers and dependences for the same code on both GPUs. Two fields
differ only on Blackwell:

- **Task chasing.** libcuda sets `CWD_MEMBAR_TASK_CHASING_ENABLE` on every
  link that ends with `L1_MEMBAR`, and on no other launch. The field exists
  only in Blackwell's descriptor format (version 5).
- **Free CTA slots.** libcuda sets `FREE_CTA_SLOTS_EMPTY_SM` to 12 on every
  Blackwell launch here, 1,536 threads per SM over these kernels' 128-thread
  blocks, and to 24 on a graph's head descriptor, which has no grid. Ampere's
  format has the field and libcuda leaves it 0.

Neither was tried on the RTX 5070 in this change; trying them belongs to the
gap on Blackwell's chains below. Every other field that differs was tried on
the RTX 3060 Ti (below), and none closes the 10% by which these mean launches
run longer on Nerve than in libcuda's graph there.

## Stale reads with each setting off

`stress.cpp` runs calls of 64 launches of 512 blocks of 256 threads, at least
ten blocks per SM on either GPU. Launch k first reads a ticket that a block
about a third of the grid away wrote in launch k - 1, and counts it when it is
not the value launch k - 1 stored. It then stores to 32 MB so that its own
ticket, its last store, waits behind a long queue. `knobs.py` builds a copy of
`jit.cpp` whose settings come from the environment, and `stress` links it ahead
of the library.

`stress-rtx3060ti.txt` and `stress-rtx5070.txt`, at the top of this stack
(its `jit.cpp` is this branch's):

| Setting | Calls | Checks | Stale reads, RTX 3060 Ti | Stale reads, RTX 5070 |
|---|---:|---:|---:|---:|
| Nerve's descriptors | 2,000 | 1.68e10 | 0 | 0 |
| no data cache invalidate at each launch (control) | 500 | 4.19e9 | 98,273,257 | 252,621,824 |
| no barrier between launches | 10,000 | 8.39e10 | 0 | 96 |
| Nerve's descriptors, `__ldg` loads | 2,000 | 1.68e10 | 0 | 0 |
| no data cache invalidate, `__ldg` loads (control) | 500 | 4.19e9 | 99,139,544 | 251,212,754 |

- The controls show the stress sees a stale read when one happens: without the
  data cache invalidate a launch reads tickets its SM cached two launches
  earlier, with plain loads and with `__ldg`, which goes through the read-only
  path NVRTC may use for a `const __restrict__` input. With Nerve's settings
  it reads none on either GPU.
- **The barrier is needed.** Without it, on the RTX 5070, a launch read a
  ticket the launch before had not finished writing 96 times in 8.4e10
  checks: rarely, and enough to corrupt a result. The RTX 3060 Ti showed none
  in as many checks. #129's two passing runs without the barrier, a 32-stage
  Adam step and a stale-read test, were too short to hit it.
- `tests/nerve/hardware_tests.cpp` keeps a test for each remaining guard.
  `chained_stages_see_previous_stage_writes` compares 8 dependent stages of at
  least 128 blocks with CUDA bit for bit over 200 runs. With the per-launch
  constant invalidate gone, the per-run one carries rebinding: removing it
  too makes `nerve.hardware` fail at its first rebound input ("host run after
  bind_input"), and `queued_runs`' buffer swap then gives a wrong result in
  every element.

## Speed

Medians of three passes of
[the launch benchmark](../2026-11-22-nerve-launches-and-step/README.md), in µs
per call. On the RTX 3060 Ti at this branch (`passes-rtx3060ti.txt`, `.csv`),
with `main`'s from the same benchmark:

| Case | Nerve at `main` | Nerve here | libcuda graph | CUDA backend, graphs |
|---|---:|---:|---:|---:|
| 1 launch, waiting | 4.82 | 4.60 | 4.11 | 7.19 |
| 1 launch, queued | 2.44 | 2.26 | 1.63 | |
| 64 add-one launches | 71.01 | 57.11 | 57.28 | 62.59 |
| 64 mean launches | 148.51 | 148.48 | 134.87 | 154.13 |
| Adam step | 124.69 | 124.54 | | 115.23 |

On the RTX 5070 at `main` and at the top of this stack, whose launches are this
branch's (`../2026-11-22-nerve-launches-and-step/rtx5070-main.txt` and
`../2026-11-22-nerve-step-transfers/passes-rtx5070.txt`):

| Case | Nerve at `main` | Nerve at the top | libcuda graph | CUDA backend, graphs |
|---|---:|---:|---:|---:|
| 1 launch, waiting | 4.31 | 4.23 | 4.52 | 6.47 |
| 1 launch, queued | 1.42 | 1.34 | 2.05 | |
| 64 add-one launches | 53.52 | 47.92 | 43.04 | 48.31 |
| 64 mean launches | 110.55 | 110.86 | 95.25 | 103.63 |

- The add-one chain is all launch overhead. Nerve gained 13.9 µs over 63 links
  on the RTX 3060 Ti, 0.22 µs each, and 5.6 µs on the RTX 5070, 0.09 µs each:
  the cost of invalidating each launch's constant buffer. On the RTX 3060 Ti
  its links now cost what libcuda's do; on the RTX 5070 each still costs 0.08
  µs more.
- Longer launches hide it: the mean chain and the step did not move beyond
  the drift between runs (the CUDA backend's mean chain read 198.60 µs at
  `main` and 197.81 µs here on the RTX 3060 Ti).
- On the RTX 5070 Nerve waits for one launch faster than libcuda does, and
  runs the mean chain 16% slower than a libcuda graph and 7% slower than the
  CUDA backend's graphs.

## Where the mean chain's difference goes

On the RTX 3060 Ti a libcuda graph of the same cubin runs the 64 mean launches
10% faster than Nerve, 134.87 against 148.48 µs. Each change below was made to
a copy of `jit.cpp` or `device.cpp` and timed on the mean chain and the step
under the exclusive locks, in the same process as that graph (`knobs.py`
holds the ones `run.sh` uses). These runs came before every path of the
harness had buffers of its own: the libcuda graph then shared its buffers with
libcuda's direct paths and read 139 to 140 µs, and Nerve 147 to 148. The change
that gave each path its own buffers also gave each libcuda path its own
module, stream and context hold, and the graph read 4% faster after it; which
part did that was not looked into. Nerve's time did not move.

| Change on Nerve | 64 mean launches | Step's `run()` |
|---|---|---|
| none | 147.0 µs (libcuda 139.4) | 116.2 µs |
| no finished-stage release on interior launches | 147.2 | 116.2 |
| prefetch 8 more 256-byte blocks of code | 147.0 | |
| prefetch after the launch, as libcuda does (`PREFTECH_POST`) | 153.3 | |
| invalidate the texture caches too, as libcuda does | 147.1 | |
| `REQUIRE_SCHEDULING_PCAS`, as libcuda sets | 147.9 | |
| a 16 KiB shared-memory carveout instead of 32 | 146.8 | 114.6 |
| 2 MiB pages for every allocation | 148.5 | 118.0 |
| `SET_SPA_VERSION` 0x806 at channel setup, as libcuda sends | 147.9 (libcuda 140.3) | |
| `SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C` 0x13, as libcuda sends | 148.0 | |
| a span overflow area (`SET_VALID_SPAN_OVERFLOW_AREA`), as libcuda sets | 147.0 (libcuda 139.3) | |

None brings the mean launches to libcuda's. Of what libcuda's channel setup
sends and Nerve's does not (the first scenario of `launches.c`'s trace), the
texture pools serve texture loads, which no kernel here makes, and
`SET_CWD_REF_COUNTER` serves the dependence counting of
`DEPENDENT_QMD_ACTION_DECREMENT_DEPENDENCE`, which libcuda uses for stream
launches on Blackwell and which neither driver's graphs nor Nerve use.

The 16 KiB carveout is the only change that helps the step, by 1.6 µs. It
helps by leaving less shared memory than every resident block needs, more L1
cache in exchange for fewer blocks, which suits these kernels and not every
kernel. libcuda's own choice is the smallest carveout that holds every block
an SM can run: in `same_kernel`'s traces it picks 16 KiB for the add-one
kernel (12 resident blocks of 1 KiB), 32 KiB for the mean kernel (12 of 1.5
KiB) and 64 KiB for a kernel of 8 KiB of static shared memory (6 of 9 KiB).
Nerve made the same choice in a trial, and the step's time did not change:
118.92, 118.59 and 118.58 µs before against 118.62, 118.58 and 118.73 µs
after, alternated in one window. So Nerve keeps its carveout.

## Reproduce

```sh
d=benchmarks/2026-11-22-nerve-chain-barrier
$d/run.sh build/release <tinygrad>/runtime/autogen/nv_570.py <tinygrad>/extra/nv_gpu_driver/clc6c0qmd.h out
```

`run.sh` builds everything against a Release `libintellect_core.a`, takes the
shared quiet lock and the GPU lock, writes the traces, decodes them and runs
the stress. It fails if a control finds no stale read or Nerve's own settings
find one. On Blackwell pass `nv_580.py` and `clcec0qmd.h`; the RTX 5070 files
here come from that run at the top of this stack, decoded again with this
`decode.py`.
