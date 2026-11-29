# Nerve: task chasing on Blackwell's chained launches

For #130, on the RTX 5070. Before this change Nerve took 47.97 µs for 64
dependent add-one launches, against 43.09 µs for a libcuda graph of the same
cubin. On the RTX 3060 Ti the two already cost the same
([the barrier study](2026-11-22-nerve-chain-barrier.md#speed)).

On Blackwell, libcuda's graphs set two descriptor fields that Nerve's did not
([`descriptors-same-kernel-rtx5070.txt`](https://github.com/KrispWaffle/intellect/blob/bench-archive-2026-11/benchmarks/2026-11-22-nerve-chain-barrier/descriptors-same-kernel-rtx5070.txt)):

- `CWD_MEMBAR_TASK_CHASING_ENABLE` on each launch that ends with `L1_MEMBAR`
  and starts the next.
- `FREE_CTA_SLOTS_EMPTY_SM`, 12 on every launch of these 128-thread kernels.

Nerve now sets the first, as libcuda does: version 5 of `qmd::Format` lists it
in `starts_next`, the settings every launch that starts another carries beside
its barrier (`src/backends/nerve/abi.hpp`, `start_next` in `jit.cpp`). Setting
the second as well changed nothing (below), so Nerve leaves it 0.

## Results

RTX 5070 (Ryzen 7 7800X3D, driver 595.99.02), at this branch's first head
`ea37870`, which differs from this one only in its benchmark files. Medians of
three passes, in µs per call (`passes-rtx5070.txt`, `summary-rtx5070.txt`):

| Case | Nerve, no task chasing | Nerve | libcuda graph | CUDA backend, graphs |
|---|---:|---:|---:|---:|
| 64 add-one launches | 47.97 | 43.21 | 43.09 | |
| 64 mean launches | 110.87 | 106.04 | 95.26 | |
| Adam step | 58.22 | 56.01 | | 61.67 |
| Adam step, program `run()` | 56.94 | 54.70 | | 52.28 |

- **Chains.** Task chasing takes 4.76 µs off the 63 links of the add-one
  chain, 0.076 µs each, and Nerve now ties a libcuda graph. The mean chain
  gains 4.4% and is still 11% slower than a libcuda graph.
- **The step.** Its 30 links gain 2.24 µs of `run()`, as much per link as the
  add-one chain's, and the step takes 9% less time than with CUDA graphs. Its
  `run()` is still 2.4 µs longer than a CUDA graph's.
- **Every pass agrees.** The three pass medians of each Nerve row lie within
  0.5% of each other. Pass 1 started at a one-minute load of 1.23, just after
  another job's build had finished.
- **`FREE_CTA_SLOTS_EMPTY_SM` 12** with task chasing: 43.20 µs for the add-one
  chain and 106.04 µs for the mean chain, the same as without it.
- **No stale read** (`stress-rtx5070.txt`): 0 in 8.39e10 checks with Nerve's
  settings over 10,000 calls, the count at which the barrier's absence showed
  96, and 0 in 1.68e10 with the free-slot count. The control without the data
  cache invalidate read 251,853,946, so the stress sees stale reads.
- Every round of every chain matched the host bit for bit, and all 2,750
  losses of every step run equal CUDA's. The Nerve tests and
  `nn.resident_training.nerve` passed at `ea37870` (`tests-rtx5070.txt`).

## Ampere

Ampere's descriptor format (version 3, `clc6c0qmd.h`) has no task-chasing
field: bit 350, where version 5 keeps it, falls inside
`CIRCULAR_QUEUE_ENTRY_SIZE` there, and version 3's only `CWD_MEMBAR` field is
the barrier's type. libcuda sets nothing on the RTX 3060 Ti that the header
does not name: compared bit for bit with Nerve's
(`../2026-11-22-nerve-chain-barrier/trace-same-kernel-rtx3060ti.txt`), every
bit in which libcuda's graph links differ belongs to a named field. So there is
nothing to set on Ampere and nothing to measure, and version 3's `starts_next`
is empty.

## Reproduce

```sh
cmake --preset release -DINTELLECT_ENABLE_CUDA=ON
cmake --build --preset release --parallel 4 --target intellect_core
benchmarks/2026-11-22-nerve-task-chasing/run.sh build/release out NERVE_TASK_CHASING=0 NERVE_TASK_CHASING=1
```

- `run.sh` builds `bench.cpp` and `stress.cpp` with a copy of `jit.cpp` that
  reads its settings from the environment
  ([`knobs.py`](https://github.com/KrispWaffle/intellect/blob/bench-archive-2026-11/benchmarks/2026-11-22-nerve-chain-barrier/knobs.py)), against a
  Release `libintellect_core.a` built from the same commit, since the copy
  must match the archive's headers.
- Three passes under the exclusive quiet lock and the GPU lock. Each times the
  64-launch add-one and mean chains on Nerve and as a libcuda graph, and the
  Adam step, under each setting given.
- Then the stress: 10,000 calls with Nerve's settings, which must find no
  stale read, and a control without the data cache invalidate, which must
  find some.
- It fails when a run fails or a section gives fewer results than it should,
  and prints each row's median of the three pass medians.
- The RTX 5070 run above also timed `NERVE_FREE_CTA=12`, a knob that `run.sh`
  and `knobs.py` had at `ea37870`. It was removed once it showed no effect.
