# What #129, #131, #133 and #134 left open in Nerve

Card #145. Each item measured or settled here; `docs/nerve.md` states the
outcome.

| File | What |
|---|---|
| `passes.sh` | builds `benchmarks/2026-11-22-nerve-launches-and-step/bench.cpp` against `main`'s release library, this tree's, and this tree's with each change `knobs.py` makes, and `waits.cpp` against this tree's; runs them in two passes under the exclusive quiet lock and the GPU lock, after checking that no other process uses the GPU; writes `passes.txt` and `summary.txt` |
| `knobs.py` | writes a copy of `src/backends/nerve` with one change: `no-finished-stages`, `program-queued` or `download-no-drain` |
| `waits.cpp` | a 4-byte download of a buffer no launch touches, with nothing queued and right after queuing 16 launches that keep the GPU busy for about 300 µs |
| `commits.sh` | times one launch and the Adam step at given commits' Nerve sources, the same way |
| `ownership/` | the three ways a command slot can hold its submission's names, as patches on the first ownership commit, and their timings |
| `libcuda_setup.c`, `methods.py` | what libcuda's context setup sends on its compute channel, through `benchmarks/2026-11-22-nerve-chain-barrier/trace.cpp`, and a list of the methods in a trace |
| `cuda_trap.cpp` | what libcuda reports for a trap, a trap before a store and a misaligned write |
| `rtx3060ti/` | `passes.sh`'s output on user1pc |

```sh
benchmarks/2026-11-26-nerve-leftovers/passes.sh build/release <main's release build> OUT
benchmarks/2026-11-26-nerve-leftovers/commits.sh build/release OUT <commit>...
```

## Conditions

Intel Core i7-12700, RTX 3060 Ti (Ampere, driver 575.57.08), GCC 13.3,
CUDA 12.9, release builds of `intellect_core` at `main` (`e4c7480a`) and at
this branch. Rounds are fixed in `bench.cpp` (a chain: 200 warm-up calls, then
7 rounds of 2,000; the step: 50 warm-up steps, then 9 rounds of 300) and in
`waits.cpp` (201 rounds). Each line of a table is the median of the two
passes' medians; `passes.txt` has both passes, the one-minute load (1.9 to
2.2) and `nvidia-smi` inside each hold, which listed no other process.
Paths take turns round by round inside one process, so a row is compared
with the libcuda graph row of the same process.

## The finished-stages word

Each launch descriptor but the last writes the number of finished stages to
host memory, and each submission starts with a host semaphore release that
sets it to zero (a channel command since PR #252). It names the stage that
was running when the GPU reports an error. #134 compared its cost at load 5.
`no-finished-stages` drops the release and the reset:

| µs per call | with the word | without | libcuda graph, same processes |
|---|---:|---:|---:|
| One launch, queued | 2.26 | 2.24 | |
| One launch, waited for | 4.58 | 4.57 | 4.11, 4.08 |
| 64 add-one launches, waited for | 57.94 | 57.83 | 57.45, 57.64 |
| 64 mean launches, waited for | 131.57 | 131.55 | 133.26, 133.25 |
| Adam step | 109.70 | 109.44 | |

The word costs at most 0.02 µs a run and 0.11 µs on 64 launches, the size of
the spread between passes, and the step's difference is inside the 0.3 µs
two builds of the same source differ by (`ownership/bisect-summary.txt`:
`main` and the tests-only commit, whose Nerve sources are the same, read
109.40 and 109.69). It stays.

## Every wait drains every queued launch

`upload` and `download` wait for everything queued on the context, not only
for the launches that use their buffer. `download-no-drain` lets a download
skip that wait:

| µs | drains | does not drain |
|---|---:|---:|
| 4-byte download, nothing queued | 3.29 | 3.32 |
| 4-byte download right after queuing 16 launches | 315.01 | 313.67 |
| Waiting for the 16 launches and downloading their result | 318.55 | 318.45 |

A download that does not wait still finishes only after the queued launches:
the copy channel's work runs when the compute channel's is done, so
tracking which launches use a buffer would save 1.3 µs of the 315. A context
stays one queue in order, as a CUDA stream is.

## Programs stay synchronous

A program call (a training step, a `jit()` call) waits for its launches at
the end of `run()`. Every caller downloads results right after: a step its
loss, a function its outputs (`src/runtime/function.cpp`, `run_uncommitted`).
`program-queued` returns from `run()` once the launches are queued and lets
the download wait:

| µs | waits in `run()` | waits in the download |
|---|---:|---:|
| Adam step | 109.70 | 109.56 |
| Its `run()` | 108.22 | 1.83 |

The step costs the same; the wait moves. It stays.

## Who owns a fault record's names

Each command slot records what its submission runs, so a fault met by a
later wait can name the kernel and stage. It held a pointer and a span into
the kernel or program, safe only because frees and program calls drain
first. The first ownership commit gave each kernel and program a `Work`
shared with every submission it queues, and made a waited-for launch 0.08 µs
slower (`ownership/`):

| µs, one launch | waited for | queued |
|---|---:|---:|
| `main` | 4.61 | 2.26 |
| a `shared_ptr` copied into the slot on every launch | 4.72 | 2.25 |
| the same, assigned after the doorbell (`after-doorbell.patch`) | 4.67 | 2.26 |
| borrowed again (`borrowed.patch`, for comparison) | 4.62 | 2.26 |
| copied only when the slot holds another `Work` (`kept.patch`, merged) | 4.62 | 2.26 |

A kernel run again finds its own `Work` in the slots it cycles through, so
the merged form copies nothing on the path that is timed. With it, this
branch's waited-for launch reads 4.58 µs against `main`'s 4.63.

## The copy channel's command slots

Since PR #310 the copy engine carries device buffer transfers, `run()`'s
inputs and output, and program values over 4 KiB. Each copy is written to
the copy channel's first command slot and waited for before the next, so
the channel now reserves one 128-byte slot instead of 64 (8 KiB).

## What a trap reports

#134 named a trap (error 13) only by its stage, from the finished-stages
word: `READ_ALL_SM_ERROR_STATES` had answered `NV_ERR_INVALID_ARGUMENT`
(0x1f). It refuses a count of SMs larger than the GPU has, and #134 passed
the chip's maximum (48 on the RTX 3060 Ti, which has 38). With RM's count from
`NV2080_CTRL_CMD_GR_GET_SM_TO_GPC_TPC_MAPPINGS` it answers on driver 575 and
595, with each SM's warp error, the 64-bit program counter of the warp that
raised it and, for an access, its address. `docs/nerve.md` ("Errors") has
what an error now says; `nerve.hardware`'s `warp_faults` checks it. The
codes, against the names RM's kernel log gave them on the RTX 3060 Ti:

| Kernel | Warp error | RM's kernel log |
|---|---|---|
| `__trap()`, `brkpt` | 0x9 | Illegal Instruction Encoding |
| a shared write past its allocation, a stack overflow | 0xe | Out Of Range Address |
| a misaligned global write | 0xf | Misaligned Address |

The offset into the stage's code is the instruction's: 0x150 is the
`BPT.TRAP` that `cuobjdump -sass` shows for `warp_faults`'s trap kernel on
sm_86, and 0x180 the misaligned `STG`. The read takes 3 to 9 ms after the
error reached the host. The RTX 5070 reports the same codes
(`rtx5070/warp-faults-before-fix.txt`).

An MMU fault names the 4 KiB page, not the address: a write to
`0x7f0000000124` reports `0x7f0000000000` on both GPUs. On the RTX 3060 Ti a
misaligned write to an unmapped page raises the MMU fault and warp error 0xf;
the RTX 5070 raises the MMU fault alone.

## A warp error on Blackwell, and how a run waits for it

On the RTX 5070 a single kernel whose last launch trapped returned success
with a wrong output, and the error reached the next run 17 to 24 ms later
(`rtx5070/warp-faults-before-fix.txt`). `trap_probe.cpp`, built with
`trap_probe.patch` applied, shows (`rtx5070/trap-probe.txt`):

- a faulting run whose trap is in its last launch returns in about 10 µs;
  the SM error state already holds the warp error, and a good run on the
  context throws error 13 about 17 ms after the faulting run started;
- with the trap in the first of three launches, the run itself throws after
  about 17 ms: a launch queued behind the faulted one does not start before
  the channel is reset;
- no setting changes either: the debugger's exception mask, deferred RC,
  `SET_SHADER_EXCEPTIONS`, a trap handler, or no debugger at all.

libcuda reports the error at its synchronize on both GPUs
(`cuda_trap.cpp`: `CUDA_ERROR_LAUNCH_FAILED` for a trap,
`CUDA_ERROR_MISALIGNED_ADDRESS` for the misaligned write). On the RTX 5070 a
good run took 0.12 ms and a faulting one 112 ms for the trap and 35 ms for
the misaligned write (`rtx5070/cuda-trap.txt`): its synchronize waits out the
fault. Its trace (`rtx5070/libcuda-trap-methods.txt`, `rtx5070/libcuda-trap-descriptors.txt`)
shows how. Before the launch an inline DMA writes 5 to a word; the kernel's
own launch descriptor releases 6 to that word when its grid completes
(`RELEASE_SEMAPHORE0`); after the launch the host channel acquires the word
at 6 or more (`SEM_EXECUTE` 3, `ACQ_CIRC_GEQ`), and only then come the
releases its event waits on. A launch that raised a warp error makes neither
its descriptor's release nor its dependent launch, so libcuda's channel
stops at the acquire until the channel is reset.

Nerve's run ended with the host channel's wait-for-idle release alone, which
the faulted launch does not hold back. Nerve now does what libcuda does with
the word it already had: every launch descriptor, the last one included,
releases its count into the finished-stages word, and each launch submission
has the channel acquire the word up to its number of launches before the
wait-for-idle release. An acquire one higher than the count makes every run
hang (a mutation run, stopped by its timeout), so the acquire is what a run
waits on.

A first attempt copied the compute pipeline release that ends libcuda's run
on the RTX 3060 Ti (`SET_REPORT_SEMAPHORE`, `rtx3060ti/libcuda-cuda-trap-methods.txt`)
into each submission and waited for it too. It cost a waited-for launch 0.09
µs on the RTX 3060 Ti (`rtx3060ti/pipeline-release/`), and on the RTX 5070 it
passed the faulted launch as the wait-for-idle release does
(`rtx5070/warp-faults-pipeline-release.txt`), so it was dropped. On Ampere a
faulted launch stops the channel before either release, which is why every
design reported faults there.
