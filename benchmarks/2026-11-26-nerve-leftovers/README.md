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

Each launch descriptor writes the number of finished stages to host memory,
and each submission starts with a host semaphore release that sets it to
zero (a channel command since PR #252). It names the stage that was running
when the GPU reports an error, and on Blackwell a run waits for it to count
every launch ([below](#a-warp-error-on-blackwell-and-how-a-run-waits-for-it)).
#134 compared its cost at load 5. `no-finished-stages` drops the releases,
the reset and Blackwell's acquire; the tables are from `rtx3060ti/summary.txt`,
at this branch's head:

| µs per call | with the word | without | libcuda graph, same processes |
|---|---:|---:|---:|
| One launch, queued | 2.28 | 2.23 | |
| One launch, waited for | 4.63 | 4.56 | 4.12, 4.09 |
| 64 add-one launches, waited for | 57.94 | 58.22 | 57.69, 57.88 |
| 64 mean launches, waited for | 132.39 | 132.43 | 134.12, 134.11 |
| Adam step (31 stages) | 110.19 | 109.52 | CUDA graphs 115.02, 114.88 |

The word costs a run 0.05 to 0.07 µs and the chains nothing beyond the
spread between processes; the step's 0.67 µs is 0.14 µs of that spread (the
CUDA graphs rows of the same processes) and about 16 ns for each of its 31
launches' releases. The step differs by up to 0.3 µs between two builds of
the same Nerve sources (`ownership/bisect-summary.txt`), and by 0.19 µs
between `main`'s Nerve sources and this head's linked ahead of the same
archive (`rtx3060ti/bisect-step.txt`). Before Blackwell needed the word for
completion, the reset cost 0.01 µs a run (`rtx3060ti/before-completion-fix/`).
It stays.

## Every wait drains every queued launch

`upload` and `download` wait for everything queued on the context, not only
for the launches that use their buffer. `download-no-drain` lets a download
skip that wait:

| µs | drains | does not drain |
|---|---:|---:|
| 4-byte download, nothing queued | 3.29 | 3.27 |
| 4-byte download right after queuing 16 launches | 315.17 | 313.98 |
| Waiting for the 16 launches and downloading their result | 318.75 | 318.83 |

A download that does not wait still finishes only after the queued launches:
the copy channel's work runs when the compute channel's is done, so
tracking which launches use a buffer would save 1.2 µs of the 315. A context
stays one queue in order, as a CUDA stream is.

## Programs stay synchronous

A program call (a training step, a `jit()` call) waits for its launches at
the end of `run()`. A step downloads its loss and a function its outputs
right after (`src/runtime/function.cpp`, `run_uncommitted`).
`program-queued` returns from `run()` once the launches are queued and lets
the download wait:

| µs | waits in `run()` | waits in the download |
|---|---:|---:|
| Adam step | 110.19 | 109.87 |
| Its `run()` | 108.73 | 1.75 |

The step costs the same; the wait moves. A resident function that only
updates its state downloads nothing, and the wait in `run()` is what
reports a GPU error before the call commits the new state. It stays.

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
`0x7f0000000124` reports `0x7f0000000000` on both GPUs. A misaligned write
to an unmapped page raises the MMU fault and, on the RTX 3060 Ti in most runs,
warp error 0xf too (one full-suite run reported the MMU fault alone); the RTX
5070 has raised the MMU fault alone.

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
releases its count into the finished-stages word, and on Blackwell each
launch submission has the channel acquire the word up to its number of
launches before the wait-for-idle release. An acquire one higher than the
count makes every run hang (a mutation run, stopped by its timeout), so the
acquire is what a run waits on.

On the RTX 3060 Ti the acquire made a queued launch 2.26 to 3.04 µs, a
waited-for one 4.62 to 5.43 µs and the step about 1 µs slower
(`rtx3060ti/acquire-everywhere/summary.txt`, head against `no-acquire`);
resetting the word after the completion release instead of before the
launches gave the same 5.44 µs. Ampere needs none of it: a faulted launch
stops its channel before the wait-for-idle release, so the run's number never
arrives and every design reported faults there. The acquire is keyed on the
GPU (`Generation::finishes_faulted_launches`), and at this head the RTX 3060
Ti's numbers equal `main`'s (`rtx3060ti/summary.txt`: a waited-for launch
4.63 against 4.60 µs, queued 2.28 against 2.26, the chains within 0.1 µs of
the libcuda rows). An acquire from the compute pipeline instead
(`SET_REPORT_SEMAPHORE` with operation ACQUIRE) is refused with error 69.

A first attempt copied the compute pipeline release that ends libcuda's run
on the RTX 3060 Ti (`SET_REPORT_SEMAPHORE`, `rtx3060ti/libcuda-cuda-trap-methods.txt`)
into each submission and waited for it too. It cost a waited-for launch 0.09
µs on the RTX 3060 Ti (`rtx3060ti/pipeline-release/`), and on the RTX 5070 it
passed the faulted launch as the wait-for-idle release does
(`rtx5070/warp-faults-pipeline-release.txt`), so it was dropped. On Ampere a
faulted launch stops the channel before either release, which is why every
design reported faults there.
