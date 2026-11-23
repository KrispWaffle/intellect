# Nerve: a training step without copy-engine transfers

Measured for step 2 of #167. At `main` a resident step on Nerve sent each
changed input and its loss through the copy engine, one submission and wait
each. Now a program's inputs and outputs of up to 4 KiB skip it: the host
writes such an input into GPU memory itself, and the GPU writes such an output
into pinned host memory, which the host reads once the program has finished
(`src/backends/nerve/program.cpp`). The 784-128-10 Adam step:

- **RTX 5070.** 64.63 to 58.57 µs, faster than the CUDA backend's graphs
  (61.65 µs) and its direct launches (65.49 µs).
- **RTX 3060 Ti.** 124.69 to 118.61 µs, still slower than CUDA graphs (114.76
  µs).

## The choice

`transfers.cpp` times each way of moving 4 bytes, 7 rounds of 2,000 calls,
three runs (`transfers-rtx3060ti.txt`), each checked: the value each way
arrives, and the chain's result is 32 in every element.

| Way | µs |
|---|---:|
| upload through the copy engine | 3.29 to 3.46 |
| download through the copy engine | 3.06 to 3.23 |
| host write into GPU memory (write-combined), with its fence | 0.075 to 0.090 |
| host read of GPU memory over BAR1 | 0.52 to 0.53 |
| host read of pinned host memory | 0.001 |
| 31-stage chain writing its result to GPU memory | 31.2 to 32.8 |
| the same chain writing its result to pinned host memory | 31.6 to 31.7 |

- The card's two options were to batch the copies into the compute
  submission or to keep the small values where the other side can reach
  them. Batching keeps the copy engine's work and only saves its waits;
  host-visible memory removes the copies, so it is the one taken.
- An input goes to GPU memory the host maps write-combined, the memory
  launch descriptors already live in: the GPU reads it at full speed. The
  upload fences its write before it returns, since the launch that reads the
  input may come from another thread; the write and the fence cost under
  0.1 µs.
- An output goes to pinned host memory: reading GPU memory over BAR1 costs
  0.5 µs for 4 bytes and more for each further word, while the chain that
  writes to host memory runs as fast as the one that writes to GPU memory.
  The last launch of a program ends with a system-scope barrier and the
  submission with a release after the GPU is idle, as libcuda's last launch
  of a CUDA graph does, so the host reads the output after the same signal as
  every other result. The output need not come from the last launch: the
  step's loss is written by a stage that Adam's updates follow, and all 2,750
  losses of each benchmark run equal CUDA's bit for bit.
- A value that is both an input and a result, such as one a `jit()` function
  returns unchanged, goes to pinned host memory too, which the host writes
  and reads directly.
- State a resident program swaps keeps GPU memory at any size, since the GPU
  reads and writes it every step and the host only at `upload_state` and
  `download_state`.

## The step

Medians of three passes of
[the launch benchmark](../2026-11-22-nerve-launches-and-step/README.md) at this
branch, with `main`'s from the same benchmark. On the RTX 3060 Ti
(`passes-rtx3060ti.txt`, `.csv`):

| Adam step, µs | Nerve at `main` | Nerve here | CUDA backend | CUDA backend, graphs |
|---|---:|---:|---:|---:|
| step | 124.69 | 118.61 | 131.43 | 114.76 |
| function call | 123.74 | 117.70 | 130.37 | 113.74 |
| program `run()` | 116.26 | 117.25 | 121.90 | 104.89 |

On the RTX 5070 (`passes-rtx5070.txt`, `.csv`; `main`'s in
`../2026-11-22-nerve-launches-and-step/rtx5070-main.txt`):

| Adam step, µs | Nerve at `main` | Nerve here | CUDA backend | CUDA backend, graphs |
|---|---:|---:|---:|---:|
| step | 64.63 | 58.57 | 65.49 | 61.65 |
| function call | 63.79 | 57.75 | 64.52 | 60.73 |
| program `run()` | 56.64 | 57.21 | 55.97 | 52.25 |

- The host's part of a call, the call minus `run()`, fell from 7.5 µs to
  0.5 µs on the RTX 3060 Ti and from 7.2 to 0.5 µs on the RTX 5070. Past step 157 Adam's first correction scalar rounds to 1 and stops
  changing, so a timed step uploads one scalar and downloads the loss:
  3.5 + 3.1 µs of copies at `main`. `run()` rose by 1.0 µs on the RTX 3060 Ti and 0.6 µs on the RTX 5070, which
  is the order of a PCIe write of the loss to host memory (not profiled).
- On the RTX 5070 that puts Nerve ahead: its step takes 5% less time than with
  CUDA graphs and 11% less than with direct launches, though its `run()` is
  5.0 µs longer than a graph's. A graph's step spends 8.5 µs of host time on
  the uploads and the loss's download, every pass: Nerve's three steps read
  58.71, 58.57 and 58.17 µs against the graphs' 61.58, 61.65 and 61.72.
- On the RTX 3060 Ti Nerve is still 3.9 µs (3.4%) behind CUDA graphs, and all
  of it is the GPU:
  with stage timing on, the stage timestamps of Nerve's step add up to 116.6
  µs of a 117.2 µs `run()`, while CUDA graphs finish their whole `run()` in
  104.9 µs.
  [The barrier study](../2026-11-22-nerve-chain-barrier/README.md#where-the-mean-chains-difference-goes)
  lists what was tried to find the rest.
- The step's 2,750 losses on Nerve equal the CUDA backend's bit for bit at
  this branch too, on both GPUs. `tests-rtx5070.txt` holds the RTX 5070's run
  of the Nerve tests at this branch.

## Reproduce

```sh
d=benchmarks/2026-11-22-nerve-step-transfers
c++ -O2 -std=c++20 -DINTELLECT_ENABLE_CUDA=1 -DINTELLECT_ENABLE_NERVE=1 -I/usr/local/cuda/include -Isrc \
  $d/transfers.cpp build/release/libintellect_core.a -L/usr/local/cuda/lib64 -ldl -lnvrtc -lcuda -lpthread -o transfers
flock /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock ./transfers
```

Take your turn through `/tmp/intellect-quiet.wanted` first, as
`.claude/skills/verify/SKILL.md` says.
