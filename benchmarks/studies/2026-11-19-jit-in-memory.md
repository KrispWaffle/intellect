# CPU JIT: objects loaded in memory against a linked shared library

Card #53 asked what the CPU JIT saves when it loads the compiler's objects in
memory instead of linking a shared library and loading it with `dlopen`. The
card measured the link at 12 to 28 ms of an 80 to 156 ms miss on Linux, and
left the work in To do because a cache hit (#52) skips everything. This
directory measures misses and hits before and after, on the card's input and on
two larger ones.

AMD Ryzen 7 7800X3D (16 threads), Linux 7.0, GCC 15.2 and clang 21.1.8, Release
builds without CUDA: main at `31d045b` ("main") and this branch ("new"). Each
binary ran twice per compiler, 10 rounds after one warm-up round, the two
binaries alternating, and each run held the machine's quiet lock exclusively.
`passes.log` gives the load average when each run queued for the lock: 1.2 to
2.5, except 6.0 for the first, which queued behind other threads.
tests and whose samples spread no wider than the others' (65.0 to 67.0 ms for
the layer). The script now logs the load once it holds the lock. Every call must give the first
round's bits, and the layer must also match a float64 host reference.

| File | Holds |
|---|---|
| `jit_latency.cpp` | the program; its header lists the workloads |
| `run_passes.sh` | runs both binaries twice per compiler |
| `pass{1,2}-{gcc,clang}-{base,new}.csv`, `passes.log` | the passes |
| `summarize.py` | medians per workload |
| `keep_sources.cpp`, `steps.sh`, `steps.csv` | each build step of the two large workloads timed alone |
| `load_object.cpp` | the in-memory loader alone on the training step's object |

```sh
BASE=<main>/build/release/intellect NEW=<branch>/build/release/intellect ./run_passes.sh /usr/bin/gcc /usr/bin/clang
python3 summarize.py pass*.csv
```

## Results

Medians of 20 samples, in ms. "layer" is the first call of `jit()` on layer
norm then log-softmax over a [4, 16] batch, the card's `program.c`. "kernel" is
`JitKernel::compile` of a two-layer transformer's forward logits (a 368 KB
kernel and a 26 KB entry with one function per stage). "train" is
`Adam::compile` of the same transformer's training step, a 1.1 MB program. A
miss runs with the module cache off; a hit with the record that the warm-up
round stored.

| Workload | Compiler | Miss, main | Miss, new | Saved | Hit, main | Hit, new |
|---|---|---:|---:|---:|---:|---:|
| layer, first `jit()` call | GCC | 66.65 | 57.99 | 8.66 (13%) | 0.83 | 0.71 |
| layer, first `jit()` call | clang | 131.74 | 109.43 | 22.31 (17%) | 0.88 | 0.64 |
| kernel | GCC | 709.95 | 645.23 | 64.72 (9%) | 3.05 | 2.99 |
| kernel | clang | 851.63 | 786.17 | 65.46 (8%) | 3.07 | 2.97 |
| train | GCC | 2284.71 | 2281.80 | within noise | 44.30 | 44.54 |
| train | clang | 3531.91 | 3506.27 | 25.64 (0.7%) | 44.98 | 45.23 |

Of the layer's first call, the module build is 66.22 → 57.59 ms with GCC and
131.32 → 109.04 ms with clang; the rest of the call is tracing, planning and
running, about 0.4 ms.

## Where the time goes

`steps.csv` times each step alone, five runs each (medians):

| Step | GCC | clang |
|---|---:|---:|
| kernel: compile `kernel.c` | 646.1 | 789.4 |
| kernel: compile `entry.c` | 59.4 | 46.2 |
| kernel: link both objects | 17.3 | 25.5 |
| kernel: main's single command | 719.9 | 865.3 |
| train: compile `program.c` | 2233.6 | 3499.3 |
| train: link its object | 19.1 | 27.8 |

- The JitKernel saves the link and the entry's compile: the branch starts one
  compiler per source at once, so `entry.c` builds beside `kernel.c` instead of
  after it. 17 + 59 = 76 ms with GCC against 65 measured.
- A program saves only the link, 19 ms with GCC and 28 ms with clang. For the
  training step that is under 1% of a 2.2 to 3.5 s compile, and GCC's compile
  varies more than that between passes of the same binary (`new` 2257.6 ms in
  pass 1, 2233.4 ms in pass 2), so its difference is noise. Clang's held in
  both passes.
- Loading in memory costs 0.45 ms for the training step's 470 KB object with
  2,137 relocations, and reading it 0.9 ms (`load_object.cpp`). Hits change by
  under 0.25 ms either way: a hit of the small layer skips writing a module
  file and `dlopen`, and a hit of the large program reads and relocates about
  as fast as `dlopen` maps.

So on Linux in-memory loading takes 13 to 17% off the card's miss and 8 to 9%
off a large kernel's, and nothing that matters off a hit. It pays where misses
repeat: CI without a cache, the schedule search's trial compiles, and edits to
a model while it is developed.

## GCC 13.3 on the i7-12700

The same passes on the second machine: Intel Core i7-12700, GCC 13.3, Release
builds of this branch at `c5f5449` against main at `31d045b`, run by the user
with the command below. The one-minute load average was 2.90 at the start of
pass 1 and 1.39 by pass 2's second run, so pass 1 shared the machine with other
work; only the medians came back, not the per-pass spread. Medians of 20
samples, in ms:

| Workload | Miss, main | Miss, new | Saved | Hit, main | Hit, new |
|---|---:|---:|---:|---:|---:|
| layer, first `jit()` call | 65.82 | 54.30 | 11.52 (18%) | 0.90 | 0.84 |
| kernel | 650.68 | 571.06 | 79.62 (12%) | 3.32 | 2.94 |
| train | 1950.51 | 1931.19 | 19.32 (1.0%) | 56.65 | 55.83 |

The module build alone saved 11.46 ms for the layer and 17.97 ms for the
training step. The gains match the Ryzen's in kind and are somewhat larger:
the layer's miss drops by 18% instead of 13%, the kernel's by 12% instead of 9%,
and the training step saves about one link. Hits stay within 0.8 ms.

To repeat the GCC passes on the second machine, from a checkout of this branch
(the run replaces the GCC CSVs in that checkout):

```sh
git worktree add --detach /tmp/jit-main 31d045b
(cd /tmp/jit-main && cmake --preset release -DINTELLECT_ENABLE_CUDA=OFF && cmake --build build/release --target intellect --parallel 8)
cmake --preset release -DINTELLECT_ENABLE_CUDA=OFF && cmake --build build/release --target intellect --parallel 8
cd benchmarks/2026-11-19-jit-in-memory
BASE=/tmp/jit-main/build/release/intellect NEW=$PWD/../../build/release/intellect ./run_passes.sh /usr/bin/gcc
python3 summarize.py pass*-gcc-*.csv
```
