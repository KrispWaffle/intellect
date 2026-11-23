# One NVRTC compile per CUDA program

Card #117. A CUDA program, such as a `jit()` function's or a training step's,
compiled each stage with its own NVRTC call and loaded it as its own module.
This measures that against one translation unit holding every stage, then the
library before and after it switched to the one translation unit.

| File | What |
|---|---|
| `program_compile.cpp` | `--dump DIR` compiles a training step or a forward pass through the library and writes each stage's CUDA source. `--time DIR --mode stages\|merged` compiles those sources with NVRTC and loads them with the driver, one module per stage or one module for all, and reads them back from a PTX cache directory, storing them first if it is empty. It checks that every entry resolves and that the cache returns the PTX it compiled |
| `run.sh` | dumps the cases, then for each case and mode runs a process on an empty driver cache (`CUDA_CACHE_PATH`) and PTX cache, then a second process on both, 3 times, into `results-<host>.txt`. Each process holds the quiet lock exclusively and the GPU lock |
| `library.sh` | times the library's own compile of each case (`--dump`), cold then warm driver cache, 3 times, into `library-<label>-<host>.txt` |

```sh
BUILD=build/release benchmarks/2026-11-22-cuda-program-compile/run.sh
BUILD=build/release LABEL=after benchmarks/2026-11-22-cuda-program-compile/library.sh
```

The cases are the example transformer (`examples/training/transformer.hpp`,
context 16, width 32, 2 heads): `train` is an Adam step
(`Optimizer::compile`), `forward` is the logits through `jit()`.

| Case | Stages | Launches | Source |
|---|---|---|---|
| train, 2 layers | 305 | 305 | 202 KB |
| forward, 2 layers | 55 | 55 | 54 KB |
| train, 4 layers | 557 | 557 | 369 KB |

user1pc: Intel Core i7-12700, RTX 3060 Ti (driver 575.57.08), NVRTC 12.9,
GCC 13.3, release build of main `2390260`. Each cell is the median of 3
processes, in milliseconds.

## NVRTC caches under `CUDA_CACHE_PATH`

A first attempt timed 5 compiles in one process, and rounds 2 to 5 ran 3 to
20 times faster than round 1. NVRTC 12.9 is the cause: it compiles a kernel
it compiled before with the same `CUDA_CACHE_PATH` about 3 times faster, in
the same process or a later one.

| `program_compile.cpp --time` on the 55 forward stages | NVRTC |
|---|---|
| empty `CUDA_CACHE_PATH` | 893 ms |
| the same directory again, in a new process | 290 ms |
| a new empty directory | 920 ms |
| the first directory with `CUDA_CACHE_DISABLE=1` | 898 ms |

A new unused `static __device__` function in every source does not change
it, and stages the process never compiled run at the cold speed. So the
tables below run one compile per process: a cold process on empty caches, then
a warm process that inherits them. Warm is what a user sees when running a
program a second time, with the driver's default cache in `~/.nv/ComputeCache`.

## Per-stage modules against one module

| Case | Driver cache | Per stage: NVRTC + load | One module: NVRTC + load | Faster |
|---|---|---|---|---|
| train, 2 layers | cold | 3942 + 1700 = 5642 | 835 + 786 = 1621 | 3.5x |
| train, 2 layers | warm | 1550 + 7 = 1557 | 47 + 3 = 50 | 31x |
| forward, 2 layers | cold | 882 + 479 = 1361 | 347 + 317 = 664 | 2.0x |
| forward, 2 layers | warm | 285 + 1.6 = 287 | 19 + 0.9 = 20 | 14x |
| train, 4 layers | cold | 7242 + 3248 = 10490 | 1568 + 1431 = 2999 | 3.5x |
| train, 4 layers | warm | 2850 + 13 = 2863 | 79 + 6 = 85 | 34x |

With the PTX cache on and warm, NVRTC is replaced by a read of the cached PTX:

| Case | Per stage: read + warm load | One module: read + warm load |
|---|---|---|
| train, 2 layers | 3.6 + 7 = 10.6 | 2.3 + 3.1 = 5.4 |
| forward, 2 layers | 1.1 + 1.6 = 2.7 | 0.9 + 0.9 = 1.8 |
| train, 4 layers | 6.9 + 13 = 20 | 4.2 + 5.7 = 9.9 |

Every stage pays a fixed cost in NVRTC and in the driver, and one module pays
it once. That is the whole difference: the merged source is the same code.

## The library before and after

`CudaJitKernel`'s compile now has a mode that prepares a stage (its scratch
plan, device limits and launch checks) without compiling it.
`ProgramExecutor` prepares every stage that way, compiles one translation
unit with each stage's source in its own namespace, loads it as one module,
and resolves each stage's entries from it. The namespaces keep apart helpers
that several stages define, such as `intellect_bf16`. Entry names already
differ per stage.

`library.sh`, the wall time of `Optimizer::compile` or `jit()`'s `compile`,
median of 3 processes in milliseconds. Before is main `2390260`, after is
this change.

| Case | Driver cache | Before | After | Faster |
|---|---|---|---|---|
| train, 2 layers | cold | 6221 | 1722 | 3.6x |
| train, 2 layers | warm | 1695 | 153 | 11x |
| forward, 2 layers | cold | 1504 | 742 | 2.0x |
| forward, 2 layers | warm | 371 | 100 | 3.7x |
| train, 4 layers | cold | 11232 | 3120 | 3.6x |
| train, 4 layers | warm | 3035 | 214 | 14x |

The library's time also covers tracing, planning and allocation, which did not
change, so a warm compile gains less than NVRTC and the driver alone.

## What one module costs

Both caches key a whole module. With one module per program, a change to one
stage's source misses both for the whole program: about 1.6 s for the 2-layer
training step on a cold driver cache, where one stage alone took about 13 ms to
compile and 6 ms to load. A stage's source changes with the model or with the
compiler, and a changed model changes many stages at once, so the case that
loses is editing the compiler, not using it. Running the same program again,
the common case, is 3.5x faster cold and 31x faster warm.

## The PTX cache stays off by default

On a warm driver cache NVRTC's own caching already brings the 2-layer step's
one compile to 47 ms, and the PTX cache saves 45 of the 50 ms. Only a cold
driver cache leaves NVRTC's 835 ms for it to save, so these numbers do not
argue for turning it on by default.
