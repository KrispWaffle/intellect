# How much of a schedule search compiling takes

Card #170 asked whether a schedule search spends most of its time in
`Kernel::compile`. If it does, compiling a batch's plans at once is worth
doing. The card said to measure that first and to close the card if it does
not. This directory holds that measurement and then the change it led to,
timed with one compile job and with four.

| File | Holds |
|---|---|
| `phases.patch` | timers around the search's phases, for `src/runtime/schedule_search.cpp` of main at 2390260 |
| `search_share.cpp`, `run.sh`, `results.csv` | the share of each phase, two passes |
| `analyze.py` | the tables below, from `results.csv` and `jobs.csv` |
| `jobs.cpp`, `run_jobs.sh`, `jobs.csv` | the change: one compile job against four, five runs each |

Machine: Intel Core i7-12700 (20 threads), RTX 3060 Ti with driver 575,
Linux, GCC 13.3.0, clang 18.1.3 (also the LLVM backend's compiler), CUDA
12.9. A Release build, beam 2, the schedule cache off so that every search
measures, and the other `ScheduleSearchOptions` defaults. Every row is a
process of its own. It holds `/tmp/intellect-quiet.lock` exclusively, and on
CUDA `/tmp/intellect-gpu.lock` too. The rounds were fixed before the runs.
The load average in each row (`load1`) includes the row's own kernels, which
run on all 20 threads while they are timed.

## The cases

- **matmul**: `search_schedule` of a 1-stage 256x256x256 matmul, planned
  `Default`.
- **transformer**: the compiles of `examples/training/transformer.cpp` at its
  default size (context 16, width 32, 2 heads, 2 layers) under
  `set_compile_search` with beam 2. They are its prediction kernel, its loss
  kernel and its Adam step. On C and CUDA the step is one program. On LLVM
  each of its outputs is a kernel of many stages.

Each backend and case runs three ways:

- **cold**: an empty JIT module cache. On CUDA the driver's cache
  (`CUDA_CACHE_PATH`) is empty too. This is a first search: every trial is a
  new source.
- **none**: no JIT module cache at all. On CUDA the driver's cache is the one
  the cold run filled.
- **warm**: the JIT module cache the cold run filled, so most trials load a
  module instead of compiling it.

## Where a search's time goes

`phases.patch` adds up wall time inside `Bench`. **compile** is
`Kernel::compile` of the trial plans and of the requested kernel. **checks**
is the two poisoned runs and their comparison. **timing** is the timing
rounds. **inputs** is the compiles and runs of the stages that feed a
stage's search, which `search_program` makes before that stage's first
batch. **other** is the rest of the searches' own wall time: moves, plan
encoding and the search loop. Render took under 2% everywhere and is left
out. Each cell is pass 1 / pass 2:

| Case | Backend | JIT cache | Search s | Compile | Checks | Timing | Inputs | Other | Plans |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| matmul | c-gcc | cold | 0.8 / 0.6 | 77% / 81% | 3% / 4% | 18% / 14% | 0% / 0% | 0% / 0% | 12 / 12 |
| matmul | c-gcc | none | 0.5 / 0.9 | 79% / 84% | 3% / 3% | 18% / 12% | 0% / 0% | 0% / 0% | 12 / 12 |
| matmul | c-gcc | warm | 0.1 / 0.1 | 2% / 2% | 11% / 10% | 84% / 84% | 0% / 0% | 0% / 0% | 12 / 12 |
| matmul | c-clang | cold | 0.5 / 0.5 | 75% / 76% | 2% / 2% | 22% / 21% | 0% / 0% | 0% / 0% | 12 / 12 |
| matmul | c-clang | none | 0.5 / 0.5 | 77% / 76% | 2% / 3% | 20% / 20% | 0% / 0% | 0% / 0% | 12 / 12 |
| matmul | c-clang | warm | 0.1 / 0.2 | 2% / 2% | 8% / 7% | 87% / 89% | 0% / 0% | 1% / 1% | 12 / 12 |
| matmul | llvm | cold | 0.5 / 0.5 | 55% / 54% | 13% / 14% | 31% / 31% | 0% / 0% | 0% / 0% | 12 / 12 |
| matmul | llvm | none | 0.5 / 0.5 | 54% / 55% | 14% / 13% | 31% / 31% | 0% / 0% | 0% / 0% | 12 / 12 |
| matmul | llvm | warm | 0.2 / 0.2 | 1% / 1% | 33% / 29% | 65% / 68% | 0% / 0% | 0% / 0% | 12 / 12 |
| matmul | cuda | cold | 1.8 / 1.8 | 82% / 82% | 1% / 1% | 17% / 17% | 0% / 0% | 0% / 0% | 27 / 27 |
| matmul | cuda | none | 0.6 / 0.6 | 42% / 42% | 2% / 2% | 54% / 54% | 0% / 0% | 1% / 1% | 27 / 27 |
| matmul | cuda | warm | 0.4 / 0.4 | 21% / 20% | 3% / 3% | 74% / 75% | 0% / 0% | 1% / 1% | 27 / 27 |
| transformer | c-gcc | cold | 90.5 / 80.6 | 81% / 79% | 0% / 0% | 12% / 14% | 6% / 6% | 0% / 0% | 2111 / 2112 |
| transformer | c-gcc | none | 111.1 / 102.3 | 79% / 77% | 0% / 0% | 9% / 10% | 11% / 12% | 0% / 0% | 2096 / 2090 |
| transformer | c-gcc | warm | 17.5 / 16.2 | 23% / 20% | 0% / 0% | 72% / 75% | 0% / 0% | 1% / 1% | 2096 / 2083 |
| transformer | c-clang | cold | 73.1 / 73.4 | 76% / 76% | 0% / 0% | 16% / 16% | 7% / 7% | 0% / 0% | 2104 / 2103 |
| transformer | c-clang | none | 93.5 / 93.2 | 74% / 73% | 0% / 0% | 12% / 12% | 13% / 13% | 0% / 0% | 2111 / 2108 |
| transformer | c-clang | warm | 18.2 / 20.0 | 21% / 24% | 0% / 0% | 75% / 68% | 0% / 5% | 1% / 1% | 2119 / 2097 |
| transformer | llvm | cold | 219.3 / 218.7 | 27% / 27% | 0% / 0% | 69% / 69% | 1% / 1% | 0% / 0% | 19803 / 19804 |
| transformer | llvm | none | 716.4 | 70% | 0% | 16% | 13% | 0% | 19769 |
| transformer | llvm | warm | 187.6 / 190.6 | 14% / 15% | 0% / 0% | 82% / 81% | 1% / 1% | 0% / 0% | 19802 / 19828 |
| transformer | cuda | cold | 220.4 / 220.1 | 57% / 57% | 0% / 0% | 41% / 41% | 1% / 1% | 0% / 0% | 4380 / 4381 |
| transformer | cuda | none | 129.7 / 127.3 | 27% / 27% | 0% / 0% | 70% / 70% | 1% / 1% | 0% / 0% | 4359 / 4283 |
| transformer | cuda | warm | 103.2 / 101.9 | 8% / 9% | 0% / 0% | 90% / 89% | 0% / 0% | 0% / 0% | 4373 / 4304 |

Pass 2 left out the LLVM transformer without a JIT cache. That one process
ran for 12 minutes, past the 10 minutes a hold of the shared machine's lock
may last. It is not how the JIT runs by default.

What the table says:

- **C: compiles are most of a first search** for both compilers: 75 to 84%
  with the cache cold or off, in both cases and both passes. The figures for
  GCC 13.3 and clang 18 are within a few points of each other, so the result
  holds whichever compiler the JIT uses (#169 makes it clang only). clang's
  transformer search is faster (73 s against 81 to 91 s). The serial compiles
  of the feeding stages (inputs) add 6 to 13% on top.
- **LLVM: most on the matmul (55%), a quarter on the transformer.** The
  transformer's LLVM step is a kernel per output, and its outputs share most
  of their stages. So in the cold run the JIT cache already answers most
  trials. With no cache at all the same search takes 716 s, and 70% of that
  is compiles. Its 19,800 plans make timing the larger part (69%).
- **CUDA: most only with every cache cold.** The cold transformer search
  spends 57% compiling. From the other two rows, about 92 s of that is the
  driver compiling each trial's PTX to SASS (cold minus none), and about 27 s
  is NVRTC (none minus warm). With the driver's cache warm, compiles are 27%
  of the search, and 8% with the PTX cache warm too. Timing, at about 90 s,
  is the larger part of a CUDA search in every row.
- **With a warm JIT cache, timing dominates everywhere** (65 to 90%). A
  search answered by the schedule cache compiles and times nothing.

## The change

So the C and LLVM search compiles a batch's new plans at once. CUDA does
not, and the reason is not NVRTC. NVIDIA's NVRTC 12.9 guide, section 11.1
"Thread Safety", says: "Multiple threads can invoke NVRTC API functions
concurrently, as long as there is no race condition." The reason is
intellect's own lock. `CudaJitKernel::compile` holds its context's
`ContextOperation` lock from NVRTC to the module load
(`src/backends/cuda/jit.cpp`), and every trial of a search compiles on the
search's one context. On CUDA, threads would only queue for that lock.
Compiling CUDA trials at once would mean taking NVRTC out of the lock in the
CUDA JIT. That would save at most NVRTC's 27 s of the 220 s cold search, and
the driver's 92 s would stay under the lock.

`Bench::time` now compiles each batch's new native plans in sets of
`ScheduleSearchOptions::compile_jobs`, each on a thread of its own. It then
checks and times them one at a time, as before. The default is a quarter of
the hardware threads, from 1 to 4: 4 here, which compiles a whole batch at
once with up to eight compilers. Each trial's compilers hold at most a
quarter of `compile_memory_limit`, so the four of a batch hold together what
one kernel's compile may. That holds whatever the job count is, and it
changes the schedule cache key's version. The JIT module cache was already
safe to share between threads. It writes each record to a temporary file of
a random name and renames it into place (`src/runtime/module_cache.cpp`). A
compiler is spawned with `posix_spawn`, every descriptor past stderr closed,
and waited on by its own pid (`src/support/process.cpp`).

## One job against four

`jobs.cpp` runs the same cases on a Release build of the branch, cold (an
empty JIT cache), with `compile_jobs` 1 and 4. The two alternate in each
round, starting with 1 in odd rounds and 4 in even ones, for 5 rounds each.
Seconds are the search's wall time for the matmul, and the time from the
first compile to the step's first result for the transformer:

| Case | Backend | 1 job s, median (range) | 4 jobs s, median (range) | Speedup | Plans measured, 1 / 4 jobs |
|---|---|---:|---:|---:|---|
| matmul | c-gcc | 0.53 (0.49 to 0.79) | 0.28 (0.27 to 0.35) | 1.87x | 12 / 12 |
| matmul | c-clang | 0.53 (0.52 to 0.54) | 0.31 (0.30 to 0.31) | 1.73x | 12 / 12 |
| matmul | llvm | 0.51 (0.50 to 0.51) | 0.35 (0.35 to 0.35) | 1.46x | 12 / 12 |
| transformer | c-gcc | 78.21 (75.84 to 88.46) | 47.75 (46.87 to 51.66) | 1.64x | 2084,2098,2099,2107,2114 / 2083,2092,2095,2096 |
| transformer | c-clang | 78.00 (76.81 to 78.33) | 50.11 (49.70 to 51.44) | 1.56x | 2105,2108,2111,2114,2115 / 2100,2108,2115,2119,2135 |
| transformer | llvm | 222.62 (221.91 to 223.14) | 219.35 (219.18 to 219.81) | 1.01x | 19785,19787,19792,19796 / 19771,19778,19783,19795,19799 |

Four jobs make a first C search of the transformer 1.56 to 1.64x faster:
78 s becomes 48 to 50 s, and the five runs of each side do not overlap. The
plans measured vary by a few dozen between runs of either job count, because
real timings steer the search. The rows with equal timings in
`schedule.search.native` select the same plans with one job and four.

Why not 4x? Per search, about four plans are measured: 2,111 plans over 527
searches. So a batch's set holds about three new trials, and the requested
kernel's compile, one per search, stays serial. Take 81% of an 80 s search,
about 65 s, as compiles. Then the trial compiles are about 49 s, and three
at once save about 33 s. The measurement saved 30 s.

On LLVM the transformer gains 1.5% (223 s to 219 s, ranges apart). Of its
59 s of compiles, the warm row shows 27 s are module loads that a cold run's
own cache answers too. The rest includes the requested kernel's compile, one
in each of its 4,542 searches, which no job count overlaps. This split is
inferred from the two rows, not timed directly. Its 152 s of timing is
unchanged. The matmul, a search of 12 plans in three batches, gains 1.46 to
1.87x.

## Running it again

Apply `phases.patch` to `src/runtime/schedule_search.cpp` of main at
2390260, build the Release preset, and run
`INTELLECT=build/release/intellect benchmarks/2026-11-22-search-compile-share/run.sh`.
The script writes `results.csv` and takes the locks itself, so do not wrap
it in one. `SKIP` takes rows to leave out as `pass-backend-case-run` words.
On a build of this branch, without the patch, run
`INTELLECT=build/release/intellect benchmarks/2026-11-22-search-compile-share/run_jobs.sh`
for `jobs.csv`. Then run `python3 analyze.py` for the tables.
