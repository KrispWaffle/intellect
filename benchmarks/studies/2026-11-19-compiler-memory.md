# Compiler memory: the default limit, NVRTC and GCC 13.5

Card #162. The JIT now stops a compiler whose processes hold more than
`JitOptions::compile_memory_limit` (see [docs/api.md](../../docs/api.md)).
This directory holds the measurements behind its default, and settles the
card's other questions: whether NVRTC has the same problem as GCC 13, whether
GCC 13.5 still has it, and whether to report it upstream.

All runs are on user1pc: Intel Core i7-12700, 62 GB of memory, Linux 6.8,
GCC 13.3.0, clang 18, CUDA 12.9 (NVRTC 12.9.86). Every run that could blow up
ran inside `systemd-run --user --scope -p MemoryMax=...`.

## How much memory legitimate compiles take

`make_wrappers.sh` writes gcc, clang and c++ wrappers that log each compile's
peak resident memory as GNU time reports it. `wait4` counts the largest
resident set among the compiler and the subprocesses it waited for, so the
number covers cc1, the assembler and the linker. The debug tree was configured
with the wrappers as `INTELLECT_JIT_CC`, `INTELLECT_JIT_CLANG`,
`INTELLECT_TEST_CC` and `INTELLECT_CLANG`, and with the wrapper as `cxx` in
`intellect.toml`. The JIT cache pointed at an empty directory
(`XDG_CACHE_HOME`), and the cache key includes the compiler path, so every
compile ran.

The full suite (169 tests, all prerequisites, 100% passed) ran 4149 compiles:

| Compiles | Count | Largest peak |
|---|---|---|
| Library JIT (C, LLVM IR, assembly) | 3440 | 150 MB (`program.c`, 2.2 s) |
| Source runner, the user's C++ file | 684 | 359 MB (`benchmarks/suite/training.cpp`) |
| Test drivers that compile all generated kernels at once | 25 | 882 MB (`driver.c`, not a library compile) |

The library's compiles grow with the program. A CPU training step of
`examples/training/transformer.cpp` (`--cpu --steps 1 --width 256 --heads 8
--context 64`) compiled its largest kernel at:

| Layers | Peak | Compile time |
|---|---|---|
| 12 | 0.70 GB | 11 s |
| 24 | 1.26 GB | 24 s |
| 48 | 2.78 GB | 19 s |
| 96 | 9.0 GiB | 56 to 58 s |

At 96 layers two kernels compiled within the 60 s `compile_timeout` while
holding 9.0 GiB each, and the program compile after them timed out. Clang 18
compiled the same 96-layer kernel in 1.47 GiB but took 111 s, past the
timeout. So a legitimate compile that the default timeout lets finish can hold
9 GiB on this machine. Compile times vary with load: the box ran other
threads' builds during these runs.

## The default

`default_compile_memory_limit()` is half the machine's physical memory, at
most 16 GiB. 16 GiB is 1.8 times the largest legitimate compile above. GCC
13's runaway VRP pass grows about 0.6 GB/s (`../2026-11-18-gcc13-vrp`), so it
reaches 16 GiB in about 27 s, where the 60 s timeout used to let it hold
38 GB. Half of physical memory keeps a smaller machine from swapping before
the limit stops the compile.

## NVRTC on the same max/min pattern

The CUDA renderer spells maximum and minimum as the C renderer does,
`(a > b || a != a) ? a : b`, and NVRTC compiles inside the calling process,
where no process limit applies. `nvrtc_sweep.py` compiles each source in its
own process with the CUDA backend's NVRTC options and reports the compile
time and the process's peak resident memory. A process that only loads
libnvrtc peaks at 45 MB.

- `sweep.py`'s 3000 random stage loops (seed 3), rewritten as CUDA kernels
  that keep the loop: all compiled. Peak 78.7 MB at most. Under four parallel
  jobs next to a full test run, the slowest took 3.6 s. Alone, the five slowest
  of the sweep and two that run GCC 13 out of memory (`p0043`, `p0619`) took
  0.02 to 0.07 s.
- The CUDA renderer's own `maximum(relu(x), x) - y` (`cuda_sources.cpp`) at 1,
  4096 and 1048576 elements: 0.04 to 0.07 s, at most 78 MB.
- Fuzz seed 5020, which carries the stage that runs GCC 13 out of memory, on
  CUDA (`intellect_graph_fuzz_gpu_tests --backend cuda --seed 5020 --cases 1
  --steps 16`): 0.65 s and 176 MB for the whole process, CUDA context
  included. Seed 5021: 1.51 s and 187 MB.

NVRTC shows no sign of the GCC 13 problem, so the CUDA path needs no change.

## GCC 13.5

conda-forge's newest GCC 13 is 13.4.0. GCC 13.5.0 was built from the GNU
release (`gcc-13.5.0.tar.xz`, signature checked against the GNU keyring) into
`~/.cache/intellect-test-prereqs/gcc-13.5`, C and C++ only, without root.

- `../2026-11-18-gcc13-vrp/reduced.c` at the JIT's flags under a 4 GB
  `ulimit -v`: GCC 13.5.0 fails after 5.7 s with `cc1: out of memory
  allocating 4064 bytes after a total of 4045074432 bytes`, as 13.3.0 does
  (5.7 s). With `-fno-tree-vrp` both compile it in under 0.3 s.
- Fuzz seed 5020 (`intellect_graph_fuzz_tests --seed 5020 --cases 1 --steps
  16 --cc <gcc 13.5>`), with PR #260's guard: passes in 7 s.
- The same without the guard: it fails after 22 s, as GCC 13.3 does (23 s),
  with `jit: compiling stage 0 of the C kernel 'kernel' with '.../noguard-13.5'
  timed out after 20000 ms`. The fuzzer compiles `maximum(relu(x), x) - y`
  before its random graphs, and that compile is the one that runs away. The
  guard is removed by a wrapper that runs GCC with `-U__GNUC__ -D__GNUC__=12`,
  so the renderer's `#if __GNUC__ == 13` branch drops out and GCC 13 gets
  what main gave it before PR #260.

So GCC 13.5 still has the bug, and PR #260's guard still applies to it.

## The limit on the real failure

`limit_demo.cpp` compiles a two-stage kernel, a sum and then
`maximum(relu(s), s) - y`, with a given compiler and limit. Run through the
CLI (`intellect limit_demo.cpp COMPILER LIMIT_MIB`), peaks from GNU time over
the whole run:

| Compiler | Limit | Result | Time | Peak |
|---|---|---|---|---|
| GCC 13.5 without the guard | 2 GiB | `jit: compiling stage 1 of the C kernel 'kernel' with '...' used more than its 2 GiB memory limit; raise JitOptions::compile_memory_limit` | 3.1 to 4.6 s | 2.15 GiB |
| GCC 13.5 without the guard | 16 GiB, this machine's default | the same, for 16 GiB | 21 s | 16.2 GiB |
| GCC 13.3 without the guard | 2 GiB | the same, for 2 GiB | 2.6 s | 2.06 GiB |
| GCC 13.5 with the guard | 2 GiB | compiled | 0.3 s | 58 MB |

GCC's cc1 answers the SIGABRT the JIT sends before it kills a compile with a
report that names the function it was in, here `kernel_stage_1`. The JIT
names that stage and leaves the report out of the error.

## Upstream

gcc.gnu.org lists GCC 13 as "no longer supported": GCC 13.5 (2026-09-11)
closed the branch, and the supported releases are 14.4, 15.3 and 16.2, none
of which has the bug. A report against GCC 13 can no longer lead to a fixed
release, so none was filed.
