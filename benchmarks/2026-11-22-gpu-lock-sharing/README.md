# Holding the GPU lock per test instead of per run

Card #173 asked whether two worktrees finish their full suites sooner if each
GPU test took `/tmp/intellect-gpu.lock` itself, instead of each run wrapping
the whole `ctest` in it, so that one run's CPU-only tests could overlap the
other run's GPU tests. On both GPUs measured, an RTX 3060 Ti and an
RTX 5070, they do not, and the average run finishes later, so `ctest` keeps
the whole-run lock
([`docs/testing.md`](../../docs/testing.md#the-gpu-lock)).

## What was compared

`per-test-lock.patch` takes `97d27dd6` to the tree that was measured,
`aa3d6619`. It runs every `GPU` and `GPU_EXCLUSIVE` test under
`tools/gpu_lock.py`. The machine gets the two slots CTest gives one run
(`tests/gpu_resources.json`) as the flocks `/tmp/intellect-gpu.lock.0` and
`.1`: a `GPU` test takes one, a `GPU_EXCLUSIVE` test both, and each holds
`/tmp/intellect-gpu.lock` shared. A descriptor inherited from a whole-run
`flock /tmp/intellect-gpu.lock ctest` counts as the whole GPU, so the same
build measures both ways. The wrapper then prints a line that restarts the
test's CTest clock (`TIMEOUT_AFTER_MATCH`), so the time CTest reports leaves
any lock wait out. The patch also carries the wrapper's tests
(`tools.gpu_lock`, `tools.cmake_helpers`) and the docs that described it.

`measure.sh` runs the full suite (168 tests) of two debug trees of one commit
at once, each with `--parallel 4` under `flock -s /tmp/intellect-quiet.lock`:
`whole` adds the whole-run GPU lock, `per-test` does not. `sample.py` records
every 2 s how many tests each run has going, how many hold a GPU slot, and
whether the GPU lock is held exclusively. Each sitting started only with
`/tmp/intellect-quiet.wanted` absent and the GPU lock free, and each tree had
run the suite before, so CTest ordered its tests by recorded cost every time.
The measurement needs a machine where nothing else builds, tests or uses the
GPU while it runs; on a shared machine the quiet lock keeps out only timing
runs, not other test runs.

Machine: Intel Core i7-12700, RTX 3060 Ti 8 GB (driver 575), GCC 13.3,
clang 18, CMake 3.28, every `INTELLECT_REQUIRE_*` switch on. Each run passed
168 tests and skipped only `asm-windows` and `schedule.asm-windows`, except
where noted. Each sitting directory keeps the two CTest logs, the summary and
the samples; `python3 analyze.py rtx3060ti/*` prints the figures below.

## Results on the RTX 3060 Ti

| Sitting (`rtx3060ti/`) | First run done | Second run done | Both done | CTest test time per run |
| --- | --- | --- | --- | --- |
| `together-whole` | 571 s | 1142 s | 1143 s | 1611 s, 1605 s |
| `together-per-test` | 943 s | 1176 s | 1177 s | 1759 s, 1767 s |
| `staggered-whole` (second run starts at 300 s) | 602 s | 1208 s | 1209 s | 1646 s, 1634 s |

In these two sittings, started together, the two runs finished 34 s later in
all with per-test locks, and the first run at 943 s instead of 571 s: the
mean time to a finished run went from 857 s to 1060 s. Each sitting is one
sample; CTest's cost history, which sets the order it starts tests in, had
been updated by the sittings before it.

## Why

In `together-per-test` two tests held a GPU slot in every sample from 10 s
to 714 s, and again from 891 s to 897 s and 944 s to 956 s. A `GPU_EXCLUSIVE` test holds both slots and counts as one
holder; the seven of them took about 219 s of each run by CTest's clock
(`measure.log`: `schedule.search.cuda` 101 s, `example.cuda_bench` 57 s,
`cuda.tuning` 17 s, `execution.cuda` 17 s, `execution.source_capture_cuda`
16 s, `schedule.compile_search.cuda` 11 s, `example.cuda_tuning` 0.4 s), and
no other GPU test runs beside them. A run alone already runs its CPU-only tests beside its GPU
tests, so the second run's CPU-only tests had little to fill: the slots, not
the CPU, decided when the runs ended, and sharing them only changed the order
in which the work finished. The whole-run lock serves the runs first come,
first served, which finishes the first run as early as it can; sharing
finishes both late. The CTest test time per run also rose by about 150 s, as
8 tests at once contend for the CPU. These samples count slot holders; they
do not measure GPU or CPU utilization.

More slots do not help either, by what the one sitting with four machine
slots showed (`together-per-test-4-slots`: the patch with `SLOTS = 4`, a
`GPU_EXCLUSIVE` test taking all four). By CTest's clock, which leaves lock
waits out, `cuda.hardware` took 147 s against 75 s in `together-whole`,
`nerve.hardware` 55 s against 21 s and `cuda.residency` 26 s against 10 s,
and `example.bench_suite.cuda` failed with `CUDA_ERROR_OUT_OF_MEMORY` on the
8 GB card (`measure.log`). `tools.gpu_lock` and `tools.cmake_helpers` failed
there too, because they check the two-slot patch. Its wall times are not
comparable (below).

## Results on the RTX 5070

Run on 2026-11-23 from the Reproduce block below, on an AMD Ryzen 7 7800X3D
with an RTX 5070 12 GB (driver 595.99.02), GCC 15.2, clang 21, every
`INTELLECT_REQUIRE_*` switch on, trees built with `--parallel 16`, and nothing
else running. Both untimed runs passed 168 of 168. The first staggered
`per-test` sitting was stopped 17 minutes in by the runner's two-hour limit
and repeated straight afterwards; only the repeat is here. No sitting saw an
outside process hold the GPU lock exclusively.

| Sitting (`rtx5070/`) | First run done | Second run done | Both done | CTest test time per run |
| --- | --- | --- | --- | --- |
| `together-whole` | 735 s | 1473 s | 1475 s | 1976 s, 1980 s |
| `together-per-test` | 1471 s | 1471 s | 1472 s | 1992 s, 2017 s |
| `staggered-whole` (second run starts at 300 s) | 737 s | 1474 s | 1474 s | 1985 s, 1981 s |
| `staggered-per-test` (second run starts at 300 s) | 1211 s | 1471 s | 1471 s | 1988 s, 1984 s |

A run alone takes about 735 s here and two take about 1,472 s whichever lock
is used. Per-test locks finished the first run at 1471 s instead of 735 s when
the runs started together, so the mean time to a finished run went from
1104 s to 1471 s. Started 300 s apart, the later run finished 911 s after its
start instead of 1174 s, but the earlier one at 1471 s instead of 737 s: a
mean of 1191 s instead of 956 s. In the `per-test` sittings both runs had
tests going in 730 of 731 samples (together) and 452 of 730 (staggered), and
two tests held GPU slots in 470 and 475 samples, so the CPU-only tests did
overlap; the two-slot GPU chain still set the total, as on the RTX 3060 Ti.

## What these numbers do not show

- Two staggered `per-test` sittings (`staggered-per-test-contended-1` and
  `-2`) ran while another worktree's whole-run `flock /tmp/intellect-gpu.lock
  ctest` held the GPU: its build logged a 112-test run from 07:59 to 08:07,
  and the second sitting's samples show the GPU lock held exclusively in 269
  of 858 samples, while tests of both runs held their slots and waited.
  Their wall times measure that wait, not the change.
  `together-per-test-4-slots` and the first of them predate that column of
  `sample.py`; they spent long stretches with one slot held, as the contended
  one did, so their wall times are not comparable either.
- The samples before the last sitting counted, as a run's tests, also the
  tests of ctest processes that a test starts itself (12 at one point in
  `staggered-whole`); `sample.py` now matches each run's `--test-dir`. The slot
  counts were not affected: only the measured runs' tests hold slots.
- Each sitting is one sample on each GPU, and the RTX 5070 sittings ran on
  `97d27dd6` with the patch; the four-slot variant was not tried there.

## Reproduce

From a checkout of this commit, on a machine where nothing else runs:

```sh
R=$PWD/benchmarks/2026-11-22-gpu-lock-sharing
git worktree add ../lock-sharing 97d27dd6
cd ../lock-sharing
git apply "$R/per-test-lock.patch"
cmake -S . -B build/a <your configure switches> && cmake -S . -B build/b <the same>
cmake --build build/a --parallel 4 && cmake --build build/b --parallel 4
export INTELLECT_DAWN=<libwebgpu_dawn.so>
for t in a b; do flock -s /tmp/intellect-quiet.lock flock /tmp/intellect-gpu.lock \
  ctest --test-dir build/$t --parallel 4 --output-on-failure --no-tests=error > warm-$t.log || break; done
grep -l '^100% tests passed' warm-a.log warm-b.log   # go on only if it lists both
sh "$R/measure.sh" whole out/together-whole build/a build/b
sh "$R/measure.sh" per-test out/together-per-test build/a build/b
STAGGER=300 sh "$R/measure.sh" whole out/staggered-whole build/a build/b
STAGGER=300 sh "$R/measure.sh" per-test out/staggered-per-test build/a build/b
python3 "$R/analyze.py" out/*
```

The untimed runs fill the JIT, PTX and driver caches and CTest's cost data
for both trees. The sittings recorded here ran an earlier copy of these
scripts: their summaries say `before` for `whole` and `after` for `per-test`,
and their samples name the runs `debug` and `measure` (the two trees) where
`sample.py` now writes `A` and `B`.
