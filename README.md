# Intellect benchmark results

[Run a benchmark](https://github.com/KrispWaffle/intellect/actions/workflows/benchmarks.yml) | [Instructions](https://github.com/KrispWaffle/intellect/blob/main/docs/benchmarks.md#manual-local-workflow)

Latest: [run 40025023016, attempt 1](https://github.com/KrispWaffle/intellect/actions/runs/40025023016) on `intellect-rtx3060ti`. [Full measurements](runs/40025023016-1/measurements.csv).

Summaries and measurements remain here. Raw samples and generated kernels are in each run's
Actions artifact for 90 days. Timing changes are informational; correctness failures fail the workflow.
Only successful runs are published. Failed runs remain visible in Actions.

## Run history

Showing the latest 50 runs. [Complete index](runs.json).

| Recorded UTC | Report | Branch | Source | Suite | Samples |
| --- | --- | --- | --- | --- | ---: |
| 2026-10-23T21:15:54+00:00 | [40025023016-1](runs/40025023016-1/summary.md) | main | [0e5681c9d3ad](https://github.com/KrispWaffle/intellect/commit/0e5681c9d3ad397d6e706bffe412a2ac895ec114) | representative | 15 |

---

## Local benchmarks

Correctness, capture integrity and plan checks passed for CPU and CUDA.

- CPU: `0e5681c9d3ad`, representative, 15 samples.
- CUDA: `0e5681c9d3ad`, representative, 15 samples.

CPU call time includes validation and scratch allocation. CUDA GPU time excludes transfers;
CUDA wall time includes transfers and allocation. Compile time is a separate single observation.
Timing changes are informational. Positive changes mean slower. Clocks and CPU affinity are not pinned.

No baseline selected. Use this workflow's run ID as a baseline for a later run.

### CPU longest calls

Showing up to 20 of 90 measurements. Full results are in `measurements.csv`.

| Case | Backend / schedule / mode | Metric | Current ms | Baseline ms | Change |
| --- | --- | --- | ---: | ---: | ---: |
| matmul-64x256x512 | c / scalar / call | call_ms | 6.462650 | - | measured |
| matmul-64x256x512 | llvm / scalar / call | call_ms | 4.097900 | - | measured |
| matmul-64x256x512 | c / block8 / call | call_ms | 4.091000 | - | measured |
| matmul-64x256x512 | c / block4 / call | call_ms | 3.843900 | - | measured |
| min-2048x512-axis0 | llvm / scalar / call | call_ms | 2.361950 | - | measured |
| min-2048x512-axis0 | c / scalar / call | call_ms | 2.355767 | - | measured |
| sum-2048x512-axis0 | c / scalar / call | call_ms | 2.162217 | - | measured |
| max-1024x1024-axis1 | llvm / scalar / call | call_ms | 2.036967 | - | measured |
| sum-2048x512-axis0 | llvm / scalar / call | call_ms | 1.860833 | - | measured |
| matmul-64x256x512 | llvm / block4 / call | call_ms | 1.036950 | - | measured |
| matmul-64x256x512 | llvm / block8 / call | call_ms | 1.030200 | - | measured |
| matmul-512x128x32 | c / scalar / call | call_ms | 0.830700 | - | measured |
| matmul-512x128x32 | c / block8 / call | call_ms | 0.818029 | - | measured |
| matmul-512x128x32 | c / block4 / call | call_ms | 0.802621 | - | measured |
| min-2048x512-axis0 | c / block4 / call | call_ms | 0.710983 | - | measured |
| min-2048x512-axis0 | llvm / block4 / call | call_ms | 0.666300 | - | measured |
| matmul-512x128x32 | llvm / scalar / call | call_ms | 0.592800 | - | measured |
| mean-1024x1024-axis1 | llvm / scalar / call | call_ms | 0.577928 | - | measured |
| sum-2048x512-axis0 | c / block4 / call | call_ms | 0.529450 | - | measured |
| max-1024x1024-axis1 | llvm / block4 / call | call_ms | 0.508033 | - | measured |

### CUDA longest calls

Showing up to 20 of 800 measurements. Full results are in `measurements.csv`.

| Case | Backend / schedule / mode | Metric | Current ms | Baseline ms | Change |
| --- | --- | --- | ---: | ---: | ---: |
| sum-1023x1025-all | cuda / staged32-reduction / allocate | wall_ms | 22.128800 | - | measured |
| sum-1023x1025-all | cuda / staged32-reduction / reuse | wall_ms | 21.703200 | - | measured |
| sum-1023x1025-all | cuda / staged32-reduction / reuse | gpu_ms | 20.924416 | - | measured |
| sum-1023x1025-all | cuda / staged32-reduction / allocate | gpu_ms | 20.923391 | - | measured |
| sum-1023x1025-all | cuda / scalar32-reduction / allocate | wall_ms | 15.221300 | - | measured |
| sum-1023x1025-all | cuda / baseline / allocate | wall_ms | 15.206300 | - | measured |
| sum-1023x1025-all | cuda / tile16 / allocate | wall_ms | 15.192800 | - | measured |
| sum-1023x1025-all | cuda / default / allocate | wall_ms | 15.192700 | - | measured |
| sum-1023x1025-all | cuda / default / reuse | wall_ms | 14.931700 | - | measured |
| sum-1023x1025-all | cuda / baseline / reuse | wall_ms | 14.846800 | - | measured |
| sum-1023x1025-all | cuda / tile16 / reuse | wall_ms | 14.833900 | - | measured |
| sum-1023x1025-all | cuda / scalar32-reduction / reuse | wall_ms | 14.829900 | - | measured |
| sum-1023x1025-all | cuda / baseline / reuse | gpu_ms | 14.035968 | - | measured |
| sum-1023x1025-all | cuda / scalar32-reduction / reuse | gpu_ms | 14.035968 | - | measured |
| sum-1023x1025-all | cuda / baseline / allocate | gpu_ms | 14.031872 | - | measured |
| sum-1023x1025-all | cuda / default / reuse | gpu_ms | 14.031872 | - | measured |
| sum-1023x1025-all | cuda / tile16 / reuse | gpu_ms | 14.030848 | - | measured |
| sum-1023x1025-all | cuda / scalar32-reduction / allocate | gpu_ms | 14.030816 | - | measured |
| sum-1023x1025-all | cuda / default / allocate | gpu_ms | 14.028800 | - | measured |
| sum-1023x1025-all | cuda / tile16 / allocate | gpu_ms | 14.028800 | - | measured |

