# intellect

A small tensor compiler in C++20. Build tensor expressions, run them as native
code, on CUDA or on WebGPU, and differentiate them for training. You can also
generate C, LLVM IR, x86-64 assembly, CUDA, or WGSL source without executing it.

**[Get started](getting-started.md)** by running a kernel with the CLI, then
using intellect in a C++ project, or jump to the [API reference](api.md).

## Start here

| I want to… | Read |
| --- | --- |
| Run a first kernel and add intellect to a C++ project | [Quickstart](getting-started.md) |
| Build the repository and choose a toolchain | [Building](building.md) |
| Try the compiler from a terminal | [Command line](cli.md) |
| Check supported operations and shape rules | [Operations and numerical behavior](operations.md) |

## Use intellect

- **[Execution](api.md#execution):** compile once, rebind inputs, reuse output
  storage, and select a device or backend.
- **[Function JIT](api.md#function-jit):** trace a function and reuse its
  compiled program for later calls with the same input shapes.
- **[Gradients and training](api.md#gradients-and-training):** differentiate
  expressions, collect parameters in modules, update them with optimizers, and
  save checkpoints PyTorch can load.
- **[Resident training](resident-training.md):** compile a shared training
  program and keep parameters and optimizer state on the device.
- **[Source generation](api.md#source-generation):** emit code and inspect its
  argument bindings without a runtime compiler or GPU.
- **[CUDA execution](cuda.md):** set up the optional runtime, manage device
  buffers, and use CUDA graph replay.
- **[WebGPU execution](webgpu.md):** load Dawn, run kernels on a GPU through
  WebGPU, and export them to run in a browser.

## Inspect and measure

- **[Visualizing compilation](viz.md):** explore tensor graphs, compiler
  rewrites, stage plans, generated source, and profiler events.
- **[Performance schedules](performance.md):** understand scheduling modes,
  fusion, tiling, and the numerical guarantees of each choice.
- **[Benchmarks](benchmarks.md):** reproduce JIT and ahead-of-time
  comparisons, and run the finite CPU and CUDA schedule benchmarks.
- **[Kernel analysis](kernel-analysis.md):** inspect transformer workloads,
  scratch storage, and CPU or CUDA timings.

## Contribute

[Testing](testing.md) covers the suite layout, focused checks, and adding a test.
[Working on the docs](documentation.md) explains how to preview, build, and
publish this site with Zensical.

## Scope and defaults

Inputs are contiguous float32 arrays, or f16, bf16, u8, u4, e2m1, e4m3 or e8m0
arrays that kernels widen to float32 as they load them, with shapes fixed when
you construct the graph. Dynamic shapes, arbitrary strides, and multi-output kernels are not
supported. CPU execution, the C backend, and `ScheduleMode::Default` are the
defaults. CUDA and WebGPU execution are explicit. CUDA needs an enabled
runtime, and WebGPU needs a Dawn library. CUDA and WGSL source generation work
without a toolkit, Dawn, or GPU.

Read [operations and numerical behavior](operations.md) for how operations
round and handle NaN, signed zero, and empty tensors.
