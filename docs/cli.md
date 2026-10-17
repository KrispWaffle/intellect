# Command line

`build/debug/intellect` prints the kernel for a built-in example by default.
Add `--run` to compile and execute it. With Visual Studio Debug builds, use
`build/debug/Debug/intellect.exe` instead.

```text
intellect [--example neuron|mul-add|matmul|reduction|broadcast] [--emit c|llvm|asm|cuda] [--name SYMBOL]
          [--output FILE] [--no-opt] [--abi native|sysv|windows] [--bindings]
          [--run [--compiler FILE] [--work-root DIR] [--device INDEX]]
```

The source goes to stdout, or to `--output FILE`. `--bindings` lists the
parameters on stderr. `--abi` only applies to `--emit asm`. The exit status is
0 on success, 1 for generation, compilation, execution or file errors, and 2
for invalid usage. `--run` prints output values instead of source and cannot be
combined with `--output`. `--compiler` and `--work-root` require `--run`.

```sh
build/debug/intellect --example matmul --run --work-root build/jit-work
# 22 28 49 64
build/debug/intellect --example reduction --run --work-root build/jit-work
# 6 15
build/debug/intellect --example broadcast --run --work-root build/jit-work
# 11 12 13 21 22 23
```

```console
$ build/debug/intellect --name forward_pass --bindings --output build/neuron.c
arg0 input x float32 shape=[3] bytes=12
arg1 input w float32 shape=[3] bytes=12
arg2 input b float32 shape=[3] bytes=12
arg3 output out float32 shape=[3] bytes=12
$ gcc -std=c11 tools/neuron_driver.c build/neuron.c -o build/neuron
$ build/neuron
0.85 0.3 -1.65
```

The same driver links against the native-ABI assembly
(`--emit asm --output build/neuron.s`, then
`gcc tools/neuron_driver.c build/neuron.s`) or, with clang, against
`--emit llvm` output.

## CUDA

```sh
intellect --emit cuda --example matmul --name forward --output build/forward.cu
intellect --emit cuda --example matmul --run --device 0
# 22 28 49 64
```

Source-only CUDA works even with `INTELLECT_ENABLE_CUDA=OFF`. Entries are named
`forward_stage_0`, `forward_stage_1`, and so on. Each receives the full binding
list; launch plans are available through the C++ API. `--run` uses
`CudaJitKernel`, NVRTC and the CUDA driver, not a shell compiler.
`--device` accepts a nonnegative device index and requires `--emit cuda --run`.
`--compiler` and `--work-root` are native-only and are rejected for CUDA.
An unavailable or disabled runtime is an execution error, not a source emission
error. See [CUDA setup](cuda.md).

[Back to the README](../README.md)
