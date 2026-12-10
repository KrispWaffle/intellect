# Nerve: NVIDIA without calling the CUDA driver library

`Device::nerve()` runs the CUDA source intellect generates on an NVIDIA GPU, as
`Device::cuda()` does, but drives the GPU itself. NVRTC still compiles the
kernels. Everything after that is intellect's own code talking to NVIDIA's
Linux kernel module: allocating GPU memory, loading the compiled code, writing
launch descriptors and telling the GPU to start. Nerve never calls the CUDA
driver library (`libcuda`).

Use it for kernels and training steps of many small stages run again and again
on buffers that stay on the device. A run is one write to the GPU's doorbell
register however many stages the kernel or [program](#run-a-program) has, with
no system call, and each stage starts the next one on the GPU.

!!! warning "Verified on two configurations"

    The kernel module's interface changes between driver branches, and the
    launch descriptor and the parameters compiled code reads change between GPU
    generations. Nerve runs only where it was verified: driver branches 575 and
    595, on Ampere (RTX 30 series) and Blackwell (RTX 50 series) GPUs. It was
    run on an RTX 3060 Ti with driver 575 and an RTX 5070 with driver 595; it
    checks the branch and the generation separately. Anywhere else
    `nerve_availability()` says why not, and nothing falls back to another
    device. It reports a missing prerequisite; a kernel module that fails in any
    other way throws.

## Requirements

- Linux on x86-64 with NVIDIA's kernel module loaded (open or proprietary
  flavor), driver branch 575 or 595. The process needs to open
  `/dev/nvidiactl`, `/dev/nvidia-uvm` and `/dev/nvidiaN`, as any CUDA program
  does.
- An RTX 30 series (Ampere) or RTX 50 series (Blackwell) GPU. Nerve tells the
  generation from the classes the GPU lists. RTX 40 series (Ada) GPUs would
  take Ampere's code path, but Nerve has not been run on one and reports them
  as unverified.
- A build with CUDA support: Nerve is built whenever
  [`INTELLECT_ENABLE_CUDA`](building.md#optional-cuda) resolves to on for
  Linux x86-64, and compiles with the same toolkit's NVRTC. CMake prints
  `Nerve support: ON`. The CUDA backend is in the same library, so a program
  still loads `libcuda` when it starts, even one that only uses Nerve.

```cpp
#include "intellect.hpp"
#include <iostream>

int main() {
    const NerveAvailability nerve = nerve_availability();
    std::cout << (nerve.available ? "Nerve runs on " : "Nerve is unavailable: ") << nerve.reason << '\n';
}
```

Device ordinals follow the kernel module's card order, the order of the
`/dev/nvidiaN` nodes. That can differ from CUDA's ordinals on a machine with
several GPUs.

## Run a kernel

```cpp
#include "intellect.hpp"
#include <iostream>

int main() {
    auto x = tensor({3}, {1, 2, 3});
    auto kernel = Kernel::compile(x * tensor(2.0f) + tensor(1.0f), Device::nerve());
    for (float value : kernel.run()) std::cout << value << ' ';
    std::cout << '\n';
}
```

`Kernel` works as on every device: `bind_input`, `reset_inputs`, `run` and
`run_into`. Each `run` uploads the inputs that changed since the last one,
runs every stage, and downloads the output. `kernel.nerve()` returns the
`NerveKernel` underneath, `NerveKernel::compile` takes a `GeneratedKernel`
whose backend is CUDA, and `NerveKernel::compile_source` takes
[CUDA source you wrote](#run-a-hand-written-kernel).

A tensor input counts as changed when its `version` moved, which every
`values()` call that hands out writable storage does. As on WebGPU, a write
through a span kept from an earlier `values()` call goes unseen, as on CUDA. A borrowed
span bound with `bind_input` is uploaded on every run.

The source is the CUDA backend's, compiled with the same NVRTC options, so Nerve
and CUDA run the same arithmetic. `nerve.hardware` checks that they return the
same bits on its large graphs. A graph with
[hand-written operations](cuda.md#hand-written-operations) runs too, kernels,
programs and gradients alike, since their source is part of the module.

A [narrow input](operations.md#narrow-inputs) runs as on
[CUDA](cuda.md#narrow-inputs): the run uploads its bytes and
every load widens them. Such a tensor is immutable and its `version` stays 0,
so it uploads once per binding. `bind_input` takes a Tensor of its storage
type, not a float span, and `run_device` refuses the kernel, because device
buffers hold float32.

## Keep buffers on the device

An `NerveContext` is one client of the kernel module: a GPU address space, two
channels and the memory allocated through it. Kernels that exchange buffers
must share one, passed as `CompileOptions::nerve.context`. Without one, each
compile creates its own.

```cpp
#include "intellect.hpp"
#include <iostream>
#include <stdexcept>

static size_t argument(const Kernel &kernel, const std::shared_ptr<Tensor> &input) {
    for (const auto &b : kernel.generated().bindings)
        if (b.input == input) return b.argument_index;
    throw std::runtime_error("the kernel does not read that tensor");
}

int main() {
    auto context = NerveContext::create();
    CompileOptions options{Device::nerve()};
    options.nerve.context = context;

    auto x = tensor({2}, {0, 0}), y = tensor({2}, {0, 0});
    auto first = Kernel::compile(x * tensor(2.0f) + tensor(1.0f), options);
    auto second = Kernel::compile(y * y, options);

    auto input = context.allocate({2}), middle = context.allocate({2}), output = context.allocate({2});
    input.upload(std::vector<float>{1, 2});
    NerveDeviceInput first_inputs[] = {{argument(first, x), &input}};
    NerveDeviceInput second_inputs[] = {{argument(second, y), &middle}};
    for (int i = 0; i < 2; ++i) {
        first.nerve().run_device(first_inputs, middle);
        second.nerve().run_device(second_inputs, output);
    }
    std::vector<float> values(2);
    output.download(values);
    std::cout << values[0] << ' ' << values[1] << '\n'; // 9 25
}
```

`NerveDeviceBuffer` and `run_device` follow the
[CUDA backend's contract](cuda.md#device-buffers):

- A nonempty buffer starts uninitialized; `upload` or `run_device`
  initializes it. Downloading an uninitialized buffer throws `std::logic_error`.
- Pass exactly one `NerveDeviceInput` per Input binding, identified by
  `BufferBinding::argument_index`. Every buffer must come from the kernel's
  context and match its binding's shape. Inputs must be initialized, and the
  output must not be an input.
- `run_device` never reads host tensors or `bind_input` replacements.
- Unlike the CUDA backend's, `run_device` returns once its launches are
  queued, as a launch on a CUDA stream does. The GPU runs queued launches one
  after another, in the order they were queued. `upload` and `download` of a
  nonempty buffer, `run`, a program call, freeing a buffer or kernel, and a
  `run_device` that changes a kernel's buffers first wait for every queued
  launch, as a synchronous copy does on a CUDA stream. A context is one queue
  in order: a download of a buffer no queued launch touches still waits for
  them, 306 µs behind 16 queued launches where it could take 3.1 µs on the
  RTX 3060 Ti, since the copy engine runs beside queued launches. Overlapping
  them would take a second queue in the API
  ([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-26-nerve-leftovers.md)).
  Operations on one context serialize.

## Run a hand-written kernel

`NerveKernel::compile_source` takes the same `CudaSourceKernel` as
[`CudaJitKernel::compile_source`](cuda.md#hand-written-kernels) and runs it on
Nerve:

```cpp
#include "intellect.hpp"
#include <iostream>

int main() {
    const char *source = R"(
extern "C" __global__ void scaled_add(const float *x, const float *y, float *out) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 4) out[i] = 2.0f * x[i] + y[i];
})";
    auto context = NerveContext::create();
    NerveOptions options;
    options.context = context;
    auto kernel = NerveKernel::compile_source(
        {.source = source, .entry = "scaled_add", .inputs = {{4}, {4}}, .output = {4},
         .grid = 1, .block = 4},
        options);
    auto x = context.allocate({4}), y = context.allocate({4}), out = context.allocate({4});
    x.upload(std::vector<float>{1, 2, 3, 4});
    y.upload(std::vector<float>{10, 20, 30, 40});
    NerveDeviceInput inputs[] = {{0, &x}, {1, &y}};
    kernel.run_device(inputs, out);
    std::vector<float> values(4);
    out.download(values);
    for (float v : values) std::cout << v << ' '; // 12 24 36 48
    std::cout << '\n';
}
```

The description is checked as on CUDA, with the same messages under `nerve:`,
and NVRTC compiles the source with the same appended parameter check. The inputs
have no host tensor, so `run()` throws `std::invalid_argument` until you
`bind_input` each one. An entry missing from the compiled code throws
`std::invalid_argument`, as on CUDA, and so does a block larger than the
entry's `__launch_bounds__`.

## Run a program

Training steps and `jit()` functions run on Nerve as one program:
`nn::compile_resident`, `Optimizer::compile`, and `jit()` functions with or
without `FunctionOptions::resident`. Every stage of the program is a kernel
of its own, and the last launch descriptor of each stage names the first of the
next. A call is then one doorbell write and one wait however many stages it
has, as a single kernel's run is.

```cpp
#include "intellect.hpp"
#include <iostream>

int main() {
    auto w = tensor({3}, {1, 2, 3});
    nn::Adam adam({w}, 0.1f);
    CompileOptions options{Device::nerve()};
    options.nerve.context = NerveContext::create();
    auto step = nn::compile_resident(adam, sum(w * w), options);
    for (int i = 0; i < 3; ++i) std::cout << step() << ' ';
    step.download_state();
    std::cout << '\n' << w->values()[0] << '\n';
}
```

- Each value of the program has its own GPU buffer, except that values the
  program no longer needs share buffers, as on CUDA. A resident program
  keeps two buffers per state tensor and swaps them after each call, or one
  buffer for a state it is asked to
  [update in place](api.md#states-updated-in-place). A program with swapped
  state builds each stage's launch descriptors and constant buffers twice when
  it compiles, once with each buffer of every pair, and alternates between the
  two chains, so a swap rewrites nothing and the GPU keeps its caches. A
  program without swapped state builds one chain.
- A call uploads its inputs, and a captured tensor only when its `version`
  moved since its last upload, then downloads its outputs. An input or output
  of up to 4 KiB, such as a learning rate, Adam's correction scalars or a loss,
  needs no transfer: the host writes the input into GPU memory itself, and the
  GPU writes the output into pinned host memory, which the host reads once the
  call has finished. A value that is both, such as an input a function returns
  unchanged, lives in pinned host memory. A larger value goes through the copy
  engine, a submission and a wait of its own (3.3 µs for 4 bytes on the RTX
  3060 Ti). A training step whose changed inputs and outputs all fit in 4 KiB,
  such as one whose batch stays the same, is then one compute submission and
  nothing else. State a resident program swaps stays in GPU
  memory at any size.
- A call returns once its launches finish. A step reads its loss and a
  function its outputs right after, so a call that returned once queued
  would only wait in that read instead: an Adam step took 108.9 µs that way
  and 109.1 µs as it is on the RTX 3060 Ti
  ([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-26-nerve-leftovers.md)).
  A resident function that only updates its state reads nothing, and its
  call's own wait is what reports a GPU error before the call commits the
  new state.
- A GPU error names the stage that faulted, counted across the whole program,
  and the page and access, as [for a kernel](#errors).
- `cuda_timings()` and `cuda_graphs()` throw on Nerve, as they do on the CPU.
  `nerve_timings()` returns the program's [stage times](#time-each-stage).
- `nerve.compile_cache_directory` reaches every stage, so a second compile of
  the same program in any process makes no NVRTC call.

## Time each stage

Set `CompileOptions::nerve.stage_timing`, or `NerveOptions::stage_timing`, to
have each launch write a GPU timestamp as it finishes. `timings().stage_ms`
then holds one GPU time per launch of the last run, in launch order, as with
[CUDA's stage timing](cuda.md#per-stage-timing):

```cpp
CompileOptions options{Device::nerve()};
options.nerve.stage_timing = true;
auto kernel = Kernel::compile(nn::log_softmax(x), options);
kernel.run();
kernel.nerve().timings().stage_ms; // one GPU time per launch, in launch order
```

- Each entry runs from the end of the previous launch to the end of its own.
  The first runs from the run's start, which the channel records just before
  the first launch.
- A timed run waits for its launches: `run_device` returns once they finish,
  not once they are queued. Untimed runs queued before it finish first.
- Without the option, a run sends no extra command and its launch descriptors
  write no timestamps.
- A timed run's final write waits for the GPU to go idle, which an untimed
  run's does not need to, so its timestamps have landed by then. Every timed
  run checks that each one did and throws `std::runtime_error` naming the
  stage whose timestamp did not.
- The RTX 3060 Ti records the end of a launch to 1.024 µs and the run's start
  to 32 ns, so a stage time is good to about a microsecond. A launch that ends
  within that microsecond of the timestamp before it reads 0.
- In five kernels measured on the RTX 3060 Ti, each stage read 1.1 to 2.1 µs less
  than the CUDA backend's stage time for the same kernel. A CUDA stage runs
  from one event to the next, which can include the host submitting the
  launch, while a Nerve launch starts the next one on the GPU. The
  [measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-19-nerve-stage-timing.md)
  list both per stage.
- The run's start is stamped before the GPU switches to this context. When
  another context ran on the GPU since the last run, such as a CUDA context
  in the same process, the first launch's time includes that switch: about
  80 µs on the RTX 3060 Ti.
- A GPU error names the same stage with stage timing on. A run that throws,
  and a run without launches, leave `stage_ms` empty.
- A program times every launch of every stage. `nerve_timings()` on a `jit()`
  function, given its input shapes, or on a `ResidentTrainStep` returns one
  entry per launch of the whole program, in order. Each stage's first launch
  runs from the end of the previous stage's last launch. `nerve_timings()`
  throws `std::logic_error` on another device, as `cuda_timings()` does on
  Nerve. It reports the program's last run: a call rejected before the
  program runs, such as one with the wrong number of outputs, leaves it as it
  was, as with `cuda_timings()`.

## How fast it runs

Measured with nothing else running on the machine, in µs per call, the median
of three passes of the [benchmark](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-nerve-launches-and-step.md)
that runs the same kernels each way, on the two verified configurations.

RTX 3060 Ti (Ampere), driver 575:

| | Nerve | libcuda graph | CUDA backend | CUDA backend, graphs |
|---|---:|---:|---:|---:|
| One launch, queued | 1.63 | 1.63 | | |
| One launch, waited for | 4.04 | 4.12 | 7.40 | 7.13 |
| 64 dependent launches of an add-one kernel | 56.59 | 57.06 | 106.40 | 62.36 |
| 64 dependent launches of a mean kernel | 131.81 | 134.05 | 197.34 | 153.61 |
| A resident Adam step of a 784-128-10 MLP, batch 64 | 109.09 | | 131.95 | 115.79 |

RTX 5070 (Blackwell), driver 595:

| | Nerve | libcuda graph | CUDA backend | CUDA backend, graphs |
|---|---:|---:|---:|---:|
| One launch, queued | 2.05 | 2.05 | | |
| One launch, waited for | 5.12 | 4.47 | 7.23 | 6.54 |
| 64 dependent launches of an add-one kernel | 44.03 | 42.89 | 94.11 | 48.15 |
| 64 dependent launches of a mean kernel | 96.00 | 94.93 | 113.16 | 103.61 |
| A resident Adam step of a 784-128-10 MLP, batch 64 | 53.27 | | 65.09 | 61.26 |

The Nerve column comes from the [runs that changed how a run
completes](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-26-nerve-leftovers.md) (two passes each), the other columns from the
[constant prefetch run](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-24-nerve-shared-memory-launches.md);
both run that benchmark's program and rounds on each GPU.

- A Nerve run returns once its launches are queued; "waited for" adds a wait
  until they finish, which is what the CUDA backend's `run_device` always
  does. The libcuda column is `cuGraphLaunch` of the same cubin, then
  `cuStreamSynchronize`.
- **One launch.** On the RTX 3060 Ti Nerve waits for a launch as fast as a
  libcuda graph does (4.04 against 4.06 µs in the same processes). On the RTX
  5070 it trails by about 0.7 µs (5.12 against 4.43): there a run ends with
  the channel's acquire of the finished-stages word, which makes a run whose
  kernel faulted [report its own error](#what-a-run-does), and the acquire
  costs a run 0.7 to 0.9 µs on that GPU against a wait for idle. Acquiring
  once, at the wait, for every launch queued since, instead of in every
  submission, might recover that.
- **Chained launches.** Nerve chains its launches on the GPU as a libcuda
  graph does, with the same [barriers](#what-a-run-does) and the same
  prefetch of the next launch's constants. On the RTX 3060 Ti 64 add-one
  launches take 0.9% less time than a libcuda graph and 64 mean launches 1.7%
  less. On the RTX 5070 both trail it by about 1 µs, the acquire's cost. There
  the add-one chain also takes task chasing, which libcuda's links enable
  there and Ampere's descriptors have no field for; a link costs 0.076 µs
  more without it.
- **The training step.** Nerve is the fastest on both GPUs: in the same
  processes a step takes 5% less time than with the CUDA backend's graphs on
  the RTX 3060 Ti (109.09 against 114.88 µs) and 11% less on the RTX 5070
  (53.27 against 59.73 µs), and 17% less than with its direct launches on
  both. Its program's `run()`, the call that queues the stages and waits for
  them, takes 107.7 against a CUDA graph's 105.0 µs on the RTX 3060 Ti, and
  51.9 against 50.3 µs on the RTX 5070. Most of Nerve's lead is the host's part of a step,
  its uploads, the loss's download and checks, because a step makes no
  copy-engine transfer: 8.8 µs with CUDA graphs and 0.5 µs on Nerve on the RTX
  3060 Ti, and 8.4 and 0.5 µs on the RTX 5070. The
  [transfers](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-nerve-step-transfers.md) a step no longer makes
  saved 6.1 µs on each GPU.
- Every path computes the same results bit for bit, the step's losses
  included.
- **A language model.** SmolLM2-135M-Instruct's real bf16 checkpoint decodes
  454 tokens a second on Nerve against 397 on the CUDA backend on the RTX 3060
  Ti, and 678 against 636 on the RTX 5070, through its cached decode step, with
  the same logits bit for bit
  ([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-26-smollm2-135m-nerve.md)).

Before Nerve prefetched the next stage's constants, the same cubin's 64 mean
launches took 147.7 µs on Nerve against 133.4 µs in a libcuda graph on the RTX
3060 Ti and 105.4 against 94.6 µs on the RTX 5070, and a step 118.7 µs against
CUDA graphs' 115.6 µs on the RTX 3060 Ti. Once a chain's
distinct kernels held more than about 100 KiB of code, each launch started
about 0.2 µs later than in the graph, and its first instructions waited about
117 cycles more; 64 launches of one function, or 32 of a 3 KiB kernel, tied the
graph. libcuda's graph links bind the next launch's constant buffer 0 as
constant buffer 5 and prefetch it, on Ampere and on Blackwell, and Nerve now
does the same
([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-24-nerve-shared-memory-launches.md)).
On Blackwell, Nerve also asks for the shared memory sm_120 code uses, as
libcuda does, instead of counting the driver's reservation twice; that changed
no timing
([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-nerve-blackwell-shared.md)).

## Cache compiled code

`CompileOptions::nerve.compile_cache_directory`, or
`NerveOptions::compile_cache_directory`, names a directory that keeps the
device code NVRTC builds, for later compiles of the same kernel by any process.
Empty, the default, turns the cache off. A hit skips NVRTC; loading the code
and writing launch descriptors still happen on every compile.

A record's key covers the complete source, the NVRTC options including the
target (`sm_86` or `sm_120`), the NVRTC version, and the build fingerprint of
the CUDA backend's [PTX cache](benchmarks.md#ptx-cache). GPUs of
different generations, and the CUDA backend, can share one directory without
reading each other's records. Records use the
[module cache](api.md#module-cache) format: a damaged record compiles again,
and a directory that cannot be used never fails a compile.

## What a run does

Compiling does the work once, so a run has little left to do.

```mermaid
flowchart LR
    subgraph compile["compile, once"]
        direction TB
        c1["NVRTC: CUDA source to device code"] --> c2["Load the code into GPU memory"]
        c2 --> c3["One launch descriptor per stage,<br>each naming the next"]
    end
    subgraph run["every run"]
        direction TB
        r1["Write changed buffer addresses"] --> r2["Queue one entry, write the doorbell"]
        r2 --> r3["GPU runs stage after stage"]
        r3 --> r4["Channel writes the run's number in host memory"]
    end
    compile --> run
```

- **Code.** NVRTC emits device code directly for the GPU's generation
  (`--gpu-architecture=sm_86` on Ampere, `sm_120` on Blackwell).
  The backend lays out its sections in GPU memory and fills in the addresses
  the code holds of its own tables and global variables.
- **Launch descriptors.** Each stage gets a descriptor: the code's address,
  grid and block sizes, register and shared-memory needs, and the address of
  its constant buffer, which holds the driver's parameters (block and grid
  sizes, where shared and stack memory are) and then the buffer pointers the
  stage takes as arguments. Each descriptor names the next as its dependent,
  so finishing one stage starts the following one without the host. A
  descriptor that starts another ends with a barrier that makes its writes
  visible to every SM, and the last with one that makes them visible to the
  host: the barriers libcuda puts on the launches of a CUDA graph
  ([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-22-nerve-chain-barrier.md)).
  On Blackwell the barrier between two stages also enables task chasing, as
  libcuda's does. A descriptor that starts another also binds that stage's
  constant buffer as its own constant buffer 5 and has the GPU fetch it while
  it runs, as libcuda's graph links do, so the next stage finds its
  parameters cached. Each
  descriptor also writes the number of stages finished to a word in GPU
  memory, which each run first sets to zero. The run waits for it to count
  every launch, and it names the stage that was running if the GPU reports an
  error.
- **Submission.** The host writes the run's few commands into one of 64
  slots, puts one entry in the channel's ring, advances the put index, reads
  it back and writes the doorbell. These are memory accesses, with no system
  call. The read returns once the GPU has taken the writes before it; a
  doorbell that arrives ahead of them is lost, which happens when another
  process is using the GPU. A 65th queued run waits for the oldest to finish.
- **Completion.** After its launches the channel waits until the
  finished-stages word counts all of them, as libcuda's channel waits for its
  kernel's release, then writes the run's sequence number to a word in host
  memory. That wait also holds back the next queued run, so runs never
  overlap; the last launch's barrier has made its writes visible to the host
  by then. The host waits for a run by polling the word until it reaches the
  run's number. A wait that outlasts about a millisecond starts yielding the
  CPU between polls.
- **A fault.** A launch that raised a warp error, such as a trap, makes neither
  its release nor its dependent launch, so the channel stops at that wait and
  the run that faulted reports its own error, once the kernel module resets
  the channel. Waiting instead for the GPU to go idle, as Nerve did before,
  passed such a launch on Blackwell, which counts it as finished: the run
  reported success and the error reached the next one about 17 ms later.
  Polling the word in GPU memory instead of a wait for idle takes about 0.6
  µs off a one-launch run on the RTX 3060 Ti and adds 0.7 to 0.9 µs on the
  RTX 5070
  ([measurements](https://github.com/KrispWaffle/intellect/blob/main/benchmarks/studies/2026-11-26-nerve-leftovers.md)).
- **Timestamps.** With [stage timing](#time-each-stage), each launch
  descriptor also writes the launch's number and then the GPU's nanosecond
  timer to pinned host memory as the launch finishes. A command before the
  first launch waits for the GPU to go idle and writes the run's start the same way. The host clears them
  before the run and reads them after the run's sequence number arrives.
- **Transfers.** `upload` and `download` of a device buffer, the inputs and
  output `run` moves, and a program's values over 4 KiB go through two 8 MiB
  buffers of pinned host memory and the GPU's copy engine, in pieces of up to
  8 MiB. Each piece is a submission on a channel of its own with two command
  slots, one per buffer, so the host copies a piece into or out of one buffer
  while the copy engine moves the other, and waits for a buffer's previous
  piece before reusing it. The copy engine runs the pieces in order. A
  program's download waits for the program once, then copies each value
  straight into the caller's span. A program's small inputs and outputs
  [skip the copy engine](#run-a-program).

`run_device` with the buffers of the previous call rewrites nothing. With
other buffers it waits for the queued runs, then rewrites their addresses in
every stage's constant buffer and asks the GPU to drop what it cached of them.

## Memory a context takes

| What | Size | Where |
|---|---|---|
| Kernel stacks | 162 MiB on an RTX 5070 for kernels with small frames; grows with the largest frame | GPU, allocated by the first compile |
| Transfer staging | 16 MiB, two buffers of 8 MiB | Host, pinned |
| Stage timestamps | 16 bytes per launch plus 16, rounded up to 4 KiB, for each kernel or program stage compiled with stage timing | Host, pinned |
| Control memory (rings, code, launch descriptors) | 2 MiB slabs, as needed | GPU, mapped into the process |
| Each device buffer and scratch buffer | Its size, rounded up to 4 KiB, or to 2 MiB from 8 MiB | GPU |
| Each program input of up to 4 KiB | Its size, rounded up to 64 bytes | GPU, in control memory |
| Each program output of up to 4 KiB | 4 KiB | Host, pinned |

The stack memory is sized for every thread the GPU can run at once, as
`libcuda` sizes it. `run` allocates the kernel's own input and output buffers
on first use, so a kernel only ever run through `run_device` holds just its
scratch buffers.

## Errors

| Failure | Effect |
|---|---|
| Validation, before submission | Throws `std::invalid_argument`. Buffers are unchanged. |
| NVRTC rejects the source, or the device code needs something the backend does not load | Throws `std::runtime_error`. The context stays usable. |
| The GPU reports an error while a kernel runs, such as a write to an unmapped address | Throws `std::runtime_error` naming the kernel, the stage and the error code and, when the GPU reports an access to an unmapped address, the 4 KiB page the access hit and whether it read or wrote it, and, when an SM raised the error, what it raised and where in the stage's code. The context is unusable from then on and says so; other contexts and other processes are unaffected. |

For example: `nerve: the GPU reported error 31 while running fault: a kernel
read or wrote an address nothing is mapped at; stage kernel_stage_1 faulted
writing the page at 0x7f0000000000; the context is now unusable`.

An error an SM raises, error 13, such as `__trap()`, a misaligned access, or
a shared or local access out of range, also names the warp error the SM
reports, the offset into the stage's code of the instruction that raised it,
the address that instruction accessed, when it accessed one, and how many SMs
reported an error: `nerve: the GPU reported error 13 while running fault: a
kernel raised a graphics engine exception; stage kernel_s0_l3 stopped on an
illegal instruction encoding (warp error 0x9) at offset 0x150 of its code, on
1 SM; the context is now unusable`.

- The offset is the one `cuobjdump -sass` prints for the stage's function in
  the cubin NVRTC builds from the kernel's source; 0x150 above is that
  kernel's `BPT.TRAP`. A trap accesses nothing, so it names no address.
- Nerve names the codes it saw RM's own kernel log name on the RTX 3060 Ti,
  which the RTX 5070 reports for the same kernels: 0x9, an illegal
  instruction encoding, which `__trap()` raises; 0xe, an out-of-range
  address, which a shared access past its allocation and a stack overflow
  raise; and 0xf, a misaligned address. Another code is reported as a number.
- The SM error state names no block or thread, and the first SM that reports
  an error is the one described. A misaligned access to an unmapped page
  raises an MMU fault, and on the RTX 3060 Ti in some runs also the warp
  error; the error names what was raised. The RTX 5070 has raised the MMU
  fault alone, error 31.
- Nerve reads it from the debugger object, with RM's count of the SMs, once
  the error has reached the host: 3 to 9 ms more on the RTX 3060 Ti.

A fault in a queued `run_device` is thrown by the next operation that waits
for it, such as a `download`. The error names the kernel and stage that
faulted, not the operation that waited or the runs queued after it.

The kernel module resets the faulting channel and logs the same code as an
`Xid` in the kernel log. The error reaches the waiting host within tens of
milliseconds. The page comes from a debugger object each context attaches to
its compute engine. The GPU's MMU records the page, not the address: a write
to `0x7f0000000124` names the page at `0x7f0000000000` on both GPUs.

## Limits

- Driver branches 575 and 595 and RTX 30 and RTX 50 series GPUs only.
- The [schedule search](performance.md#schedule-search) measures its trials
  through the CUDA driver library, so a compile for Nerve keeps its plan with
  the compile search on, and `search_schedule` rejects a Nerve device. Search
  on `Device::cuda` and compile the kernel it returns on Nerve.
- No equivalent of the CUDA backend's graphs.
  `CompileOptions::cuda` options are rejected on Nerve.
- One context runs one kernel or program at a time: queued runs follow each
  other and never overlap. A wait has no timeout: a kernel that never finishes holds its context,
  as it holds a CUDA stream.
- A context cannot be recovered after a GPU error. Create another.

## Maintaining the driver interface

`src/backends/nerve/abi.hpp` is the whole interface to the kernel module:
structure layouts, command numbers, bit fields and the two launch descriptor
formats, transcribed from NVIDIA's MIT-licensed
[open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules)
headers, with a `static_assert` on every structure's size. They were checked
at 595.99.02 and at 575.57.08, including the debugger's allocation and fault
list (`NV83DE_*`) and the fault access types in `dev_fault.h`, which are the
same at both. Two structures the backend uses changed between those branches:
the name query (`NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS`) and
`UVM_FREE_PARAMS`. `abi.hpp` has both layouts of each, and `device.cpp` picks
one by branch.

To support another driver branch, clone those headers at the new tag, compile
a program that includes them and prints the size, field offsets and value of
everything `abi.hpp` holds, and compare its output with the same program built
against a verified tag. Where a structure differs, add the new layout next to
the old. Then add the branch to `verified_branches` in `device.cpp` once
`nerve.hardware` passes on it.

`device.cpp` describes each GPU generation in `generations`: its compute,
channel, copy and doorbell classes, the shader model it reports, the NVRTC
target, the launch descriptor format, and where compiled code reads the
driver's parameters in constant buffer 0. Ada has an entry that is not marked
verified; set it once `nerve.hardware` passes on an RTX 40 series GPU. For a
generation with a new descriptor format or parameter layout:

- Compile a kernel that stores `blockDim` and `gridDim` for the new target with
  NVRTC (`nvrtcGetCUBIN`) and list the constant buffer 0 offsets it reads with
  `nvdisasm -c`. Compile the kernels `nerve.hardware` runs the same way to see
  every offset intellect's code reads.
- Find what libcuda writes there: compile `o[0] = blockDim.x`, patch the
  offset of the constant load in the cubin (`nvdisasm -c -hex` shows the
  encoding) to each word in turn, load the patched cubin with
  `cuModuleLoadData`, launch with distinctive grid and block sizes, and read
  the value back.
- NVRTC's output for a new target can differ in other ways the cubin reader
  must accept: code for sm_86 keeps 64 bit literals in a constant buffer of
  each kernel's own and uses REL relocations, while code for sm_120 does
  neither. A kernel with more than 544 pointer arguments lists them with
  another attribute, and for sm_86 places them at 0x1a80 instead of right
  after the driver's parameters. `nerve.unit` runs the reader on every
  verified generation's target.
