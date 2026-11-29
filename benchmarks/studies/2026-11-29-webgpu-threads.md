# WebGPU and threads: which Dawn calls need intellect's locks (card #215)

An audit of `main` (`08f8da14`) found two races by reading the code. In the
first, the device-lost callback, registered with
`WGPUCallbackMode_AllowSpontaneous`, writes `DeviceState::lost` while
`pop_scopes` and `read_back` read it. In the second, `~WebGpuKernel` and
`~ProgramExecutor` release Dawn objects without `DeviceState::mutex`. This
study tests both on `main` (`6d54631e`). It found neither. It found a third
race, with the same cause, that crashes the process: threads requesting
adapters at once. The fix serializes those requests, and the `webgpu.threads`
test checks both the fix and the Dawn behavior that rules out the first race.

Machine: anja, Ryzen 7 7800X3D, RTX 5070 (driver 595), Dawn
`v20261016.190333` (commit `67d4d6e6`) on Vulkan, clang 21. Dawn source
references are to that commit.

## The lost callback runs inside the call that notices the loss

`lost_thread.cpp` creates a device the way `device.cpp` does and forces
losses with `wgpuDeviceForceLoss`. A thread-local marker records which of the
program's calls was running when the callback fired:

```
threads: 1 before the device, 6 after
A. main thread forces the loss: callback on the calling thread 72860, during wgpuDeviceForceLoss
B. another thread forces the loss while the main thread waits on the GPU: callback on the calling thread 72873, during wgpuDeviceForceLoss on the other thread
C. 20 busy submissions with no forced loss: no callback
```

Dawn starts threads of its own, but the callback never runs on them. Dawn's
source agrees. `DeviceBase::HandleError` reaches `EventManager::SetFutureReady`,
which completes an `AllowSpontaneous` event at once, on the calling thread
(`src/dawn/native/EventManager.cpp:212`). The calls that can notice a loss are
`wgpuDeviceForceLoss`, a wait in `wgpuInstanceWaitAny`, a tick, and any call
that gets a device-lost error from the backend. Async pipeline workers store
their errors and complete only their own events. The Vulkan backend leaves
`SpontaneousQueueEvents`, Dawn's option to complete queue events from another
thread, off. Metal turns it on, but its command buffer completion handler only
marks the device disconnecting and leaves the loss to a later call that processes it
(`src/dawn/native/metal/QueueMTL.mm:289-302`); that is read, not run.

Every call intellect makes that can notice a loss holds the device's mutex:
submits, the waits in `pop_scopes`, `read_back` and `drain_uploads`, and
popping error scopes (see the inventory below). So `lost` is written and read
only under that mutex, and race 1 cannot happen. The callback must not lock
the mutex, because it runs inside calls that already hold it.
`webgpu.threads` forces a loss under the mutex. It fails if `lost` is not set
before `wgpuDeviceForceLoss` returns, or if the next run does not name the
loss, so a Dawn release that delivers a forced loss after the call returns
fails it. It does not check the callback's thread, or a loss the backend
detects.

## Releases lock what they reach

Dawn's `wgpu*Release` calls take no device lock, even on a device created
with `ImplicitDeviceSynchronization`, the feature that makes Dawn's API safe
across threads. `RefCounted::APIRelease` calls `Release()` directly
(`src/dawn/common/RefCounted.h:90`), and the generator declares `release`
without its auto-lock (`generator/dawn_json_generator.py:1510`). What a last
release reaches locks for itself:

- `FencedDeleter` keeps `MutexProtected<PendingDeletions>`.
- The Vulkan device's `MutexProtected<ResourceMemoryAllocator>` takes freed
  memory.
- Bind groups return to a `MutexProtected` slab allocator and a locked
  descriptor set allocator.
- Compute pipelines leave a `ContentLessObjectCache` that takes its own mutex.
- A buffer's state is an atomic.

`vulkan/BufferVk.cpp:761` calls a last-reference release thread-safe. The
exception is a buffer released while mapped, which unmaps it through
`HandleError`. intellect unmaps every readback buffer before `read_back`
returns.

`release_stress.cpp` compiles, runs and destroys kernels on two threads
while a third thread runs its own kernel. Run on `main`:

| Build | Runs | Kernels destroyed on other threads | Wrong results | TSan warnings |
|---|---|---|---|---|
| ThreadSanitizer, lavapipe, 5 s | 8679 | 2028 | 0 | 0 |
| Debug, RTX 5070, 20 s | 413167 | 756 | 0 | not instrumented |

The RTX 5070 run's library differs from `main` only in the adapter mutex
below. Race 2 does not happen, and no lock was added to the destructors.

## Adapter requests race

`webgpu_adapters()` and `webgpu_availability()` called
`wgpuInstanceRequestAdapter` with no lock. `device()` held only its own
mutex. Dawn's first adapter request on an instance connects its backend:
`InstanceBase::GetBackendConnection` writes `mBackends` and `mBackendsTried`
unlocked, and `vulkan::Backend::DiscoverPhysicalDevices` creates
`mVulkanInstances[icd]` the same way (`src/dawn/native/Instance.cpp:469`,
`src/dawn/native/vulkan/BackendVk.cpp:555`). `adapters_race.cpp` has threads
make those requests at once, straight through Dawn:

| Threads | Processes | Crashed (SIGSEGV) |
|---|---|---|
| 8 | 50 | 50 |
| 8, after one request on the main thread | 50 | 0 |
| 1 | 50 | 0 |

Only the instance's first request races. Through intellect's API,
`webgpu.threads` starts eight threads as a process's first WebGPU calls. Four
call `webgpu_adapters()` and four compile and run a kernel. Its first commit,
on `main`'s library, crashed 20 of 20 processes on the RTX 5070. Under
ThreadSanitizer on lavapipe, all 10 runs reported data races. 3 crashed in
`DiscoverPhysicalDevices` or `RefCounted::Release`, and in 7 a thread found
no adapter. The first report of one run:

```
WARNING: ThreadSanitizer: data race
  Write of size 8 at 0x721800009000 by thread T6:
    #0 operator delete(void*)
    #1 dawn::native::InstanceBase::GetBackendConnection(wgpu::BackendType) (libwebgpu_dawn.so+0x48505b)
    #2 webgpu_detail::(anonymous namespace)::request_adapters() src/backends/webgpu/device.cpp:198:23
    #3 webgpu_adapters() src/backends/webgpu/device.cpp:324:24
  Previous write of size 8 at 0x721800009000 by thread T8:
    #0 operator new(unsigned long)
    #1 dawn::native::vulkan::Connect(dawn::native::InstanceBase*) (libwebgpu_dawn.so+0x5116e0)
    #2 webgpu_detail::(anonymous namespace)::request_adapters() src/backends/webgpu/device.cpp:198:23
    #3 webgpu_adapters() src/backends/webgpu/device.cpp:324:24
```

TSan sees inside the uninstrumented Dawn here because it intercepts Dawn's
calls to `operator new`, `operator delete` and `memcpy`. With one mutex held
by every adapter request and device creation (`db5da9b1`):

| Run | Result |
|---|---|
| `webgpu.threads`, RTX 5070, 20 processes | 20 pass |
| `webgpu.threads` under TSan on lavapipe, forced loss included, 10 processes | 10 pass, 0 TSan warnings |
| `release_stress.cpp` under TSan on lavapipe, 20 s | 39131 runs beside 8422 kernels destroyed, 0 wrong results, 0 TSan warnings |

## Running ThreadSanitizer

The `sanitize` preset is ASan and UBSan. TSan is a tree of its own:

```sh
cmake -S . -B build/tsan -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=ON \
    -DCMAKE_C_COMPILER=clang-21 -DCMAKE_CXX_COMPILER=clang++-21 \
    "-DCMAKE_C_FLAGS=-fsanitize=thread -fno-omit-frame-pointer" \
    "-DCMAKE_CXX_FLAGS=-fsanitize=thread -fno-omit-frame-pointer" \
    -DCMAKE_EXE_LINKER_FLAGS=-fsanitize=thread -DCMAKE_SHARED_LINKER_FLAGS=-fsanitize=thread \
    -DINTELLECT_ENABLE_CUDA=OFF -DINTELLECT_REQUIRE_WEBGPU_TESTS=ON
cmake --build build/tsan --parallel 8 --target intellect_webgpu_thread_tests
INTELLECT_DAWN=.../libwebgpu_dawn.so VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json \
    build/tsan/tests/webgpu/intellect_webgpu_thread_tests --require
```

On the RTX 5070, TSan crashes in its own runtime, on a thread that NVIDIA's
Vulkan driver starts. It crashes even the single-threaded `webgpu.hardware`
(`SEGV on unknown address 0x000000001048`, "nested bug in the same thread").
`VK_DRIVER_FILES` points Dawn's Vulkan backend at Mesa's lavapipe instead.
The calls intellect makes are the same, and the adapter is
`llvmpipe (LLVM 21.1.8, 256 bits)`. The build has no CMake preset or CI job.
It needs lavapipe beside the GPU driver and a TSan build of the library, and
`webgpu.threads` catches the adapter race without TSan.

## Every Dawn call in `src/backends/webgpu/`

| Where | Dawn calls | Held |
|---|---|---|
| `device.cpp` `load()` | `CreateInstance` | a function-local static, initialized once |
| `request_adapter()`, from `device()`, `webgpu_adapters()` and `webgpu_availability()` | `InstanceRequestAdapter`, `InstanceWaitAny`, `AdapterGetInfo`, `AdapterInfoFreeMembers`, `AdapterGetLimits`, `AdapterRelease` | `adapter_mutex`. Before the fix, `device()`'s own mutex, or none from the other two |
| `device()` | `AdapterGetLimits`, `AdapterRequestDevice`, `InstanceWaitAny`, `DeviceGetQueue` | `adapter_mutex`; no other thread has the device yet |
| device-lost callback | none; it sets `DeviceState::lost` | the lock of the call that noticed the loss |
| `push_scopes`, `pop_scopes` (through `scoped`) | `DevicePushErrorScope`, `DevicePopErrorScope`, `InstanceWaitAny` | the device's mutex; `scoped` takes its lock as a parameter |
| `dispatch.cpp` `create_buffer` | `DeviceCreateBuffer` | the device's mutex (compiles and `download`) |
| `write_buffer`, `drain_uploads` | `QueueWriteBuffer`, `QueueSubmit`, `QueueOnSubmittedWorkDone`, `InstanceWaitAny` | the device's mutex |
| `create_dispatch` | `DeviceCreateBindGroupLayout`, `DeviceCreatePipelineLayout`, `DeviceCreateShaderModule`, `DeviceCreateComputePipeline`, `DeviceCreateBindGroup`, and the releases of the layouts and module | the device's mutex |
| `encode` | `ComputePassEncoderSetPipeline`, `ComputePassEncoderSetBindGroup`, `ComputePassEncoderDispatchWorkgroups` | the device's mutex |
| `read_back` | `BufferMapAsync`, `InstanceWaitAny`, `BufferGetConstMappedRange`, `BufferUnmap` | the device's mutex, held by `run_into` and `download` for the whole call |
| `jit.cpp` compile and `run_into`; `program.cpp` constructor, `upload_inputs`, `download`, `run`, `commit` | the calls above, plus `DeviceCreateCommandEncoder`, `CommandEncoderBeginComputePass`, `ComputePassEncoderEnd`, `CommandEncoderCopyBufferToBuffer`, `CommandEncoderFinish`, `QueueSubmit`, and the releases of encoders, passes and command buffers | the device's mutex |
| `~WebGpuKernel`, `~ProgramExecutor`, their move assignments, and a compile that throws | `BufferRelease` (readback buffers included), `BindGroupRelease`, `ComputePipelineRelease` | none, which is safe as shown above |
| `DeviceState`'s device and queue | `DeviceRelease`, `QueueRelease` | never called: the device map is never freed |
| `export.cpp` | none; it uses only `lay_out` | |

Tensors own no Dawn buffers. A resident function's state lives in its
`ProgramExecutor`'s buffers.

## Files

The probes and raw captures are on the
[`bench/2026-11-29-webgpu-threads`](https://github.com/KrispWaffle/intellect/tree/bench/2026-11-29-webgpu-threads)
branch:

| File | What |
|---|---|
| `lost_thread.cpp` | which thread runs the lost callback, and inside which call |
| `adapters_race.cpp` | threads making an instance's first adapter requests at once |
| `release_stress.cpp` | releases on two threads beside a third thread's runs |
| `run.sh` | builds the probes and reruns every table above, under the locks |
| `tsan-before.txt`, `after.txt` | the TSan run on `main`'s library, and `run.sh` on the fix |
