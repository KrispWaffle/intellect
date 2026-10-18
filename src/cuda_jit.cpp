#include "cuda_jit.hpp"
#include "cuda_access.hpp"
#include "cuda_runtime_internal.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <variant>

#if INTELLECT_ENABLE_CUDA
#include <nvrtc.h>
#endif

namespace {
[[noreturn]] void reject(const std::string &s) {
  throw std::invalid_argument("cuda jit: " + s);
}
[[noreturn]] void fail(const std::string &s) {
  throw std::runtime_error("cuda jit: " + s);
}
const float *storage(const BufferBinding &b,
                     const std::shared_ptr<const Tensor> &t) {
  if (!t || !std::holds_alternative<float *>(t->data))
    reject("input must have array storage");
  if (t->shape != b.shape || t->numel < 0 ||
      static_cast<size_t>(t->numel) != b.numel ||
      t->strides != contiguous_strides(b.shape))
    reject("input shape, numel or contiguous strides changed");
  auto p = std::get<float *>(t->data);
  if (!p && b.numel)
    reject("input has no storage");
  return p;
}
const BufferBinding &input_binding(const std::vector<BufferBinding> &bindings, size_t i) {
  if (i >= bindings.size() || bindings[i].role != BufferRole::Input)
    reject("argument is not an input binding");
  return bindings[i];
}
bool overlaps(const void *a, size_t an, const void *b, size_t bn) {
  if (!an || !bn) return false;
  auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
  return x <= y ? y - x < an : x - y < bn;
}
#if INTELLECT_ENABLE_CUDA
using Clock = std::chrono::steady_clock;
using cuda_detail::check;
using cuda_detail::ContextOperation;
using cuda_detail::ContextState;
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
void rtc(nvrtcResult r, const char *api) {
  if (r != NVRTC_SUCCESS)
    fail(std::string(api) + ": " + nvrtcGetErrorString(r));
}
struct Program {
  nvrtcProgram value = nullptr;
  ~Program() { if (value) nvrtcDestroyProgram(&value); }
};
struct Allocations {
  std::vector<cuda_detail::DeviceAllocation> slots;
  bool prepared = false;
  void clear(ContextOperation &operation) noexcept {
    for (auto &slot : slots) slot.clear(operation);
    slots.clear();
    prepared = false;
  }
  void abandon() noexcept {
    for (auto &slot : slots) slot.abandon();
    slots.clear();
    prepared = false;
  }
  void allocate(ContextOperation &operation, const std::shared_ptr<ContextState> &state,
                std::span<const size_t> sizes) {
    if (prepared) return;
    slots.reserve(sizes.size());
    try {
      for (auto size : sizes) {
        slots.emplace_back(state);
        slots.back().allocate(operation, size);
      }
      prepared = true;
    } catch (...) {
      clear(operation);
      throw;
    }
  }
};
struct RunCleanup {
  ContextOperation &operation;
  CUstream stream;
  Allocations &host, &scratch;
  bool finished = false;
  ~RunCleanup() noexcept {
    if (finished) return;
    auto result = cuda_detail::stream_sync(stream);
    cuda_detail::cleanup_result(result, operation.state());
    if (result == CUDA_SUCCESS) {
      host.clear(operation);
      scratch.clear(operation);
    } else {
      host.abandon();
      scratch.abandon();
    }
  }
  void finish() {
    auto result = cuda_detail::stream_sync(stream);
    cuda_detail::cleanup_result(result, operation.state());
    if (result == CUDA_SUCCESS) {
      host.clear(operation);
      scratch.clear(operation);
    } else {
      host.abandon();
      scratch.abandon();
    }
    finished = true;
    check(result, "cuStreamSynchronize execution", &operation.state());
    operation.state().healthy();
  }
};
#endif
}

struct CudaJitKernel::Impl {
  GeneratedKernel kernel;
  CudaJitOptions options;
  std::shared_ptr<CudaContext::Impl> owner;
  std::shared_ptr<const cuda_detail::CudaAccessPlan> access;
  std::vector<BufferBinding> bindings;
  CudaScratchInfo scratch;
  mutable CudaTimings times;
  using Replacement = std::variant<std::span<const float>,
                                   std::shared_ptr<const Tensor>>;
  std::vector<std::optional<Replacement>> replacements;
  const float *input_data(size_t i) const {
    const auto &r = replacements[i];
    if (!r) return storage(bindings[i], bindings[i].input);
    if (auto p = std::get_if<std::span<const float>>(&*r)) return p->data();
    return storage(bindings[i], std::get<std::shared_ptr<const Tensor>>(*r));
  }
  void reset_times() const {
    times.allocation_ms = times.upload_ms = times.execution_ms = times.download_ms = 0;
  }
#if INTELLECT_ENABLE_CUDA
  CUmodule module = nullptr;
  CUstream stream = nullptr;
  CUevent start = nullptr, stop = nullptr;
  std::vector<CUfunction> functions;
  std::vector<size_t> host_sizes;
  mutable Allocations retained_host, retained_scratch;
  std::vector<CUdeviceptr> pointers(const Allocations &scratch_allocations) const {
    std::vector<CUdeviceptr> result(bindings.size());
    const auto &mapping = access->allocation().binding_slots;
    for (size_t i = 0; i < result.size(); ++i)
      if (mapping[i]) result[i] = scratch_allocations.slots[*mapping[i]].pointer();
    return result;
  }
  void execute(ContextOperation &operation, std::vector<void *> &args) const {
    check(cuEventRecord(start, stream), "cuEventRecord", &operation.state());
    for (size_t i = 0; i < functions.size(); ++i) {
      const auto &launch = kernel.launches[i];
#ifdef INTELLECT_CUDA_TEST_HOOKS
      if (cuda_detail::test::fault(cuda_detail::test::FaultPoint::Launch))
        check(CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES, "cuLaunchKernel injected", &operation.state());
      cuda_detail::test::record_call(cuda_detail::test::DriverCall::Launch);
#endif
      check(cuLaunchKernel(functions[i], launch.grid_x, 1, 1, launch.block_x, 1, 1,
                           launch.shared_bytes, stream, args.data(), nullptr),
            "cuLaunchKernel", &operation.state());
    }
    check(cuEventRecord(stop, stream), "cuEventRecord", &operation.state());
    cuda_detail::execution_sync(operation, stop);
    float ms;
    check(cuEventElapsedTime(&ms, start, stop), "cuEventElapsedTime", &operation.state());
    times.execution_ms = ms;
  }
  ~Impl() noexcept {
    if (!owner || (!module && !stream && !start && !stop &&
                   retained_host.slots.empty() && retained_scratch.slots.empty())) return;
    try {
      ContextOperation operation(owner->state, true);
      auto drained = stream ? cuda_detail::stream_sync(stream) : CUDA_SUCCESS;
      cuda_detail::cleanup_result(drained, operation.state());
      if (drained == CUDA_SUCCESS) {
        retained_host.clear(operation);
        retained_scratch.clear(operation);
      } else {
        retained_host.abandon();
        retained_scratch.abandon();
      }
      if (start) cuda_detail::cleanup_result(cuEventDestroy(start), operation.state());
      if (stop) cuda_detail::cleanup_result(cuEventDestroy(stop), operation.state());
      if (stream) cuda_detail::cleanup_result(cuStreamDestroy(stream), operation.state());
      if (module) {
#ifdef INTELLECT_CUDA_TEST_HOOKS
        cuda_detail::test::record_call(cuda_detail::test::DriverCall::ModuleUnload);
#endif
        cuda_detail::cleanup_result(cuModuleUnload(module), operation.state());
      }
    } catch (...) {
      retained_host.abandon();
      retained_scratch.abandon();
    }
  }
#endif
};

CudaJitKernel::CudaJitKernel(std::unique_ptr<Impl> p) : impl(std::move(p)) {}
CudaJitKernel::~CudaJitKernel() noexcept = default;
CudaJitKernel::CudaJitKernel(CudaJitKernel &&) noexcept = default;
CudaJitKernel &CudaJitKernel::operator=(CudaJitKernel &&other) noexcept {
  if (this != &other) impl = std::move(other.impl);
  return *this;
}
const CudaJitKernel::Impl &CudaJitKernel::checked() const {
  if (!impl) throw std::logic_error("cuda jit: kernel was moved from");
  return *impl;
}
CudaAvailability CudaJitKernel::availability(int device) {
  if (device < 0) reject("device index must be nonnegative");
#if INTELLECT_ENABLE_CUDA
  auto r = cuInit(0);
  if (r == CUDA_ERROR_NO_DEVICE || r == CUDA_ERROR_SYSTEM_DRIVER_MISMATCH ||
      r == CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE)
    return {false, "CUDA driver unavailable or insufficient"};
  check(r, "cuInit");
  int count = 0;
  check(cuDeviceGetCount(&count), "cuDeviceGetCount");
  if (!count) return {false, "no CUDA devices"};
  if (device >= count) reject("device index out of range");
  return {true, ""};
#else
  return {false, "CUDA runtime disabled (INTELLECT_ENABLE_CUDA=0)"};
#endif
}
CudaJitKernel CudaJitKernel::compile(const std::shared_ptr<Tensor> &output,
                                    const GenerateOptions &g,
                                    const CudaJitOptions &o) {
  return compile(generate(output, g), o);
}
CudaJitKernel CudaJitKernel::compile(GeneratedKernel kernel,
                                    const CudaJitOptions &options) {
#if INTELLECT_ENABLE_CUDA
  if (options.context && !options.context->impl)
    throw std::logic_error("cuda jit: explicit context was moved from");
  auto access = cuda_detail::prepare_cuda_access(kernel, options.reuse_scratch);
  for (const auto &binding : kernel.bindings)
    if (binding.role == BufferRole::Input) storage(binding, binding.input);
  auto context = options.context ? *options.context : CudaContext::create(options.device);
  auto p = std::make_unique<Impl>();
  p->owner = context.impl;
  p->kernel = std::move(kernel);
  p->bindings = p->kernel.bindings;
  p->options = options;
  p->access = std::move(access);
  p->scratch = {p->access->logical_bytes(), p->access->physical_bytes(),
                p->access->allocation().slot_bytes.size(), p->access->verified_access()};
  p->replacements.resize(p->bindings.size());
  if (p->kernel.launches.empty()) {
    std::lock_guard lock(p->owner->state->mutex);
    p->owner->state->healthy();
    return CudaJitKernel(std::move(p));
  }
  p->host_sizes.resize(p->bindings.size());
  for (size_t i = 0; i < p->bindings.size(); ++i)
    if (p->bindings[i].role != BufferRole::Scratch)
      p->host_sizes[i] = p->bindings[i].byte_size;
  ContextOperation operation(p->owner->state);
  auto state = p->owner->state.get();
  auto device = state->device;
  int major, minor, grid, block, threads, shared;
  check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "cuDeviceGetAttribute", state);
  check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "cuDeviceGetAttribute", state);
  check(cuDeviceGetAttribute(&grid, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device), "cuDeviceGetAttribute", state);
  check(cuDeviceGetAttribute(&block, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, device), "cuDeviceGetAttribute", state);
  check(cuDeviceGetAttribute(&threads, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, device), "cuDeviceGetAttribute", state);
  check(cuDeviceGetAttribute(&shared, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, device), "cuDeviceGetAttribute", state);
  for (const auto &l : p->kernel.launches)
    if (l.grid_x > static_cast<unsigned>(grid) ||
        l.block_x > static_cast<unsigned>(block) ||
        l.block_x > static_cast<unsigned>(threads) ||
        l.shared_bytes > static_cast<unsigned>(shared))
      reject("launch exceeds device limits");
  int n = 0;
  rtc(nvrtcGetNumSupportedArchs(&n), "nvrtcGetNumSupportedArchs");
  std::vector<int> archs(n);
  rtc(nvrtcGetSupportedArchs(archs.data()), "nvrtcGetSupportedArchs");
  int target = 0;
  for (int a : archs) if (a <= major * 10 + minor) target = std::max(target, a);
  if (!target) fail("NVRTC has no compatible compute target");
  Program program;
  auto t = Clock::now();
  rtc(nvrtcCreateProgram(&program.value, p->kernel.source.c_str(), "kernel.cu",
                         0, nullptr, nullptr), "nvrtcCreateProgram");
  std::string arch = "--gpu-architecture=compute_" + std::to_string(target);
  const char *opts[] = {arch.c_str(), "--fmad=false", "--ftz=false",
                        "--prec-div=true", "--std=c++11"};
  auto result = nvrtcCompileProgram(program.value, 5, opts);
  size_t log_size = 0;
  rtc(nvrtcGetProgramLogSize(program.value, &log_size), "nvrtcGetProgramLogSize");
  std::string log(log_size, '\0');
  rtc(nvrtcGetProgramLog(program.value, log.data()), "nvrtcGetProgramLog");
  if (result != NVRTC_SUCCESS)
    fail(std::string("nvrtcCompileProgram: ") + nvrtcGetErrorString(result) + "\n" + log);
  size_t size = 0;
  rtc(nvrtcGetPTXSize(program.value, &size), "nvrtcGetPTXSize");
  std::vector<char> ptx(size);
  rtc(nvrtcGetPTX(program.value, ptx.data()), "nvrtcGetPTX");
  p->times.nvrtc_ms = elapsed(t);
  t = Clock::now();
  char error_log[8192]{};
  CUjit_option jit_opts[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
  void *jit_values[] = {error_log, reinterpret_cast<void *>(sizeof(error_log))};
#ifdef INTELLECT_CUDA_TEST_HOOKS
  cuda_detail::test::record_call(cuda_detail::test::DriverCall::ModuleLoad);
#endif
  auto loaded = cuModuleLoadDataEx(&p->module, ptx.data(), 2, jit_opts, jit_values);
  if (loaded != CUDA_SUCCESS) {
    try { check(loaded, "cuModuleLoadDataEx", state); }
    catch (const std::exception &e) { fail(std::string(e.what()) + "\n" + error_log); }
  }
  for (const auto &l : p->kernel.launches) {
    CUfunction fn;
    check(cuModuleGetFunction(&fn, p->module, l.entry_name.c_str()), "cuModuleGetFunction", state);
    int max_threads, static_shared, dynamic_shared;
    check(cuFuncGetAttribute(&max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn), "cuFuncGetAttribute", state);
    check(cuFuncGetAttribute(&static_shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn), "cuFuncGetAttribute", state);
    check(cuFuncGetAttribute(&dynamic_shared, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, fn), "cuFuncGetAttribute", state);
    if (max_threads < 0 || static_shared < 0 || dynamic_shared < 0 ||
        l.block_x > static_cast<unsigned>(max_threads) ||
        l.shared_bytes > static_cast<unsigned>(dynamic_shared) ||
        static_cast<uint64_t>(static_shared) + l.shared_bytes > static_cast<unsigned>(shared))
      reject("launch exceeds loaded-function limits");
    p->functions.push_back(fn);
  }
  p->times.module_load_ms = elapsed(t);
  check(cuStreamCreate(&p->stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate", state);
  check(cuEventCreate(&p->start, CU_EVENT_DEFAULT), "cuEventCreate", state);
  check(cuEventCreate(&p->stop, CU_EVENT_DEFAULT), "cuEventCreate", state);
  operation.finish();
  return CudaJitKernel(std::move(p));
#else
  (void)kernel; (void)options;
  fail("CUDA runtime disabled (INTELLECT_ENABLE_CUDA=0)");
#endif
}
const GeneratedKernel &CudaJitKernel::generated() const { return checked().kernel; }
const CudaTimings &CudaJitKernel::timings() const { return checked().times; }
CudaContext CudaJitKernel::context() const { return CudaContext(checked().owner); }
const CudaScratchInfo &CudaJitKernel::scratch_info() const { return checked().scratch; }
void CudaJitKernel::bind_input(size_t i, std::span<const float> values) {
  const auto &b = input_binding(checked().bindings, i);
  if (values.size() != b.numel || (!values.data() && b.numel))
    reject("replacement input size or storage is invalid");
  impl->replacements[i] = values;
}
void CudaJitKernel::bind_input(size_t i, std::shared_ptr<const Tensor> input) {
  storage(input_binding(checked().bindings, i), input);
  impl->replacements[i] = std::move(input);
}
void CudaJitKernel::reset_inputs() {
  checked();
  for (auto &r : impl->replacements) r.reset();
}
void CudaJitKernel::run_into(std::span<float> output) const {
  const auto &p = checked();
  const auto &out = p.bindings.back();
  if (output.size() != out.numel || (!output.data() && out.numel))
    reject("output size or storage is invalid");
  std::vector<const float *> inputs(p.bindings.size());
  for (size_t i = 0; i < inputs.size(); ++i)
    if (p.bindings[i].role == BufferRole::Input) {
      inputs[i] = p.input_data(i);
      if (overlaps(inputs[i], p.bindings[i].byte_size,
                   output.data(), out.byte_size)) reject("output overlaps input");
    }
#if INTELLECT_ENABLE_CUDA
  p.reset_times();
  if (p.kernel.launches.empty()) {
    std::lock_guard lock(p.owner->state->mutex);
    p.owner->state->healthy();
    return;
  }
  ContextOperation operation(p.owner->state);
  {
    Allocations temporary_host, temporary_scratch;
    RunCleanup cleanup{operation, p.stream, temporary_host, temporary_scratch};
    auto &host = p.options.reuse_device_buffers ? p.retained_host : temporary_host;
    auto &scratch = p.options.reuse_device_buffers ? p.retained_scratch : temporary_scratch;
    auto t = Clock::now();
    scratch.allocate(operation, p.owner->state, p.access->allocation().slot_bytes);
    host.allocate(operation, p.owner->state, p.host_sizes);
    auto pointers = p.pointers(scratch);
    for (size_t i = 0; i < pointers.size(); ++i)
      if (p.bindings[i].role != BufferRole::Scratch) pointers[i] = host.slots[i].pointer();
    std::vector<void *> args(pointers.size());
    for (size_t i = 0; i < args.size(); ++i) args[i] = &pointers[i];
    p.times.allocation_ms = elapsed(t);
    t = Clock::now();
    try {
      for (size_t i = 0; i < inputs.size(); ++i)
        if (p.bindings[i].role == BufferRole::Input && p.bindings[i].byte_size) {
#ifdef INTELLECT_CUDA_TEST_HOOKS
          cuda_detail::test::record_call(cuda_detail::test::DriverCall::HtoD);
#endif
          auto result = cuMemcpyHtoD(pointers[i], inputs[i], p.bindings[i].byte_size);
#ifdef INTELLECT_CUDA_TEST_HOOKS
          if (result == CUDA_SUCCESS)
            cuda_detail::test::record_transfer(cuda_detail::test::DriverCall::HtoD, p.bindings[i].byte_size);
#endif
          check(result, "cuMemcpyHtoD", &operation.state());
        }
      // Pageable HtoD may return after staging, before default-stream DMA ends.
      check(cuda_detail::stream_sync(nullptr), "cuStreamSynchronize upload", &operation.state());
    } catch (...) {
      cuda_detail::cleanup_result(cuda_detail::stream_sync(nullptr), operation.state());
      throw;
    }
    p.times.upload_ms = elapsed(t);
    p.execute(operation, args);
    t = Clock::now();
    if (out.byte_size) {
#ifdef INTELLECT_CUDA_TEST_HOOKS
      cuda_detail::test::record_call(cuda_detail::test::DriverCall::DtoH);
#endif
      auto result = cuMemcpyDtoH(output.data(), pointers.back(), out.byte_size);
#ifdef INTELLECT_CUDA_TEST_HOOKS
      if (result == CUDA_SUCCESS)
        cuda_detail::test::record_transfer(cuda_detail::test::DriverCall::DtoH, out.byte_size);
#endif
      check(result, "cuMemcpyDtoH", &operation.state());
    }
    p.times.download_ms = elapsed(t);
    cleanup.finish();
  }
  operation.finish();
#else
  fail("CUDA runtime disabled (INTELLECT_ENABLE_CUDA=0)");
#endif
}
void CudaJitKernel::run_device(std::span<const CudaDeviceInput> inputs,
                              CudaDeviceBuffer &output) const {
  const auto &p = checked();
  const auto &out = output.checked();
  std::vector<const CudaDeviceBuffer::Impl *> buffers(p.bindings.size());
  for (const auto &input : inputs) {
    input_binding(p.bindings, input.argument_index);
    if (!input.buffer) reject("null device input");
    if (buffers[input.argument_index]) reject("duplicate device input binding");
    buffers[input.argument_index] = &input.buffer->checked();
  }
  auto validate = [&] {
    auto output_descriptor = out.descriptor();
    cuda_detail::validate_device_buffer(p.bindings.back(), output_descriptor,
                                        p.owner->state.get(), false);
    for (size_t i = 0; i < buffers.size(); ++i) {
      if (p.bindings[i].role != BufferRole::Input) continue;
      if (!buffers[i]) reject("missing device input binding");
      auto input_descriptor = buffers[i]->descriptor();
      cuda_detail::validate_device_buffer(p.bindings[i], input_descriptor,
                                          p.owner->state.get(), true);
      if (input_descriptor.allocation_owner == output_descriptor.allocation_owner ||
          cuda_detail::device_ranges_overlap(input_descriptor.address, input_descriptor.byte_size,
                                              output_descriptor.address, output_descriptor.byte_size))
        reject("device output overlaps input");
    }
  };
  validate();
#if INTELLECT_ENABLE_CUDA
  p.reset_times();
  if (p.kernel.launches.empty()) {
    std::lock_guard lock(p.owner->state->mutex);
    p.owner->state->healthy();
    validate();
    return;
  }
  ContextOperation operation(p.owner->state);
  validate();
  {
    Allocations temporary_host, temporary_scratch;
    RunCleanup cleanup{operation, p.stream, temporary_host, temporary_scratch};
    auto &scratch = p.options.reuse_device_buffers ? p.retained_scratch : temporary_scratch;
    auto t = Clock::now();
    scratch.allocate(operation, p.owner->state, p.access->allocation().slot_bytes);
    auto pointers = p.pointers(scratch);
    for (size_t i = 0; i < pointers.size(); ++i)
      if (buffers[i]) pointers[i] = buffers[i]->allocation.pointer();
    pointers.back() = out.allocation.pointer();
    for (const auto &slot : scratch.slots) {
      auto address = static_cast<uint64_t>(slot.pointer());
      auto index = static_cast<size_t>(&slot - scratch.slots.data());
      auto bytes = p.access->allocation().slot_bytes[index];
      if (cuda_detail::device_ranges_overlap(address, bytes, pointers.back(), out.bytes))
        reject("scratch overlaps device output");
      for (const auto *buffer : buffers)
        if (buffer && cuda_detail::device_ranges_overlap(address, bytes,
                        buffer->allocation.pointer(), buffer->bytes))
          reject("scratch overlaps device input");
    }
    std::vector<void *> args(pointers.size());
    for (size_t i = 0; i < args.size(); ++i) args[i] = &pointers[i];
    p.times.allocation_ms = elapsed(t);
    if (out.bytes) output.impl->ready = false;
    p.execute(operation, args);
    cleanup.finish();
  }
  operation.finish();
  output.impl->ready = true;
#else
  fail("CUDA runtime disabled (INTELLECT_ENABLE_CUDA=0)");
#endif
}
std::vector<float> CudaJitKernel::run() const {
  std::vector<float> result(checked().bindings.back().numel);
  run_into(result);
  return result;
}
