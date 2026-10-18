#include "cuda_jit.hpp"
#include "render/codegen.hpp"
#include "render/cuda.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <variant>

#if INTELLECT_ENABLE_CUDA
#include <cuda.h>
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
const BufferBinding &input_binding(const GeneratedKernel &k, size_t i) {
  if (i >= k.bindings.size() || k.bindings[i].role != BufferRole::Input)
    reject("argument is not an input binding");
  return k.bindings[i];
}
void validate(const GeneratedKernel &k) {
  validate_kernel_name(k.kernel_name);
  if (k.backend != genType::CUDA)
    reject("expected CUDA backend");
  if (k.bindings.empty())
    reject("empty bindings");
  if (k.source.empty() && !k.launches.empty())
    reject("empty source for nonempty launch plan");
  int order = 0;
  std::vector<bool> produced(k.bindings.size());
  for (size_t i = 0; i < k.bindings.size(); ++i) {
    const auto &b = k.bindings[i];
    int role = b.role == BufferRole::Input ? 0 :
               b.role == BufferRole::Scratch ? 1 :
               b.role == BufferRole::Output ? 2 : -1;
    if (role < order || role < 0 || b.argument_index != i ||
        (role == 2) != (i + 1 == k.bindings.size()))
      reject("invalid binding order or argument index");
    order = role;
    auto count = static_cast<size_t>(checked_numel(b.shape));
    if (b.dtype != Dtype::FLOAT || count != b.numel ||
        count > std::numeric_limits<size_t>::max() / sizeof(float) ||
        b.byte_size != count * sizeof(float))
      reject("invalid binding dtype, shape or capacity");
    if (role == 0)
      storage(b, b.input);
    else if (b.input)
      reject("non-input binding retains a Tensor");
  }
  bool has_plan = k.plan.root || !k.plan.buffer_specs.empty() || !k.plan.stages.empty();
  std::vector<const StagePlan *> planned;
  if (has_plan) {
    validate_plan(k.plan, genType::CUDA);
    if (k.plan.buffer_specs.size() != k.bindings.size())
      reject("plan and binding counts disagree");
    for (size_t i = 0; i < k.bindings.size(); ++i) {
      const auto &spec = k.plan.buffer_specs[i];
      const auto &binding = k.bindings[i];
      if (spec.role != binding.role || spec.shape != binding.shape ||
          (spec.role == BufferRole::Input && spec.source->tensor != binding.input))
        reject("plan and binding role, shape or input identity disagree");
    }
    for (const auto &stage : k.plan.stages)
      if (checked_numel(stage.value->shape))
        planned.push_back(&stage);
    if (planned.size() != k.launches.size())
      reject("plan and launch counts disagree");
  }
  size_t previous = 0;
  bool first = true;
  for (size_t i = 0; i < k.launches.size(); ++i) {
    const auto &l = k.launches[i];
    if (l.entry_name != cuda_stage_name(k.kernel_name, i) ||
        l.destination_buffer >= k.bindings.size())
      reject("invalid stage entry or destination");
    auto d = l.destination_buffer;
    const auto &b = k.bindings[d];
    if (b.role == BufferRole::Input || produced[d] ||
        (!first && d <= previous) || !l.output_numel ||
        l.output_numel != b.numel)
      reject("invalid stage count, order, capacity or grid");
    first = false;
    previous = d;
    size_t last = 0;
    bool first_read = true;
    for (auto r : l.read_buffers) {
      if (r >= k.bindings.size() || (!first_read && r <= last) ||
          k.bindings[r].role == BufferRole::Output ||
          (k.bindings[r].role == BufferRole::Scratch && !produced[r]))
        reject("invalid stage read or missing scratch producer");
      first_read = false;
      last = r;
    }
    const auto &s = l.schedule;
    if (has_plan) {
      const auto &stage = *planned[i];
      const auto &expected = stage.schedule;
      if (stage.destination_buffer != d || stage.read_buffers != l.read_buffers ||
          stage.schedule.kind != s.kind || expected.tile_m != s.tile_m ||
          expected.tile_n != s.tile_n || expected.tile_k != s.tile_k ||
          expected.output_block != s.output_block ||
          expected.reduction_chunk != s.reduction_chunk)
        reject("plan and launch destination, reads or schedule disagree");
      if (s.kind == ScheduleKind::CudaMatmul &&
          (l.lhs_buffer >= k.plan.buffer_specs.size() ||
           l.rhs_buffer >= k.plan.buffer_specs.size() ||
           k.plan.buffer_specs[l.lhs_buffer].source != stage.compute->src[0] ||
           k.plan.buffer_specs[l.rhs_buffer].source != stage.compute->src[1]))
        reject("plan and launch matmul operand identities disagree");
    }
    if (s.kind != ScheduleKind::CudaReduction && (s.output_block || s.reduction_chunk))
      reject("unexpected reduction schedule fields");
    if (s.kind == ScheduleKind::Scalar) {
      if (s.tile_m || s.tile_n || s.tile_k || l.lhs_buffer || l.rhs_buffer ||
          l.shared_bytes || l.block_x != 256 ||
          (static_cast<uint64_t>(l.output_numel) + 255) / 256 != l.grid_x)
        reject("invalid scalar schedule or grid");
    } else if (s.kind == ScheduleKind::CudaMatmul) {
      if (s.tile_m != 16 || s.tile_n != 16 || s.tile_k != 16 ||
          l.shared_bytes != 2048 || l.block_x != 256 || l.lhs_buffer >= k.bindings.size() ||
          l.rhs_buffer >= k.bindings.size() ||
          !std::binary_search(l.read_buffers.begin(), l.read_buffers.end(), l.lhs_buffer) ||
          !std::binary_search(l.read_buffers.begin(), l.read_buffers.end(), l.rhs_buffer))
        reject("invalid tiled matmul schedule, operands or shared memory");
      const auto &a = k.bindings[l.lhs_buffer].shape;
      const auto &rhs = k.bindings[l.rhs_buffer].shape;
      if (a.size() < 2 || rhs.size() < 2 || matmul_shape(a, rhs) != b.shape)
        reject("invalid tiled matmul operand or destination shape");
      uint64_t m = a[a.size() - 2], n = rhs.back(), inner = a.back();
      if (!m || !n || !inner)
        reject("tiled matmul requires nonempty matrices and K");
      uint64_t batches = static_cast<uint64_t>(b.numel) / m / n;
      uint64_t grid = batches * ((m + 15) / 16) * ((n + 15) / 16);
      if (grid > std::numeric_limits<uint32_t>::max() || grid != l.grid_x)
        reject("invalid tiled matmul grid");
    } else if (s.kind == ScheduleKind::CudaReduction) {
      // Layout is only derivable from the plan's REDUCE operand.
      if (!has_plan)
        reject("CUDA reduction schedule requires its stage plan");
      bool staged = s.reduction_chunk == 32;
      if (s.tile_m || s.tile_n || s.tile_k || s.output_block != 32 ||
          (s.reduction_chunk && !staged) || l.lhs_buffer || l.rhs_buffer ||
          l.block_x != (staged ? 256u : 32u) || l.shared_bytes != (staged ? 4224u : 0u) ||
          (static_cast<uint64_t>(l.output_numel) + 31) / 32 != l.grid_x)
        reject("invalid CUDA reduction schedule or grid");
    } else {
      reject("unknown stage schedule");
    }
    produced[d] = true;
  }
  for (size_t i = 0; i < k.bindings.size(); ++i)
    if (k.bindings[i].role != BufferRole::Input && k.bindings[i].numel &&
        !produced[i])
      reject("nonempty buffer has no producer");
  if (has_plan) {
    // Source may be caller-supplied, but launch geometry must be the plan's.
    auto expected = generate_cuda(k.plan, k.kernel_name).launches;
    if (expected.size() != k.launches.size())
      reject("plan and launch counts disagree");
    for (size_t i = 0; i < expected.size(); ++i) {
      const auto &e = expected[i], &l = k.launches[i];
      if (e.grid_x != l.grid_x || e.block_x != l.block_x ||
          e.output_numel != l.output_numel || e.lhs_buffer != l.lhs_buffer ||
          e.rhs_buffer != l.rhs_buffer || e.shared_bytes != l.shared_bytes)
        reject("plan and launch geometry disagree");
    }
  }
}
bool overlaps(const void *a, size_t an, const void *b, size_t bn) {
  if (!an || !bn) return false;
  auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
  return x <= y ? y - x < an : x - y < bn;
}
#if INTELLECT_ENABLE_CUDA
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
void check(CUresult r, const char *api) {
  if (r == CUDA_SUCCESS) return;
  const char *name = nullptr, *text = nullptr;
  cuGetErrorName(r, &name);
  cuGetErrorString(r, &text);
  fail(std::string(api) + ": " + (name ? name : "unknown") + " " +
       (text ? text : ""));
}
void rtc(nvrtcResult r, const char *api) {
  if (r != NVRTC_SUCCESS)
    fail(std::string(api) + ": " + nvrtcGetErrorString(r));
}
struct Current {
  explicit Current(CUcontext context) {
    check(cuCtxPushCurrent(context), "cuCtxPushCurrent");
  }
  Current(CUcontext &context, CUdevice device) {
    check(cuCtxCreate(&context, 0, device), "cuCtxCreate");
  }
  ~Current() noexcept { CUcontext context; cuCtxPopCurrent(&context); }
  Current(const Current &) = delete;
  Current &operator=(const Current &) = delete;
};
struct Program {
  nvrtcProgram value = nullptr;
  ~Program() { if (value) nvrtcDestroyProgram(&value); }
};
struct Allocations {
  std::vector<CUdeviceptr> values;
  ~Allocations() { clear(); }
  void clear() noexcept {
    for (auto p : values) if (p) cuMemFree(p);
    values.clear();
  }
  void allocate(const GeneratedKernel &k) {
    values.resize(k.bindings.size());
    try {
      for (size_t i = 0; i < values.size(); ++i)
        if (k.bindings[i].byte_size)
          check(cuMemAlloc(&values[i], k.bindings[i].byte_size), "cuMemAlloc");
    } catch (...) {
      clear();
      throw;
    }
  }
};
#endif
}

struct CudaJitKernel::Impl {
  GeneratedKernel kernel;
  CudaJitOptions options;
  mutable CudaTimings times;
  using Replacement = std::variant<std::span<const float>,
                                   std::shared_ptr<const Tensor>>;
  std::vector<std::optional<Replacement>> replacements;
  const float *input_data(size_t i) const {
    const auto &r = replacements[i];
    if (!r) return storage(kernel.bindings[i], kernel.bindings[i].input);
    if (auto p = std::get_if<std::span<const float>>(&*r)) return p->data();
    return storage(kernel.bindings[i],
                   std::get<std::shared_ptr<const Tensor>>(*r));
  }
#if INTELLECT_ENABLE_CUDA
  CUcontext context = nullptr;
  CUmodule module = nullptr;
  CUstream stream = nullptr;
  CUevent start = nullptr, stop = nullptr;
  std::vector<CUfunction> functions;
  mutable Allocations retained;
  ~Impl() noexcept {
    if (!context) return;
    if (cuCtxPushCurrent(context) == CUDA_SUCCESS) {
      if (stream) cuStreamSynchronize(stream);
      retained.clear();
      if (start) cuEventDestroy(start);
      if (stop) cuEventDestroy(stop);
      if (stream) cuStreamDestroy(stream);
      if (module) cuModuleUnload(module);
      CUcontext popped;
      cuCtxPopCurrent(&popped);
    } else {
      // A failed push leaves context-owned cleanup to cuCtxDestroy.
      retained.values.clear();
    }
    cuCtxDestroy(context);
  }
#endif
};

CudaJitKernel::CudaJitKernel(std::unique_ptr<Impl> p) : impl(std::move(p)) {}
CudaJitKernel::~CudaJitKernel() noexcept = default;
CudaJitKernel::CudaJitKernel(CudaJitKernel &&) noexcept = default;
CudaJitKernel &CudaJitKernel::operator=(CudaJitKernel &&) noexcept = default;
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
  validate(kernel);
  auto available = availability(options.device);
  if (!available.available) fail(available.reason);
  auto p = std::make_unique<Impl>();
  p->kernel = std::move(kernel);
  p->options = options;
  p->replacements.resize(p->kernel.bindings.size());
  if (p->kernel.launches.empty()) return CudaJitKernel(std::move(p));
  CUdevice device;
  check(cuDeviceGet(&device, options.device), "cuDeviceGet");
  Current current(p->context, device);
  int major, minor, grid, block, threads, shared;
  check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "cuDeviceGetAttribute");
  check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "cuDeviceGetAttribute");
  check(cuDeviceGetAttribute(&grid, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device), "cuDeviceGetAttribute");
  check(cuDeviceGetAttribute(&block, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, device), "cuDeviceGetAttribute");
  check(cuDeviceGetAttribute(&threads, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, device), "cuDeviceGetAttribute");
  check(cuDeviceGetAttribute(&shared, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, device), "cuDeviceGetAttribute");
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
  auto loaded = cuModuleLoadDataEx(&p->module, ptx.data(), 2, jit_opts, jit_values);
  if (loaded != CUDA_SUCCESS) {
    try { check(loaded, "cuModuleLoadDataEx"); }
    catch (const std::exception &e) { fail(std::string(e.what()) + "\n" + error_log); }
  }
  for (const auto &l : p->kernel.launches) {
    CUfunction fn;
    check(cuModuleGetFunction(&fn, p->module, l.entry_name.c_str()), "cuModuleGetFunction");
    int max_threads, static_shared, dynamic_shared;
    check(cuFuncGetAttribute(&max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn), "cuFuncGetAttribute");
    check(cuFuncGetAttribute(&static_shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn), "cuFuncGetAttribute");
    check(cuFuncGetAttribute(&dynamic_shared, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, fn), "cuFuncGetAttribute");
    if (max_threads < 0 || static_shared < 0 || dynamic_shared < 0 ||
        l.block_x > static_cast<unsigned>(max_threads) ||
        l.shared_bytes > static_cast<unsigned>(dynamic_shared) ||
        static_cast<uint64_t>(static_shared) + l.shared_bytes > static_cast<unsigned>(shared))
      reject("launch exceeds loaded-function limits");
    p->functions.push_back(fn);
  }
  p->times.module_load_ms = elapsed(t);
  check(cuStreamCreate(&p->stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
  check(cuEventCreate(&p->start, CU_EVENT_DEFAULT), "cuEventCreate");
  check(cuEventCreate(&p->stop, CU_EVENT_DEFAULT), "cuEventCreate");
  return CudaJitKernel(std::move(p));
#else
  (void)kernel; (void)options;
  fail("CUDA runtime disabled (INTELLECT_ENABLE_CUDA=0)");
#endif
}
const GeneratedKernel &CudaJitKernel::generated() const { return checked().kernel; }
const CudaTimings &CudaJitKernel::timings() const { return checked().times; }
void CudaJitKernel::bind_input(size_t i, std::span<const float> values) {
  const auto &b = input_binding(checked().kernel, i);
  if (values.size() != b.numel || (!values.data() && b.numel))
    reject("replacement input size or storage is invalid");
  impl->replacements[i] = values;
}
void CudaJitKernel::bind_input(size_t i, std::shared_ptr<const Tensor> input) {
  storage(input_binding(checked().kernel, i), input);
  impl->replacements[i] = std::move(input);
}
void CudaJitKernel::reset_inputs() {
  checked();
  for (auto &r : impl->replacements) r.reset();
}
void CudaJitKernel::run_into(std::span<float> output) const {
  const auto &p = checked();
  const auto &out = p.kernel.bindings.back();
  if (output.size() != out.numel || (!output.data() && out.numel))
    reject("output size or storage is invalid");
  std::vector<const float *> inputs(p.kernel.bindings.size());
  for (size_t i = 0; i < inputs.size(); ++i)
    if (p.kernel.bindings[i].role == BufferRole::Input) {
      inputs[i] = p.input_data(i);
      if (overlaps(inputs[i], p.kernel.bindings[i].byte_size,
                   output.data(), out.byte_size)) reject("output overlaps input");
    }
#if INTELLECT_ENABLE_CUDA
  p.times.allocation_ms = p.times.upload_ms = p.times.execution_ms = p.times.download_ms = 0;
  if (p.kernel.launches.empty()) return;
  Current current(p.context);
  Allocations temporary;
  auto &buffers = p.options.reuse_device_buffers ? p.retained : temporary;
  auto t = Clock::now();
  if (buffers.values.empty()) buffers.allocate(p.kernel);
  p.times.allocation_ms = elapsed(t);
  t = Clock::now();
  for (size_t i = 0; i < inputs.size(); ++i)
    if (p.kernel.bindings[i].role == BufferRole::Input && p.kernel.bindings[i].byte_size)
      check(cuMemcpyHtoD(buffers.values[i], inputs[i], p.kernel.bindings[i].byte_size), "cuMemcpyHtoD");
  // Pageable HtoD may return after staging, before the default-stream DMA ends.
  check(cuStreamSynchronize(nullptr), "cuStreamSynchronize upload");
  p.times.upload_ms = elapsed(t);
  std::vector<void *> args(buffers.values.size());
  for (size_t i = 0; i < args.size(); ++i) args[i] = &buffers.values[i];
  // Complete queued work before freeing buffers even when a later launch fails.
  struct Sync { CUstream stream; ~Sync() { cuStreamSynchronize(stream); } } sync{p.stream};
  if (!p.functions.empty()) {
    check(cuEventRecord(p.start, p.stream), "cuEventRecord");
    for (size_t i = 0; i < p.functions.size(); ++i) {
      const auto &l = p.kernel.launches[i];
      check(cuLaunchKernel(p.functions[i], l.grid_x, 1, 1, l.block_x, 1, 1,
                           l.shared_bytes, p.stream, args.data(), nullptr), "cuLaunchKernel");
    }
    check(cuEventRecord(p.stop, p.stream), "cuEventRecord");
    check(cuEventSynchronize(p.stop), "cuEventSynchronize");
    float ms;
    check(cuEventElapsedTime(&ms, p.start, p.stop), "cuEventElapsedTime");
    p.times.execution_ms = ms;
  }
  t = Clock::now();
  if (out.byte_size)
    check(cuMemcpyDtoH(output.data(), buffers.values.back(), out.byte_size), "cuMemcpyDtoH");
  p.times.download_ms = elapsed(t);
#else
  fail("CUDA runtime disabled (INTELLECT_ENABLE_CUDA=0)");
#endif
}
std::vector<float> CudaJitKernel::run() const {
  std::vector<float> result(checked().kernel.bindings.back().numel);
  run_into(result);
  return result;
}
