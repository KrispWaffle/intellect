#include "backends/cuda/jit.hpp"
#include "runtime/capture_hooks.hpp"
#include "viz/viz.hpp"
#include "backends/cuda/access.hpp"
#include "backends/cuda/driver_version.hpp"
#include "backends/cuda/runtime_internal.hpp"
#include "backends/cuda/program_internal.hpp"
#include "backends/cuda/nvrtc_cache.hpp"
#include "backends/cuda/render.hpp"
#include "compiler/kernel_internal.hpp"
#include "runtime/module_cache.hpp"
#include "support/memory.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <map>
#include <optional>
#include <stdexcept>
#include <variant>

#if INTELLECT_ENABLE_CUDA
#include "cuda_build_fingerprint.hpp"
#include <cuda.h>
#include <nvrtc.h>
#endif

bool cuda_detail::nvrtc_stops_compiles() noexcept {
#if INTELLECT_ENABLE_CUDA && CUDA_VERSION >= 12080
  return true;
#else
  return false;
#endif
}

#if INTELLECT_ENABLE_CUDA
const std::string &cuda_detail::cache_fingerprint() {
  static const std::string build = std::string(cuda_host_build_fingerprint) + ';' + cuda_source_fingerprint;
  return build;
}
#endif
namespace {
[[noreturn]] void reject(const std::string &s) { throw std::invalid_argument("cuda jit: " + s); }
[[noreturn]] void fail(const std::string &s) { throw std::runtime_error("cuda jit: " + s); }
const std::byte *storage(const BufferBinding &b, const std::shared_ptr<const Tensor> &t) {
  return kernel_detail::input_bytes(b, t, "cuda jit", "input").data();
}
const BufferBinding &input_binding(const std::vector<BufferBinding> &bindings, size_t i) {
  if (i >= bindings.size() || bindings[i].role != BufferRole::Input)
    reject("argument is not an input binding");
  return bindings[i];
}
#if INTELLECT_ENABLE_CUDA
using Clock = std::chrono::steady_clock;
using cuda_detail::check;
using cuda_detail::ContextOperation;
using cuda_detail::ContextState;
using cuda_detail::ScratchAllocationPlan;
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
void rtc(nvrtcResult r, const char *api) {
  if (r != NVRTC_SUCCESS) fail(std::string(api) + ": " + nvrtcGetErrorString(r));
}
struct Program {
  nvrtcProgram value = nullptr;
  ~Program() { if (value) nvrtcDestroyProgram(&value); }
};
struct Allocations {
  std::vector<cuda_detail::DeviceAllocation> slots;
  bool prepared = false;
  CUresult clear(ContextOperation &operation) noexcept {
    CUresult first = CUDA_SUCCESS;
    for (auto &slot : slots) {
      auto result = slot.clear(operation);
      if (first == CUDA_SUCCESS) first = result;
    }
    slots.clear(); prepared = false;
    return first;
  }
  void abandon() noexcept {
    for (auto &slot : slots) slot.abandon();
    slots.clear(); prepared = false;
  }
  void allocate(ContextOperation &operation, const std::shared_ptr<ContextState> &state,
                std::span<const size_t> sizes) {
    if (prepared) return;
    slots.reserve(sizes.size());
    try {
      for (auto size : sizes) {
        slots.emplace_back(state); slots.back().allocate(operation, size);
      }
      prepared = true;
    } catch (...) { clear(operation); throw; }
  }
};
struct RunCleanup {
  ContextOperation &operation;
  CUstream stream;
  Allocations &host, &scratch;
  cuda_detail::PinnedBuffer *upload_staging = nullptr;
  cuda_detail::PinnedBuffer *download_staging = nullptr;
  bool finished = false;
  ~RunCleanup() noexcept {
    if (finished) return;
    auto drained = cuda_detail::stream_sync(stream);
    cuda_detail::cleanup_result(drained, operation.state());
    if (drained == CUDA_SUCCESS) release();
    else {
      host.abandon();
      scratch.abandon();
      if (upload_staging) upload_staging->abandon();
      if (download_staging) download_staging->abandon();
    }
  }
  CUresult release() noexcept {
    auto released = host.clear(operation);
    auto r = scratch.clear(operation);
    return released == CUDA_SUCCESS ? r : released;
  }
  void finish() {
    finished = true;
    check(release(), "cuMemFree execution", &operation.state());
    operation.state().healthy();
  }
};
void copy_htod(ContextOperation &op, CUdeviceptr dst, const void *src, size_t bytes) {
  if (!bytes) return;
  cuda_detail::test::record_call(cuda_detail::test::DriverCall::HtoD);
  auto r = cuMemcpyHtoD(dst, src, bytes);
  if (r == CUDA_SUCCESS) cuda_detail::test::record_transfer(cuda_detail::test::DriverCall::HtoD, bytes);
  check(r, "cuMemcpyHtoD", &op.state());
}
void copy_dtoh(ContextOperation &op, void *dst, CUdeviceptr src, size_t bytes) {
  if (!bytes) return;
  cuda_detail::test::record_call(cuda_detail::test::DriverCall::DtoH);
  auto r = cuMemcpyDtoH(dst, src, bytes);
  if (r == CUDA_SUCCESS) cuda_detail::test::record_transfer(cuda_detail::test::DriverCall::DtoH, bytes);
  check(r, "cuMemcpyDtoH", &op.state());
}
void copy_htod_async(ContextOperation &op, CUdeviceptr dst, const void *src, size_t bytes, CUstream stream) {
  if (!bytes) return;
  cuda_detail::test::record_call(cuda_detail::test::DriverCall::HtoD);
  auto r = cuMemcpyHtoDAsync(dst, src, bytes, stream);
  if (r == CUDA_SUCCESS) cuda_detail::test::record_transfer(cuda_detail::test::DriverCall::HtoD, bytes);
  check(r, "cuMemcpyHtoDAsync", &op.state());
}
void copy_dtoh_async(ContextOperation &op, void *dst, CUdeviceptr src, size_t bytes, CUstream stream) {
  if (!bytes) return;
  cuda_detail::test::record_call(cuda_detail::test::DriverCall::DtoH);
  auto r = cuMemcpyDtoHAsync(dst, src, bytes, stream);
  if (r == CUDA_SUCCESS) cuda_detail::test::record_transfer(cuda_detail::test::DriverCall::DtoH, bytes);
  check(r, "cuMemcpyDtoHAsync", &op.state());
}
struct Executable {
  GeneratedKernel kernel;
  std::vector<KernelLaunch> launches;
  std::shared_ptr<const cuda_detail::CudaAccessPlan> access;
  CudaScratchInfo scratch;
  CUmodule module = nullptr;
  std::vector<CUfunction> functions;
  Allocations retained_scratch;
  CUgraphExec graph = nullptr;
  std::vector<CUdeviceptr> graph_arguments;
  Executable(GeneratedKernel k, std::shared_ptr<const cuda_detail::CudaAccessPlan> a)
      : kernel(std::move(k)), launches(kernel.launches), access(std::move(a)),
        scratch{access->logical_bytes(), access->physical_bytes(),
                access->allocation().slot_bytes.size(), access->verified_access()} {}
  void drop_graph(ContextOperation &op) noexcept {
    if (graph) cuda_detail::cleanup_result(cuGraphExecDestroy(graph), op.state());
    graph = nullptr; graph_arguments.clear();
  }
  CUresult clear(ContextOperation &op) noexcept {
    auto released = retained_scratch.clear(op);
    drop_graph(op);
    if (module) {
      auto result = cuda_detail::unload_module(module, op.state());
      if (result != CUDA_SUCCESS) return result;
      module = nullptr;
    }
    return released;
  }
  void retire(ContextOperation &op) noexcept {
    if (clear(op) != CUDA_SUCCESS && module) {
      cuda_detail::retain_module(op.state(), module); module = nullptr;
    }
  }
};
std::vector<CUdeviceptr> scratch_pointers(size_t count, const Executable &e, const Allocations &a) {
  std::vector<CUdeviceptr> result(count);
  const auto &mapping = e.access->allocation().binding_slots;
  for (size_t i = 0; i < count; ++i)
    if (mapping[i]) result[i] = a.slots[*mapping[i]].pointer();
  return result;
}
std::vector<void *> arguments(std::vector<CUdeviceptr> &pointers) {
  std::vector<void *> result(pointers.size());
  for (size_t i = 0; i < result.size(); ++i) result[i] = &pointers[i];
  return result;
}
#endif
}

struct CudaJitKernel::Impl {
  mutable source_capture::Token capture;
  CudaJitOptions options;
  std::shared_ptr<CudaContext::Impl> owner;
  std::vector<BufferBinding> bindings;
  mutable CudaTimings times;
  mutable CudaGraphInfo graph_info;
  using Replacement = std::variant<std::span<const float>, std::shared_ptr<const Tensor>>;
  struct Bound {
    std::optional<Replacement> replacement;
    std::optional<std::uint64_t> uploaded_version;
  };
  mutable std::vector<Bound> bound;
  const std::byte *input_data(size_t i) const {
    const auto &r = bound[i].replacement;
    if (!r && !bindings[i].input)
      reject("input binding " + std::to_string(i) + " has no tensor; bind_input() it or use run_device()");
    if (!r) return storage(bindings[i], bindings[i].input);
    if (auto p = std::get_if<std::span<const float>>(&*r)) return std::as_bytes(*p).data();
    return storage(bindings[i], std::get<std::shared_ptr<const Tensor>>(*r));
  }
  const Tensor *input_tensor(size_t i) const {
    const auto &r = bound[i].replacement;
    if (!r) return bindings[i].input.get();
    if (auto t = std::get_if<std::shared_ptr<const Tensor>>(&*r)) return t->get();
    return nullptr;
  }
  void reset_times() const {
    times.allocation_ms = times.upload_ms = times.execution_ms = times.download_ms = 0;
    times.stage_ms.clear();
  }
#if INTELLECT_ENABLE_CUDA
  mutable std::unique_ptr<Executable> executable;
  CUstream stream = nullptr;
  mutable CUevent start = nullptr, stop = nullptr;
  mutable std::vector<CUevent> stage_events;
  struct Limits {
    int grid_x, block_x, shared_bytes_per_block;
  } limits{};
  std::vector<std::string> compiler_options;
  std::vector<size_t> host_sizes;
  mutable Allocations retained_host;
  mutable std::optional<cuda_detail::PinnedBuffer> upload_staging;
  mutable std::optional<cuda_detail::PinnedBuffer> download_staging;
  void check_limits(const Executable &) const;
  std::vector<char> ptx(const std::string &source, CudaTimings &) const;
  CUmodule load(ContextOperation &, const std::vector<char> &ptx) const;
  void resolve(ContextOperation &, Executable &, CUmodule) const;
  void compile_executable(ContextOperation &, Executable &) const;
  void prepare_graph(ContextOperation &, Executable &, std::vector<void *> &) const;
  double execute(ContextOperation &, Executable &, std::vector<void *> &, size_t repetitions = 1,
                 bool batched = false, bool sync_if_untimed = true, bool *synchronized = nullptr) const;
  ~Impl() noexcept {
    if (!owner || (!stream && !start && !stop && stage_events.empty() && retained_host.slots.empty() &&
        !upload_staging && !download_staging &&
        (!executable || (!executable->module && executable->retained_scratch.slots.empty())))) return;
    try {
      ContextOperation operation(owner->state, true);
      auto drained = stream ? cuda_detail::stream_sync(stream) : CUDA_SUCCESS;
      cuda_detail::cleanup_result(drained, operation.state());
      if (drained == CUDA_SUCCESS) {
        retained_host.clear(operation);
        if (upload_staging) upload_staging->clear(operation);
        if (download_staging) download_staging->clear(operation);
      } else {
        retained_host.abandon();
        if (executable) executable->retained_scratch.abandon();
        if (upload_staging) upload_staging->abandon();
        if (download_staging) download_staging->abandon();
      }
      if (executable) executable->retire(operation);
      if (start) cuda_detail::cleanup_result(cuEventDestroy(start), operation.state());
      if (stop) cuda_detail::cleanup_result(cuEventDestroy(stop), operation.state());
      for (auto event : stage_events) cuda_detail::cleanup_result(cuEventDestroy(event), operation.state());
      if (stream) cuda_detail::cleanup_result(cuStreamDestroy(stream), operation.state());
    } catch (...) {
      retained_host.abandon();
      if (executable) executable->retained_scratch.abandon();
      if (upload_staging) upload_staging->abandon();
      if (download_staging) download_staging->abandon();
    }
  }
#endif
};

#if INTELLECT_ENABLE_CUDA
void CudaJitKernel::Impl::check_limits(const Executable &e) const {
  for (const auto &l : e.launches)
    if (l.grid_x > static_cast<unsigned>(limits.grid_x) ||
        l.block_x > static_cast<unsigned>(limits.block_x) ||
        l.shared_bytes > static_cast<unsigned>(limits.shared_bytes_per_block))
      reject("launch " + l.entry_name + " with grid " + std::to_string(l.grid_x) + ", block " +
             std::to_string(l.block_x) + " and shared_bytes " + std::to_string(l.shared_bytes) +
             " exceeds device limits of grid " + std::to_string(limits.grid_x) + ", block " +
             std::to_string(limits.block_x) + " and shared_bytes " +
             std::to_string(limits.shared_bytes_per_block));
}
std::vector<char> CudaJitKernel::Impl::ptx(const std::string &source, CudaTimings &timings) const {
  Program program;
  std::string cache_key;
  std::optional<std::string> cached;
  if (!options.compile_cache_directory.empty()) {
    int major = 0, minor = 0;
    rtc(nvrtcVersion(&major, &minor), "nvrtcVersion");
    cache_key = cuda_detail::ptx_cache_key(source, compiler_options,
                                           major, minor, cuda_detail::cache_fingerprint());
    cached = module_cache::load(options.compile_cache_directory, cache_key);
  }
  timings.nvrtc_cache_hit = cached.has_value();
  timings.nvrtc_ms = 0;
  if (cached) return {cached->begin(), cached->end()};
  auto t = Clock::now();
  rtc(nvrtcCreateProgram(&program.value, source.c_str(), "kernel.cu", 0, nullptr, nullptr),
      "nvrtcCreateProgram");
  std::vector<const char *> opts;
  for (const auto &s : compiler_options) opts.push_back(s.c_str());
  // NVRTC calls this at points through the compile and stops once it returns
  // 1, which it then does at every later call, as NVRTC requires.
  const auto deadline = options.compile_timeout ? t + *options.compile_timeout : Clock::time_point::max();
  if (options.compile_timeout) {
#if CUDA_VERSION >= 12080
    rtc(nvrtcSetFlowCallback(
            program.value,
            [](void *payload, void *) { return Clock::now() >= *static_cast<const Clock::time_point *>(payload) ? 1 : 0; },
            const_cast<Clock::time_point *>(&deadline)),
        "nvrtcSetFlowCallback");
#else
    reject("compile_timeout needs NVRTC 12.8 or later");
#endif
  }
  cuda_detail::test::record_call(cuda_detail::test::DriverCall::Compile);
  auto result = nvrtcCompileProgram(program.value, static_cast<int>(opts.size()), opts.data());
#if CUDA_VERSION >= 12080
  if (result == NVRTC_ERROR_CANCELLED)
    fail("nvrtcCompileProgram: stopped after " + std::to_string(options.compile_timeout->count()) +
         " ms, past the compile_timeout");
#endif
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
  timings.nvrtc_ms = elapsed(t);
  if (!cache_key.empty())
    module_cache::store_bytes(options.compile_cache_directory, cache_key,
                              std::string_view(ptx.data(), ptx.size()));
  return ptx;
}
CUmodule CudaJitKernel::Impl::load(ContextOperation &op, const std::vector<char> &ptx) const {
  char error_log[8192]{};
  CUjit_option jit_opts[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
  void *jit_values[] = {error_log, reinterpret_cast<void *>(sizeof(error_log))};
  cuda_detail::test::record_call(cuda_detail::test::DriverCall::ModuleLoad);
  CUmodule module = nullptr;
  auto loaded = cuModuleLoadDataEx(&module, ptx.data(), 2, jit_opts, jit_values);
  if (loaded != CUDA_SUCCESS) {
    try { check(loaded, "cuModuleLoadDataEx", &op.state()); }
    catch (const std::exception &ex) { fail(std::string(ex.what()) + "\n" + error_log); }
  }
  return module;
}
void CudaJitKernel::Impl::resolve(ContextOperation &op, Executable &e, CUmodule module) const {
  for (const auto &l : e.launches) {
    CUfunction fn;
    auto found = cuModuleGetFunction(&fn, module, l.entry_name.c_str());
    if (found == CUDA_ERROR_NOT_FOUND)
      reject("cuModuleGetFunction: the source defines no extern \"C\" __global__ function " + l.entry_name);
    check(found, "cuModuleGetFunction", &op.state());
    int threads, shared, dynamic;
    check(cuFuncGetAttribute(&threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn), "cuFuncGetAttribute", &op.state());
    check(cuFuncGetAttribute(&shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn), "cuFuncGetAttribute", &op.state());
    check(cuFuncGetAttribute(&dynamic, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, fn), "cuFuncGetAttribute", &op.state());
    if (threads < 0 || shared < 0 || dynamic < 0 ||
        l.block_x > static_cast<unsigned>(threads) || l.shared_bytes > static_cast<unsigned>(dynamic) ||
        static_cast<uint64_t>(shared) + l.shared_bytes > static_cast<unsigned>(limits.shared_bytes_per_block))
      reject("launch " + l.entry_name + " with block " + std::to_string(l.block_x) + " and shared_bytes " +
             std::to_string(l.shared_bytes) + " exceeds loaded-function limits of block " +
             std::to_string(threads) + ", " + std::to_string(dynamic) + " dynamic shared bytes and " +
             std::to_string(shared) + " static shared bytes");
    e.functions.push_back(fn);
  }
}
void CudaJitKernel::Impl::compile_executable(ContextOperation &op, Executable &e) const {
  check_limits(e);
  const auto code = ptx(e.kernel.source, times);
  auto t = Clock::now();
  e.module = load(op, code);
  resolve(op, e, e.module);
  times.module_load_ms = elapsed(t);
}
void CudaJitKernel::Impl::prepare_graph(ContextOperation &op, Executable &e,
                                        std::vector<void *> &args) const {
  std::vector<CUdeviceptr> pointers(args.size());
  for (size_t i = 0; i < args.size(); ++i) pointers[i] = *static_cast<CUdeviceptr *>(args[i]);
  if (e.graph && pointers == e.graph_arguments) return;
  struct Captured {
    CUgraph value = nullptr;
    ~Captured() { if (value) cuGraphDestroy(value); }
  } captured;
  cuda_detail::test::record_call(cuda_detail::test::DriverCall::GraphCapture);
  check(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "cuStreamBeginCapture", &op.state());
  CUresult launched = CUDA_SUCCESS;
  for (size_t i = 0; i < e.functions.size() && launched == CUDA_SUCCESS; ++i) {
    const auto &l = e.launches[i];
    if (cuda_detail::test::fault(cuda_detail::test::FaultPoint::Launch)) {
      launched = CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES; break;
    }
    launched = cuLaunchKernel(e.functions[i], l.grid_x, 1, 1, l.block_x, 1, 1,
                              l.shared_bytes, stream, args.data(), nullptr);
  }
  // Always end the capture so the stream returns to normal operation.
  auto ended = cuStreamEndCapture(stream, &captured.value);
  check(launched, "cuLaunchKernel capture", &op.state());
  check(ended, "cuStreamEndCapture", &op.state());
  CUgraphExecUpdateResultInfo update{};
  bool updated = e.graph && cuGraphExecUpdate(e.graph, captured.value, &update) == CUDA_SUCCESS;
  if (!updated) {
    e.drop_graph(op);
    CUgraphExec fresh = nullptr;
    check(cuGraphInstantiateWithFlags(&fresh, captured.value, 0), "cuGraphInstantiateWithFlags", &op.state());
    e.graph = fresh;
  }
  e.graph_arguments = std::move(pointers);
  ++graph_info.captures;
  if (updated) ++graph_info.updates;
}
double CudaJitKernel::Impl::execute(ContextOperation &op, Executable &e,
                                   std::vector<void *> &args, size_t repetitions,
                                   bool batched, bool sync_if_untimed, bool *synchronized) const {
  const bool graph = !batched && cuda_detail::use_cuda_graphs(options, e.functions.size());
  const bool stages = options.stage_timing;
  const bool measure_timing =
      batched || options.timing || stages || viz::enabled() || source_capture::on_profile != nullptr;
  if (graph) prepare_graph(op, e, args);
  if (measure_timing) {
    if (!start) check(cuEventCreate(&start, CU_EVENT_DEFAULT), "cuEventCreate", &op.state());
    if (!stop) check(cuEventCreate(&stop, CU_EVENT_DEFAULT), "cuEventCreate", &op.state());
    while (stages && stage_events.size() + 1 < e.functions.size()) {
      CUevent event = nullptr;
      check(cuEventCreate(&event, CU_EVENT_DEFAULT), "cuEventCreate", &op.state());
      stage_events.push_back(event);
    }
    check(cuEventRecord(start, stream), "cuEventRecord", &op.state());
  }
  if (graph) {
    if (cuda_detail::test::fault(cuda_detail::test::FaultPoint::Launch))
      check(CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES, "cuGraphLaunch injected", &op.state());
    cuda_detail::test::record_call(cuda_detail::test::DriverCall::GraphLaunch);
    check(cuGraphLaunch(e.graph, stream), "cuGraphLaunch", &op.state());
    ++graph_info.replays;
  }
  for (size_t repetition = 0; !graph && repetition < repetitions; ++repetition)
  for (size_t i = 0; i < e.functions.size(); ++i) {
    const auto &l = e.launches[i];
    if (cuda_detail::test::fault(cuda_detail::test::FaultPoint::Launch))
      check(CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES, "cuLaunchKernel injected", &op.state());
    cuda_detail::test::record_call(cuda_detail::test::DriverCall::Launch);
    check(cuLaunchKernel(e.functions[i], l.grid_x, 1, 1, l.block_x, 1, 1,
                         l.shared_bytes, stream, args.data(), nullptr), "cuLaunchKernel", &op.state());
    if (stages && i + 1 < e.functions.size())
      check(cuEventRecord(stage_events[i], stream), "cuEventRecord", &op.state());
  }
  if (!measure_timing) {
    if (sync_if_untimed) {
      cuda_detail::execution_stream_sync(op, stream);
      if (synchronized) *synchronized = true;
    } else if (synchronized) {
      *synchronized = false;
    }
    return 0.0;
  }
  check(cuEventRecord(stop, stream), "cuEventRecord", &op.state());
  cuda_detail::execution_sync(op, stop);
  if (synchronized) *synchronized = true;
  float ms;
  check(cuEventElapsedTime(&ms, start, stop), "cuEventElapsedTime", &op.state());
  if (stages) {
    times.stage_ms.clear();
    CUevent previous = start;
    for (size_t i = 0; i < e.functions.size(); ++i) {
      CUevent next = i + 1 < e.functions.size() ? stage_events[i] : stop;
      float stage;
      check(cuEventElapsedTime(&stage, previous, next), "cuEventElapsedTime", &op.state());
      times.stage_ms.push_back(stage);
      previous = next;
    }
  }
  return ms;
}
#endif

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
std::vector<std::string> cuda_detail::nvrtc_options(int compute_target) {
  return {"--gpu-architecture=compute_" + std::to_string(compute_target),
          "--fmad=false", "--ftz=false", "--prec-div=true", "--std=c++11"};
}
#if INTELLECT_ENABLE_CUDA
int cuda_detail::nvrtc_compute_target(int capability) {
  int n = 0;
  rtc(nvrtcGetNumSupportedArchs(&n), "nvrtcGetNumSupportedArchs");
  std::vector<int> archs(n);
  rtc(nvrtcGetSupportedArchs(archs.data()), "nvrtcGetSupportedArchs");
  int target = 0;
  for (int a : archs) if (a <= capability) target = std::max(target, a);
  if (!target) fail("NVRTC has no compatible compute target");
  return target;
}
#endif
namespace {
std::optional<int> assumed_driver_version;
}
void cuda_detail::test::assume_driver_version(std::optional<int> version) noexcept {
  assumed_driver_version = version;
}
#if INTELLECT_ENABLE_CUDA
namespace {
std::optional<bool> rejects_ptx_version(CUdevice device) {
  int major = 0, minor = 0;
  check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "cuDeviceGetAttribute");
  check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "cuDeviceGetAttribute");
  std::vector<std::string> options;
  try {
    options = cuda_detail::nvrtc_options(cuda_detail::nvrtc_compute_target(major * 10 + minor));
  } catch (const std::runtime_error &) {
    // A device NVRTC cannot target fails its compiles, not work that compiles nothing.
    return std::nullopt;
  }
  std::vector<const char *> pointers;
  for (const auto &option : options) pointers.push_back(option.c_str());
  Program program;
  rtc(nvrtcCreateProgram(&program.value, "extern \"C\" __global__ void intellect_probe() {}",
                         "probe.cu", 0, nullptr, nullptr), "nvrtcCreateProgram");
  cuda_detail::test::record_call(cuda_detail::test::DriverCall::Compile);
  rtc(nvrtcCompileProgram(program.value, static_cast<int>(pointers.size()), pointers.data()),
      "nvrtcCompileProgram");
  size_t size = 0;
  rtc(nvrtcGetPTXSize(program.value, &size), "nvrtcGetPTXSize");
  std::vector<char> ptx(size);
  rtc(nvrtcGetPTX(program.value, ptx.data()), "nvrtcGetPTX");
  CUcontext context = nullptr;
  if (cuDevicePrimaryCtxRetain(&context, device) != CUDA_SUCCESS) return std::nullopt;
  auto loaded = CUDA_SUCCESS, restored = CUDA_SUCCESS;
  const bool pushed = cuCtxPushCurrent(context) == CUDA_SUCCESS;
  if (pushed) {
    CUmodule module = nullptr;
    loaded = cuModuleLoadData(&module, ptx.data());
    if (module) cuModuleUnload(module);
    CUcontext popped = nullptr;
    restored = cuCtxPopCurrent(&popped);
  }
  cuDevicePrimaryCtxRelease(device);
  check(restored, "cuCtxPopCurrent");
  if (!pushed) return std::nullopt;
  if (loaded == CUDA_ERROR_UNSUPPORTED_PTX_VERSION) return true;
  if (loaded == CUDA_SUCCESS) return false;
  return std::nullopt;
}
}
#endif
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
  int driver = 0, nvrtc_major = 0, nvrtc_minor = 0;
  if (cuDriverGetVersion(&driver) != CUDA_SUCCESS) driver = 0;
  if (assumed_driver_version) driver = *assumed_driver_version;
  if (nvrtcVersion(&nvrtc_major, &nvrtc_minor) != NVRTC_SUCCESS) nvrtc_major = 0;
  if (cuda_detail::driver_predates_nvrtc(driver, nvrtc_major, nvrtc_minor)) {
    // The driver and NVRTC cannot change while the process runs, so a
    // conclusive probe holds for every later call.
    static std::mutex mutex;
    static std::map<int, bool> rejected;
    std::optional<bool> known;
    {
      std::lock_guard lock(mutex);
      if (const auto found = rejected.find(device); found != rejected.end()) known = found->second;
    }
    if (!known) {
      CUdevice handle;
      check(cuDeviceGet(&handle, device), "cuDeviceGet");
      known = rejects_ptx_version(handle);
      std::lock_guard lock(mutex);
      if (known) rejected.emplace(device, *known);
    }
    if (known.value_or(false))
      return {false, cuda_detail::driver_rejects_ptx(driver, nvrtc_major, nvrtc_minor)};
  }
  return {true, ""};
#else
  return {false, "CUDA runtime disabled (INTELLECT_ENABLE_CUDA=0)"};
#endif
}
CudaJitKernel CudaJitKernel::compile(const std::shared_ptr<Tensor> &output,
                                    const GenerateOptions &g, const CudaJitOptions &o,
                                    std::source_location where) {
  source_capture::Site site(where);
  return compile(generate(output, g), o);
}
CudaJitKernel CudaJitKernel::compile_source(CudaSourceKernel source, const CudaJitOptions &options,
                                           std::source_location where) {
  return compile(cuda_detail::source_kernel(std::move(source), "cuda jit"), options, where);
}
CudaJitKernel CudaJitKernel::compile(GeneratedKernel kernel, const CudaJitOptions &options,
                                    std::source_location where) {
  source_capture::Site site(where);
  auto result = compile_impl(std::move(kernel), options, true);
  result.impl->capture.id = source_capture::compiled(result.generated());
  return result;
}
CudaJitKernel CudaJitKernel::compile_impl(GeneratedKernel kernel, const CudaJitOptions &options,
                                        bool standalone_resources, bool load) {
  if (options.graphs == true && options.stage_timing)
    reject("stage timing requires direct launches; disable graphs");
  if (options.compile_timeout && options.compile_timeout->count() <= 0)
    reject("compile_timeout must be positive");
#if INTELLECT_ENABLE_CUDA
  if (options.context && !options.context->impl)
    throw std::logic_error("cuda jit: explicit context was moved from");
  auto access = cuda_detail::prepare_cuda_access(kernel, {options.reuse_scratch});
  if (standalone_resources)
    for (const auto &b : kernel.bindings) if (b.role == BufferRole::Input && b.input) storage(b, b.input);
  auto context = options.context ? *options.context : CudaContext::create(options.device);
  auto p = std::make_unique<Impl>();
  p->owner = context.impl; p->options = options;
  p->bindings = kernel.bindings;
  p->executable = std::make_unique<Executable>(std::move(kernel), access);
  p->bound.resize(p->bindings.size());
  if (p->executable->launches.empty()) {
    std::lock_guard lock(p->owner->state->mutex); p->owner->state->healthy();
    return CudaJitKernel(std::move(p));
  }
  p->host_sizes.resize(p->bindings.size());
  for (size_t i = 0; i < p->bindings.size(); ++i)
    if (p->bindings[i].role != BufferRole::Scratch) p->host_sizes[i] = p->bindings[i].byte_size;
  ContextOperation op(p->owner->state);
  auto attr = [&](CUdevice_attribute a) {
    int value = 0;
    check(cuDeviceGetAttribute(&value, a, op.state().device), "cuDeviceGetAttribute", &op.state());
    return value;
  };
  const int major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
  const int minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
  p->limits = {attr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X),
               std::min(attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X),
                        attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)),
               attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)};
  p->compiler_options = cuda_detail::nvrtc_options(cuda_detail::nvrtc_compute_target(major * 10 + minor));
  if (load) p->compile_executable(op, *p->executable);
  else p->check_limits(*p->executable);
  if (standalone_resources) {
    check(cuStreamCreate(&p->stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate", &op.state());
    p->upload_staging.emplace(p->owner->state);
    p->download_staging.emplace(p->owner->state);
    if (options.timing || options.stage_timing) {
      check(cuEventCreate(&p->start, CU_EVENT_DEFAULT), "cuEventCreate", &op.state());
      check(cuEventCreate(&p->stop, CU_EVENT_DEFAULT), "cuEventCreate", &op.state());
    }
  }
  op.finish(); return CudaJitKernel(std::move(p));
#else
  (void)kernel, (void)standalone_resources, (void)load;
  fail("CUDA runtime disabled (INTELLECT_ENABLE_CUDA=0)");
#endif
}
namespace cuda_detail {
ProgramModule ProgramAccess::compile_program(std::vector<GeneratedKernel> kernels,
                                             const CudaJitOptions &options) {
  if (options.graphs == true || options.stage_timing)
    reject("program modules require fixed direct-launch compilation");
  ProgramModule program;
  program.stages.reserve(kernels.size());
  std::vector<bool> merged;
  for (auto &kernel : kernels) {
    // A hand-written operation's source may hold constants, pragmas or C names
    // that add up or collide in one translation unit, so its stage keeps a
    // module of its own, as a kernel's module holds each such source once.
    const bool own = std::any_of(kernel.plan.stages.begin(), kernel.plan.stages.end(),
                                 [](const auto &stage) { return stage.schedule.kind == ScheduleKind::CudaOp; });
    merged.push_back(!own);
    program.stages.push_back(CudaJitKernel::compile_impl(std::move(kernel), options, false, own));
    program.stages.back().impl->capture.id = source_capture::compiled(program.stages.back().generated());
  }
#if INTELLECT_ENABLE_CUDA
  std::string source;
  const CudaJitKernel::Impl *compiler = nullptr;
  CudaTimings own;
  bool compiled = false, hits = true;
  for (size_t i = 0; i < program.stages.size(); ++i) {
    const auto &stage = *program.stages[i].impl;
    if (stage.executable->launches.empty()) continue;
    compiled = true;
    if (!merged[i]) {
      own.nvrtc_ms += stage.times.nvrtc_ms;
      own.module_load_ms += stage.times.module_load_ms;
      hits &= stage.times.nvrtc_cache_hit;
      continue;
    }
    compiler = &stage;
    source += "namespace intellect_stage_" + std::to_string(i) + " {\n" +
              stage.executable->kernel.source + "\n}\n";
  }
  if (compiler) {
    ContextOperation op(compiler->owner->state);
    const auto code = compiler->ptx(source, program.times);
    const auto loaded = Clock::now();
    program.module = compiler->load(op, code);
    try {
      for (size_t i = 0; i < program.stages.size(); ++i)
        if (merged[i] && !program.stages[i].impl->executable->launches.empty())
          program.stages[i].impl->resolve(op, *program.stages[i].impl->executable, program.module);
      op.finish();
    } catch (...) {
      retain_module(op.state(), program.module);
      throw;
    }
    program.times.module_load_ms = elapsed(loaded);
    hits &= program.times.nvrtc_cache_hit;
  }
  program.times.nvrtc_ms += own.nvrtc_ms;
  program.times.module_load_ms += own.module_load_ms;
  program.times.nvrtc_cache_hit = compiled && hits;
#endif
  return program;
}
std::shared_ptr<ContextState> ProgramAccess::state(const CudaContext &context) {
  if (!context.impl) throw std::logic_error("cuda program: context was moved from");
  return context.impl->state;
}
#if INTELLECT_ENABLE_CUDA
const ScratchAllocationPlan &ProgramAccess::scratch(const CudaJitKernel &kernel) {
  return kernel.checked().executable->access->allocation();
}
std::uint64_t ProgramAccess::capture_id(const CudaJitKernel &kernel) {
  return kernel.checked().capture.id;
}
void ProgramAccess::abandon(CudaJitKernel &kernel) noexcept {
  if (kernel.impl && kernel.impl->executable)
    kernel.impl->executable->module = nullptr;
}
void ProgramAccess::enqueue(const CudaJitKernel &kernel, ContextOperation &op,
                            CUstream stream, std::span<void *> args,
                            std::span<const CUevent> ends, bool capturing) {
  const auto &p = kernel.checked();
  const auto &e = *p.executable;
  if (p.owner->state.get() != &op.state() || args.size() != p.bindings.size() ||
      (!ends.empty() && ends.size() != e.functions.size()))
    throw std::logic_error("cuda program: invalid stage launch resources");
  for (size_t i = 0; i < e.functions.size(); ++i) {
    const auto &l = e.launches[i];
    if (test::fault(test::FaultPoint::Launch))
      check(CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES, "cuLaunchKernel program injected", &op.state());
    if (!capturing) test::record_call(test::DriverCall::Launch);
    check(cuLaunchKernel(e.functions[i], l.grid_x, 1, 1, l.block_x, 1, 1,
                        l.shared_bytes, stream, args.data(), nullptr), "cuLaunchKernel program", &op.state());
    if (!ends.empty())
      check(cuEventRecord(ends[i], stream), "cuEventRecord program stage", &op.state());
  }
}
#endif
}
const GeneratedKernel &CudaJitKernel::generated() const {
#if INTELLECT_ENABLE_CUDA
  return checked().executable->kernel;
#else
  fail("CUDA runtime disabled (INTELLECT_ENABLE_CUDA=0)");
#endif
}
const CudaTimings &CudaJitKernel::timings() const { return checked().times; }
const CudaGraphInfo &CudaJitKernel::graphs() const { return checked().graph_info; }
CudaContext CudaJitKernel::context() const { return CudaContext(checked().owner); }
const CudaScratchInfo &CudaJitKernel::scratch_info() const {
#if INTELLECT_ENABLE_CUDA
  return checked().executable->scratch;
#else
  fail("CUDA runtime disabled (INTELLECT_ENABLE_CUDA=0)");
#endif
}
void CudaJitKernel::bind_input(size_t i, std::span<const float> values) {
  const auto &b = input_binding(checked().bindings, i);
  if (b.storage != StorageType::F32)
    reject("input binding " + std::to_string(i) + " is stored as " + storage_name(b.storage) +
           ", so it takes a Tensor of that storage, not float values");
  if (values.size() != b.numel || (!values.data() && b.numel)) reject("replacement input size or storage is invalid");
  impl->bound[i] = {values};
}
void CudaJitKernel::bind_input(size_t i, std::shared_ptr<const Tensor> input) {
  storage(input_binding(checked().bindings, i), input); impl->bound[i] = {std::move(input)};
}
void CudaJitKernel::reset_inputs() {
  checked(); for (auto &b : impl->bound) if (b.replacement) b = {};
}

void CudaJitKernel::run_into(std::span<float> output) const {
  const auto &p = checked();
  if (source_capture::on_run && !p.capture.sampled) {
    source_capture::on_run(p.capture, this, [](const void *object, std::span<float> values) {
      static_cast<const CudaJitKernel *>(object)->run_into(values);
    }, output);
    return;
  }
  source_capture::Profile profile(source_capture::Kind::Kernel, p.capture.id, p.capture.id);
  run_into_impl(output, 1);
}
void CudaJitKernel::run_batched_into(std::span<float> output, size_t repetitions) const {
  if (source_capture::on_unsupported)
    source_capture::on_unsupported("run_batched_into()");
  const auto &p = checked();
  source_capture::Profile profile(source_capture::Kind::Kernel, p.capture.id, p.capture.id);
  if (repetitions < 1 || repetitions > 1000000)
    reject("batch repetitions must be between 1 and 1000000");
  if (p.options.graphs == true || p.options.stage_timing)
    reject("batched diagnostics require direct launches without stage timing");
  run_into_impl(output, repetitions, true);
}
void CudaJitKernel::run_into_impl(std::span<float> output, size_t repetitions, bool batched) const {
  const auto &p = checked();
  const auto &out = p.bindings.back();
  if (output.size() != out.numel || (!output.data() && out.numel)) reject("output size or storage is invalid");
  std::vector<const std::byte *> inputs(p.bindings.size());
  for (size_t i = 0; i < inputs.size(); ++i) if (p.bindings[i].role == BufferRole::Input) {
    inputs[i] = p.input_data(i);
    if (bytes_overlap(inputs[i], p.bindings[i].byte_size, output.data(), out.byte_size)) reject("output overlaps input");
  }
#if INTELLECT_ENABLE_CUDA
  p.reset_times();
  if (p.executable->launches.empty()) {
    std::lock_guard lock(p.owner->state->mutex); p.owner->state->healthy(); return;
  }
  ContextOperation op(p.owner->state);
  {
    Allocations temporary_host, temporary_scratch;
    RunCleanup cleanup{op, p.stream, temporary_host, temporary_scratch,
                       p.upload_staging ? &*p.upload_staging : nullptr,
                       p.download_staging ? &*p.download_staging : nullptr};
    auto &host = p.options.reuse_device_buffers ? p.retained_host : temporary_host;
    auto t = Clock::now();
    host.allocate(op, p.owner->state, p.host_sizes);
    std::vector<CUdeviceptr> admitted(p.bindings.size());
    for (size_t i = 0; i < admitted.size(); ++i)
      if (p.bindings[i].role != BufferRole::Scratch) admitted[i] = host.slots[i].pointer();
    p.times.allocation_ms = elapsed(t);
    t = Clock::now();
    std::vector<size_t> changed;
    size_t pinned_needed = 0;
    for (size_t i = 0; i < inputs.size(); ++i) if (p.bindings[i].role == BufferRole::Input) {
      const Tensor *tensor = p.input_tensor(i);
      const auto &uploaded = p.bound[i].uploaded_version;
      const size_t bytes = p.bindings[i].byte_size;
      if (!bytes || (p.options.reuse_device_buffers && tensor && uploaded == tensor->version)) continue;
      changed.push_back(i);
      if (bytes <= cuda_detail::max_pinned_upload) {
        const size_t aligned = (bytes + 63u) & ~size_t(63);
        pinned_needed = aligned <= cuda_detail::max_pinned_upload_buffer - pinned_needed
                            ? pinned_needed + aligned
                            : cuda_detail::max_pinned_upload_buffer;
      }
    }
    if (!changed.empty()) {
      for (size_t i : changed) p.bound[i].uploaded_version.reset();
      size_t used = 0;
      bool used_default_stream = false;
      std::vector<const Tensor *> dropped;
      const auto sync_pinned = [&] {
        check(cuda_detail::stream_sync(p.stream), "cuStreamSynchronize upload", &op.state());
        used = 0;
      };
      try {
        for (size_t i : changed) {
          const size_t bytes = p.bindings[i].byte_size;
          const Tensor *tensor = p.input_tensor(i);
          if (bytes <= cuda_detail::max_pinned_upload) {
            const size_t aligned = (bytes + 63u) & ~size_t(63);
            if (used + aligned > p.upload_staging->capacity()) {
              const size_t desired = std::min(
                  cuda_detail::max_pinned_upload_buffer,
                  std::max(aligned, used + pinned_needed));
              if (used) sync_pinned();
              if (desired > p.upload_staging->capacity())
                p.upload_staging->ensure(op, desired, cuda_detail::max_pinned_upload_buffer);
            }
            char *staged = p.upload_staging->data() + used;
            std::memcpy(staged, inputs[i], bytes);
            copy_htod_async(op, admitted[i], staged, bytes, p.stream);
            used += aligned;
            if (p.options.reuse_device_buffers && tensor) tensor_detail::drop_host_pages(*tensor);
          } else {
            // Large uploads bypass single-shot staging so the driver pipelines
            // pageable copies with PCIe DMA; stream 0 syncs before p.stream runs.
            copy_htod(op, admitted[i], inputs[i], bytes);
            used_default_stream = true;
            if (p.options.reuse_device_buffers && tensor) dropped.push_back(tensor);
          }
        }
        if (used_default_stream) {
          check(cuda_detail::stream_sync(nullptr), "cuStreamSynchronize upload", &op.state());
          for (const Tensor *tensor : dropped) tensor_detail::drop_host_pages(*tensor);
        }
      } catch (...) {
        if (used_default_stream)
          cuda_detail::cleanup_result(cuda_detail::stream_sync(nullptr), op.state());
        throw;
      }
    }
    if (p.options.reuse_device_buffers)
      for (size_t i : changed)
        if (const Tensor *tensor = p.input_tensor(i)) p.bound[i].uploaded_version = tensor->version;
    p.times.upload_ms = elapsed(t);
    auto &selected = *p.executable;
    auto &scratch = p.options.reuse_device_buffers ? selected.retained_scratch : temporary_scratch;
    t = Clock::now(); scratch.allocate(op, p.owner->state, selected.access->allocation().slot_bytes);
    auto ptrs = scratch_pointers(p.bindings.size(), selected, scratch);
    for (size_t i = 0; i < ptrs.size(); ++i)
      if (p.bindings[i].role != BufferRole::Scratch) ptrs[i] = admitted[i];
    auto args = arguments(ptrs);
    p.times.allocation_ms += elapsed(t);
    cuda_detail::poison_output_if_testing(op.state(), ptrs.back(), out.byte_size, p.stream);
    cuda_detail::fill_output_if_requested(op.state(), ptrs.back(), out.byte_size, p.stream);
    bool synced = false;
    p.times.execution_ms = p.execute(op, selected, args, repetitions, batched, false, &synced);
    t = Clock::now();
    if (out.byte_size) {
      if (out.byte_size <= cuda_detail::max_pinned_download) {
        p.download_staging->ensure(op, out.byte_size, cuda_detail::max_pinned_download);
        copy_dtoh_async(op, p.download_staging->data(), ptrs.back(), out.byte_size, p.stream);
        if (!synced) cuda_detail::execution_stream_sync(op, p.stream);
        else check(cuda_detail::stream_sync(p.stream), "cuStreamSynchronize download", &op.state());
        std::memcpy(output.data(), p.download_staging->data(), out.byte_size);
      } else {
        if (!synced) cuda_detail::execution_stream_sync(op, p.stream);
        copy_dtoh(op, output.data(), ptrs.back(), out.byte_size);
      }
    } else if (!synced) {
      cuda_detail::execution_stream_sync(op, p.stream);
    }
    p.times.download_ms = elapsed(t);
    cleanup.finish();
  }
  op.finish();
#else
  (void)repetitions;
  (void)batched;
  fail("CUDA runtime disabled (INTELLECT_ENABLE_CUDA=0)");
#endif
}
void CudaJitKernel::run_device(std::span<const CudaDeviceInput> inputs, CudaDeviceBuffer &output) const {
  if (source_capture::on_unsupported)
    source_capture::on_unsupported("run_device()");
  const auto &p = checked();
  source_capture::Profile profile(source_capture::Kind::Kernel, p.capture.id, p.capture.id);
  const auto &out = output.checked();
  std::vector<const CudaDeviceBuffer::Impl *> buffers(p.bindings.size());
  for (const auto &b : p.bindings)
    if (b.storage != StorageType::F32)
      reject("input binding " + std::to_string(b.argument_index) + " is stored as " +
             storage_name(b.storage) + ", and device buffers hold float32; run() it on its tensor");
  for (const auto &input : inputs) {
    input_binding(p.bindings, input.argument_index);
    if (!input.buffer) reject("null device input");
    if (buffers[input.argument_index]) reject("duplicate device input binding");
    buffers[input.argument_index] = &input.buffer->checked();
  }
  auto validate = [&] {
    auto output_descriptor = out.descriptor();
    cuda_detail::validate_device_buffer(p.bindings.back(), output_descriptor, p.owner->state.get(), false);
    for (size_t i = 0; i < buffers.size(); ++i) {
      if (p.bindings[i].role != BufferRole::Input) continue;
      if (!buffers[i]) reject("missing device input binding");
      auto d = buffers[i]->descriptor();
      cuda_detail::validate_device_buffer(p.bindings[i], d, p.owner->state.get(), true);
      if (d.allocation_owner == output_descriptor.allocation_owner ||
          cuda_detail::device_ranges_overlap(d.address, d.byte_size, output_descriptor.address, output_descriptor.byte_size))
        reject("device output overlaps input");
    }
  };
  validate();
#if INTELLECT_ENABLE_CUDA
  p.reset_times();
  if (p.executable->launches.empty()) {
    std::lock_guard lock(p.owner->state->mutex); p.owner->state->healthy(); validate(); return;
  }
  ContextOperation op(p.owner->state); validate();
  {
    Allocations temporary_host, temporary_scratch;
    RunCleanup cleanup{op, p.stream, temporary_host, temporary_scratch};
    std::vector<CUdeviceptr> admitted(p.bindings.size());
    for (size_t i = 0; i < admitted.size(); ++i) if (buffers[i]) admitted[i] = buffers[i]->allocation.pointer();
    admitted.back() = out.allocation.pointer();
    auto &selected = *p.executable;
    auto &scratch = p.options.reuse_device_buffers ? selected.retained_scratch : temporary_scratch;
    auto t = Clock::now(); scratch.allocate(op, p.owner->state, selected.access->allocation().slot_bytes);
    auto ptrs = scratch_pointers(p.bindings.size(), selected, scratch);
    for (size_t i = 0; i < ptrs.size(); ++i) if (buffers[i]) ptrs[i] = admitted[i];
    ptrs.back() = admitted.back();
    for (size_t i = 0; i < scratch.slots.size(); ++i) {
      auto address = static_cast<uint64_t>(scratch.slots[i].pointer());
      auto bytes = selected.access->allocation().slot_bytes[i];
      if (cuda_detail::device_ranges_overlap(address, bytes, ptrs.back(), out.bytes)) reject("scratch overlaps device output");
      for (const auto *buffer : buffers)
        if (buffer && cuda_detail::device_ranges_overlap(address, bytes, buffer->allocation.pointer(), buffer->bytes))
          reject("scratch overlaps device input");
    }
    auto args = arguments(ptrs); p.times.allocation_ms = elapsed(t);
    if (out.bytes) output.impl->ready = false;
    p.times.execution_ms = p.execute(op, selected, args);
    cleanup.finish();
  }
  op.finish(); output.impl->ready = true;
#else
  fail("CUDA runtime disabled (INTELLECT_ENABLE_CUDA=0)");
#endif
}
std::vector<float> CudaJitKernel::run() const {
  std::vector<float> result(checked().bindings.back().numel); run_into(result); return result;
}
