#include "backends/cuda/jit.hpp"
#include "runtime/capture_hooks.hpp"
#include "backends/cuda/access.hpp"
#include "backends/cuda/driver_version.hpp"
#include "backends/cuda/runtime_internal.hpp"
#include "backends/cuda/program_internal.hpp"
#include "backends/cuda/tune_cache.hpp"
#include "backends/cuda/nvrtc_cache.hpp"
#include "backends/cuda/tune_test.hpp"
#include "backends/cuda/render.hpp"
#include "compiler/kernel_internal.hpp"
#include "runtime/module_cache.hpp"
#include "support/memory.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <map>
#include <optional>
#include <stdexcept>
#include <variant>

#if INTELLECT_ENABLE_CUDA
#include "cuda_tune_build.hpp"
#include <nvrtc.h>
#endif

namespace cuda_detail::test {
struct ScopedTuneProbe::Impl {
  struct Advance { TuneCheckpoint point; size_t remaining; double ms; };
  TuneCounters counts;
  std::vector<Advance> advances;
  size_t compile_failure = 0, sample = 0;
  bool mismatch = false;
  double clock_ms = 0;
  std::optional<std::array<double, 6>> durations;
};
namespace { thread_local ScopedTuneProbe *tune_probe = nullptr; }
ScopedTuneProbe::ScopedTuneProbe() {
  if (tune_probe) throw std::logic_error("cuda tune probe: nested scope");
  impl = std::make_unique<Impl>(); tune_probe = this;
}
ScopedTuneProbe::~ScopedTuneProbe() noexcept { tune_probe = nullptr; }
TuneCounters ScopedTuneProbe::counters() const noexcept { return impl->counts; }
void ScopedTuneProbe::advance_clock(TuneCheckpoint point, std::chrono::milliseconds ms,
                                    size_t occurrence) {
  if (point >= TuneCheckpoint::Count || ms.count() < 0 || !occurrence)
    throw std::invalid_argument("cuda tune probe: invalid clock checkpoint");
  impl->advances.push_back({point, occurrence, static_cast<double>(ms.count())});
}
void ScopedTuneProbe::fail_candidate_compile(size_t occurrence) {
  if (!occurrence) throw std::invalid_argument("cuda tune probe: zero occurrence");
  impl->compile_failure = occurrence;
}
void ScopedTuneProbe::force_mismatch() { impl->mismatch = true; }
void ScopedTuneProbe::sample_durations(const std::array<double, 6> &v) {
  impl->durations = v; impl->sample = 0;
}
struct TuneProbeAccess {
  static void count(uint64_t TuneCounters::*field) noexcept {
    if (tune_probe) ++(tune_probe->impl->counts.*field);
  }
  static void module(int delta) noexcept {
    if (!tune_probe) return;
    auto &c = tune_probe->impl->counts;
    if (delta > 0) ++c.live_modules;
    else if (c.live_modules) --c.live_modules;
    c.peak_modules = std::max(c.peak_modules, c.live_modules);
  }
  static void storage(size_t bytes, bool add) noexcept {
    if (!tune_probe) return;
    auto &c = tune_probe->impl->counts;
    if (add) c.live_trial_bytes += bytes;
    else c.live_trial_bytes -= bytes;
    c.peak_trial_bytes = std::max(c.peak_trial_bytes, c.live_trial_bytes);
  }
  static void host(size_t bytes) noexcept {
    if (tune_probe) tune_probe->impl->counts.host_staging_bytes = bytes;
  }
  static double clock() noexcept { return tune_probe ? tune_probe->impl->clock_ms : 0; }
  static void checkpoint(TuneCheckpoint point) noexcept {
    if (!tune_probe) return;
    auto &p = *tune_probe->impl;
    ++p.counts.checkpoints[static_cast<size_t>(point)];
    for (auto &a : p.advances)
      if (a.point == point && a.remaining && !--a.remaining) p.clock_ms += a.ms;
  }
  static bool compile_failure() noexcept {
    if (!tune_probe || !tune_probe->impl->compile_failure) return false;
    if (--tune_probe->impl->compile_failure) return false;
    ++tune_probe->impl->counts.injected_compile_failures; return true;
  }
  static bool mismatch() noexcept {
    if (!tune_probe || !tune_probe->impl->mismatch) return false;
    tune_probe->impl->mismatch = false;
    ++tune_probe->impl->counts.forced_mismatches; return true;
  }
  static double sample(double real, bool tile) noexcept {
    if (!tune_probe) return real;
    auto &p = *tune_probe->impl;
    size_t i = p.sample++;
    if (i < 6) p.counts.sample_tiled[i] = tile;
    return p.durations && i < 6 ? (*p.durations)[i] : real;
  }
};
void record_module_unload() noexcept { TuneProbeAccess::module(-1); }
}
#define TUNE_COUNT(field) cuda_detail::test::TuneProbeAccess::count(&cuda_detail::test::TuneCounters::field)
#define TUNE_MODULE(delta) cuda_detail::test::TuneProbeAccess::module(delta)
#define TUNE_STORAGE(bytes, add) cuda_detail::test::TuneProbeAccess::storage(bytes, add)
#define TUNE_HOST(bytes) cuda_detail::test::TuneProbeAccess::host(bytes)
#define TUNE_POINT(budget, point) (budget).checkpoint(cuda_detail::test::TuneCheckpoint::point)

#if INTELLECT_ENABLE_CUDA
const std::string &cuda_detail::cache_fingerprint() {
  static const std::string build = std::string(cuda_tune_host_build) + ';' + cuda_tune_sources;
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
using cuda_detail::CudaTuneCandidate;
using cuda_detail::ScratchAllocationPlan;
using cuda_detail::plan_scratch;
using cuda_detail::validate_scratch_plan;
constexpr const char *unresolved_cleanup = "unreleased CUDA resources on context";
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
struct BudgetExpired {};
struct Budget {
  Clock::time_point start = Clock::now();
  double limit, offset = 0;
  CudaTuneInfo &info;
  Budget(double ms, CudaTuneInfo &i) : limit(ms), info(i) {
    offset = cuda_detail::test::TuneProbeAccess::clock();
  }
  double duration() const noexcept {
    double ms = elapsed(start);
    ms += cuda_detail::test::TuneProbeAccess::clock() - offset;
    return ms;
  }
  bool expired() noexcept {
    info.elapsed_ms = duration();
    if (info.elapsed_ms >= limit) info.budget_exceeded = true;
    return info.budget_exceeded;
  }
  void checkpoint(cuda_detail::test::TuneCheckpoint point) {
    cuda_detail::test::TuneProbeAccess::checkpoint(point);
    if (expired()) throw BudgetExpired{};
  }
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
  bool finished = false;
  ~RunCleanup() noexcept {
    if (finished) return;
    auto drained = cuda_detail::stream_sync(stream);
    cuda_detail::cleanup_result(drained, operation.state());
    if (drained == CUDA_SUCCESS) release();
    else { host.abandon(); scratch.abandon(); }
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
void copy_dtod(ContextOperation &op, CUdeviceptr dst, CUdeviceptr src, size_t bytes) {
  if (!bytes) return;
  cuda_detail::test::record_call(cuda_detail::test::DriverCall::DtoD);
  auto r = cuMemcpyDtoD(dst, src, bytes);
  if (r == CUDA_SUCCESS) cuda_detail::test::record_transfer(cuda_detail::test::DriverCall::DtoD, bytes);
  check(r, "cuMemcpyDtoD", &op.state());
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
      module = nullptr; TUNE_MODULE(-1);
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
  std::shared_ptr<const cuda_detail::CudaAccessPlan> requested_access;
  mutable CudaTimings times;
  mutable CudaTuneInfo tune;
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
  mutable std::array<std::unique_ptr<Executable>, 2> deferred_cleanup;
  CUstream stream = nullptr;
  CUevent start = nullptr, stop = nullptr;
  mutable std::vector<CUevent> stage_events;
  cuda_detail::CudaTuneIdentity identity{};
  std::vector<std::string> compiler_options;
  std::optional<cuda_detail::CudaSemanticKey> key;
  std::vector<size_t> host_sizes;
  mutable Allocations retained_host;
  void check_limits(const Executable &) const;
  std::vector<char> ptx(const std::string &source, Budget *, CudaTimings *) const;
  CUmodule load(ContextOperation &, const std::vector<char> &ptx, Budget *) const;
  void resolve(ContextOperation &, Executable &, CUmodule, Budget *) const;
  void compile_executable(ContextOperation &, Executable &, Budget *, CudaTimings *) const;
  void prepare_graph(ContextOperation &, Executable &, std::vector<void *> &) const;
  double execute(ContextOperation &, Executable &, std::vector<void *> &, Budget * = nullptr,
                 size_t repetitions = 1) const;
  void maybe_tune(ContextOperation &, const std::vector<CUdeviceptr> &) const;
  ~Impl() noexcept {
    if (!owner || (!stream && !start && !stop && stage_events.empty() && retained_host.slots.empty() &&
        (!executable || (!executable->module && executable->retained_scratch.slots.empty())) &&
        !deferred_cleanup[0] && !deferred_cleanup[1])) return;
    try {
      ContextOperation operation(owner->state, true);
      auto drained = stream ? cuda_detail::stream_sync(stream) : CUDA_SUCCESS;
      cuda_detail::cleanup_result(drained, operation.state());
      if (drained == CUDA_SUCCESS) retained_host.clear(operation);
      else {
        retained_host.abandon();
        if (executable) executable->retained_scratch.abandon();
      }
      if (executable) executable->retire(operation);
      for (auto &e : deferred_cleanup) if (e) {
        e->retire(operation); --operation.state().deferred_modules;
      }
      if (start) cuda_detail::cleanup_result(cuEventDestroy(start), operation.state());
      if (stop) cuda_detail::cleanup_result(cuEventDestroy(stop), operation.state());
      for (auto event : stage_events) cuda_detail::cleanup_result(cuEventDestroy(event), operation.state());
      if (stream) cuda_detail::cleanup_result(cuStreamDestroy(stream), operation.state());
    } catch (...) {
      retained_host.abandon();
      if (executable) executable->retained_scratch.abandon();
    }
  }
#endif
};

#if INTELLECT_ENABLE_CUDA
static void point(Budget *budget) {
  if (budget && budget->expired()) throw BudgetExpired{};
}
void CudaJitKernel::Impl::check_limits(const Executable &e) const {
  const auto max_block = std::min(identity.max_block_x, identity.max_threads_per_block);
  for (const auto &l : e.launches)
    if (l.grid_x > static_cast<unsigned>(identity.max_grid_x) ||
        l.block_x > static_cast<unsigned>(max_block) ||
        l.shared_bytes > static_cast<unsigned>(identity.max_shared_bytes_per_block))
      reject("launch " + l.entry_name + " with grid " + std::to_string(l.grid_x) + ", block " +
             std::to_string(l.block_x) + " and shared_bytes " + std::to_string(l.shared_bytes) +
             " exceeds device limits of grid " + std::to_string(identity.max_grid_x) + ", block " +
             std::to_string(max_block) + " and shared_bytes " +
             std::to_string(identity.max_shared_bytes_per_block));
}
std::vector<char> CudaJitKernel::Impl::ptx(const std::string &source, Budget *budget,
                                           CudaTimings *initial) const {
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
  if (initial) {
    initial->nvrtc_cache_hit = cached.has_value();
    initial->nvrtc_ms = 0;
  }
  if (cached) return {cached->begin(), cached->end()};
  auto t = Clock::now();
  rtc(nvrtcCreateProgram(&program.value, source.c_str(), "kernel.cu", 0, nullptr, nullptr),
      "nvrtcCreateProgram");
  point(budget);
  std::vector<const char *> opts;
  for (const auto &s : compiler_options) opts.push_back(s.c_str());
  cuda_detail::test::record_call(cuda_detail::test::DriverCall::Compile);
  auto result = nvrtcCompileProgram(program.value, static_cast<int>(opts.size()), opts.data());
  point(budget);
  size_t log_size = 0;
  rtc(nvrtcGetProgramLogSize(program.value, &log_size), "nvrtcGetProgramLogSize"); point(budget);
  std::string log(log_size, '\0');
  rtc(nvrtcGetProgramLog(program.value, log.data()), "nvrtcGetProgramLog"); point(budget);
  if (result != NVRTC_SUCCESS)
    fail(std::string("nvrtcCompileProgram: ") + nvrtcGetErrorString(result) + "\n" + log);
  size_t size = 0;
  rtc(nvrtcGetPTXSize(program.value, &size), "nvrtcGetPTXSize"); point(budget);
  std::vector<char> ptx(size);
  rtc(nvrtcGetPTX(program.value, ptx.data()), "nvrtcGetPTX"); point(budget);
  if (initial) initial->nvrtc_ms = elapsed(t);
  if (!cache_key.empty())
    module_cache::store_bytes(options.compile_cache_directory, cache_key,
                              std::string_view(ptx.data(), ptx.size()));
  return ptx;
}
CUmodule CudaJitKernel::Impl::load(ContextOperation &op, const std::vector<char> &ptx,
                                   Budget *budget) const {
  char error_log[8192]{};
  CUjit_option jit_opts[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
  void *jit_values[] = {error_log, reinterpret_cast<void *>(sizeof(error_log))};
  point(budget);
  cuda_detail::test::record_call(cuda_detail::test::DriverCall::ModuleLoad);
  CUmodule module = nullptr;
  auto loaded = cuModuleLoadDataEx(&module, ptx.data(), 2, jit_opts, jit_values);
  if (loaded != CUDA_SUCCESS) {
    try { check(loaded, "cuModuleLoadDataEx", &op.state()); }
    catch (const std::exception &ex) { fail(std::string(ex.what()) + "\n" + error_log); }
  }
  return module;
}
void CudaJitKernel::Impl::resolve(ContextOperation &op, Executable &e, CUmodule module,
                                  Budget *budget) const {
  point(budget);
  for (const auto &l : e.launches) {
    CUfunction fn;
    auto found = cuModuleGetFunction(&fn, module, l.entry_name.c_str());
    if (found == CUDA_ERROR_NOT_FOUND)
      reject("cuModuleGetFunction: the source defines no extern \"C\" __global__ function " + l.entry_name);
    check(found, "cuModuleGetFunction", &op.state());
    point(budget);
    int threads, shared, dynamic;
    check(cuFuncGetAttribute(&threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn), "cuFuncGetAttribute", &op.state());
    point(budget);
    check(cuFuncGetAttribute(&shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn), "cuFuncGetAttribute", &op.state());
    point(budget);
    check(cuFuncGetAttribute(&dynamic, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, fn), "cuFuncGetAttribute", &op.state());
    point(budget);
    if (threads < 0 || shared < 0 || dynamic < 0 ||
        l.block_x > static_cast<unsigned>(threads) || l.shared_bytes > static_cast<unsigned>(dynamic) ||
        static_cast<uint64_t>(shared) + l.shared_bytes > static_cast<unsigned>(identity.max_shared_bytes_per_block))
      reject("launch " + l.entry_name + " with block " + std::to_string(l.block_x) + " and shared_bytes " +
             std::to_string(l.shared_bytes) + " exceeds loaded-function limits of block " +
             std::to_string(threads) + ", " + std::to_string(dynamic) + " dynamic shared bytes and " +
             std::to_string(shared) + " static shared bytes");
    e.functions.push_back(fn);
  }
}
void CudaJitKernel::Impl::compile_executable(ContextOperation &op, Executable &e,
                                           Budget *budget, CudaTimings *initial) const {
  if (budget) TUNE_POINT(*budget, BeforeCompile);
  check_limits(e);
  point(budget);
  if (budget) {
    if (tune.extra_compiles >= 2) fail("candidate compile limit");
    ++tune.extra_compiles; TUNE_COUNT(candidate_compiles);
    if (cuda_detail::test::TuneProbeAccess::compile_failure()) fail("candidate compile injected");
  }
  const auto code = ptx(e.kernel.source, budget, initial);
  auto t = Clock::now();
  e.module = load(op, code, budget);
  TUNE_MODULE(1);
  resolve(op, e, e.module, budget);
  if (initial) initial->module_load_ms = elapsed(t);
  if (budget) TUNE_POINT(*budget, AfterCompile);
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
                                   std::vector<void *> &args, Budget *budget, size_t repetitions) const {
  auto point = [&] { if (budget && budget->expired()) throw BudgetExpired{}; };
  bool graph = options.graphs && !budget;
  bool stages = options.stage_timing && !budget;
  if (graph) prepare_graph(op, e, args);
  while (stages && stage_events.size() + 1 < e.functions.size()) {
    CUevent event = nullptr;
    check(cuEventCreate(&event, CU_EVENT_DEFAULT), "cuEventCreate", &op.state());
    stage_events.push_back(event);
  }
  point(); check(cuEventRecord(start, stream), "cuEventRecord", &op.state()); point();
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
    point();
    check(cuLaunchKernel(e.functions[i], l.grid_x, 1, 1, l.block_x, 1, 1,
                         l.shared_bytes, stream, args.data(), nullptr), "cuLaunchKernel", &op.state());
    if (stages && i + 1 < e.functions.size())
      check(cuEventRecord(stage_events[i], stream), "cuEventRecord", &op.state());
    point();
  }
  point(); check(cuEventRecord(stop, stream), "cuEventRecord", &op.state()); point();
  point(); cuda_detail::execution_sync(op, stop); point();
  float ms;
  point(); check(cuEventElapsedTime(&ms, start, stop), "cuEventElapsedTime", &op.state()); point();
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
  if (options.tune.budget.count() < 0 || options.tune.budget.count() > 5000)
    reject("tuning budget must be between 0 and 5000 milliseconds");
  if (options.graphs && options.stage_timing)
    reject("stage timing requires direct launches; disable graphs");
#if INTELLECT_ENABLE_CUDA
  if (options.context && !options.context->impl)
    throw std::logic_error("cuda jit: explicit context was moved from");
  auto access = cuda_detail::prepare_cuda_access(kernel,
      cuda_detail::CudaAccessRequest{options.reuse_scratch, options.tune.enabled});
  if (standalone_resources)
    for (const auto &b : kernel.bindings) if (b.role == BufferRole::Input && b.input) storage(b, b.input);
  auto context = options.context ? *options.context : CudaContext::create(options.device);
  auto p = std::make_unique<Impl>();
  p->owner = context.impl; p->options = options;
  p->bindings = kernel.bindings; p->requested_access = access;
  p->executable = std::make_unique<Executable>(std::move(kernel), access);
  p->bound.resize(p->bindings.size());
  if (options.tune.enabled) {
    p->tune.state = access->tuning_eligible() ? CudaTuneState::Pending : CudaTuneState::Skipped;
    if (p->tune.state == CudaTuneState::Skipped) p->tune.reason = "ineligible or unverified source";
  }
  if (p->executable->launches.empty()) {
    std::lock_guard lock(p->owner->state->mutex); p->owner->state->healthy();
    return CudaJitKernel(std::move(p));
  }
  p->host_sizes.resize(p->bindings.size());
  for (size_t i = 0; i < p->bindings.size(); ++i)
    if (p->bindings[i].role != BufferRole::Scratch) p->host_sizes[i] = p->bindings[i].byte_size;
  ContextOperation op(p->owner->state);
  auto &id = p->identity;
  auto attr = [&](int &value, CUdevice_attribute a) {
    check(cuDeviceGetAttribute(&value, a, op.state().device), "cuDeviceGetAttribute", &op.state());
  };
  attr(id.compute_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
  attr(id.compute_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
  attr(id.max_grid_x, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X);
  attr(id.max_block_x, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X);
  attr(id.max_threads_per_block, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK);
  attr(id.max_shared_bytes_per_block, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK);
  id.compute_target = cuda_detail::nvrtc_compute_target(id.compute_major * 10 + id.compute_minor);
  p->compiler_options = cuda_detail::nvrtc_options(id.compute_target);
  if (p->tune.state == CudaTuneState::Pending) {
    CUuuid uuid;
    check(cuDeviceGetUuid(&uuid, op.state().device), "cuDeviceGetUuid", &op.state());
    std::memcpy(id.device_uuid.data(), uuid.bytes, id.device_uuid.size());
    id.nvrtc_options = p->compiler_options; id.reuse_scratch = options.reuse_scratch;
    p->key = access->tuning_key(id);
    if (!p->key) { p->tune.state = CudaTuneState::Skipped; p->tune.reason = "semantic key admission limit"; }
  }
  bool compiled = false;
  if (p->key && op.state().unresolved()) {
    p->tune.state = CudaTuneState::Fallback; p->tune.reason = unresolved_cleanup;
  } else if (p->key) {
    TUNE_COUNT(cache_lookups);
    if (auto decision = cuda_detail::cuda_tune_cache().find(*p->key)) {
      std::unique_ptr<Executable> selected;
      auto cached_start = Clock::now();
      bool compile_started = false;
      try {
        auto code = access->candidate(decision->candidate, p->executable->kernel.kernel_name,
                                      options.reuse_scratch);
        selected = std::make_unique<Executable>(std::move(code.generated), std::move(code.access));
        compile_started = true;
        p->compile_executable(op, *selected, nullptr, &p->times);
        p->executable.swap(selected);
        p->tune.state = CudaTuneState::CacheHit; p->tune.reason = "validated cached decision";
        TUNE_COUNT(cache_hits); TUNE_COUNT(publications); compiled = true;
      } catch (const std::exception &e) {
        auto unloaded = selected ? selected->clear(op) : CUDA_SUCCESS;
        if (unloaded != CUDA_SUCCESS) {
          p->deferred_cleanup[0].swap(selected); ++op.state().deferred_modules;
        }
        check(unloaded, "cuModuleUnload cached selection", &op.state());
        auto drained = cuda_detail::stream_sync(nullptr);
        check(drained, "cuStreamSynchronize cached selection", &op.state());
        op.state().healthy();
        cuda_detail::cuda_tune_cache().erase(*p->key);
        p->tune.state = compile_started ? CudaTuneState::Fallback : CudaTuneState::Pending;
        p->tune.reason = e.what();
        if (compile_started) {
          p->tune.extra_compiles = 1; p->tune.elapsed_ms = elapsed(cached_start);
          TUNE_COUNT(candidate_compiles);
        }
      }
    }
  }
  if (!compiled && load) p->compile_executable(op, *p->executable, nullptr, &p->times);
  if (!load) p->check_limits(*p->executable);
  if (standalone_resources) {
    check(cuStreamCreate(&p->stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate", &op.state());
    check(cuEventCreate(&p->start, CU_EVENT_DEFAULT), "cuEventCreate", &op.state());
    check(cuEventCreate(&p->stop, CU_EVENT_DEFAULT), "cuEventCreate", &op.state());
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
  if (options.tune.enabled || options.graphs || options.stage_timing)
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
    const auto code = compiler->ptx(source, nullptr, &program.times);
    const auto loaded = Clock::now();
    program.module = compiler->load(op, code, nullptr);
    try {
      for (size_t i = 0; i < program.stages.size(); ++i)
        if (merged[i] && !program.stages[i].impl->executable->launches.empty())
          program.stages[i].impl->resolve(op, *program.stages[i].impl->executable, program.module, nullptr);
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
const CudaTuneInfo &CudaJitKernel::tuning() const { return checked().tune; }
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

#if INTELLECT_ENABLE_CUDA
namespace {
constexpr size_t tune_storage_limit = 64 * 1024 * 1024;
constexpr size_t guard_bytes = 64;
constexpr uint8_t guard_value = 0xa5;
struct TuneAdmission : std::runtime_error { using std::runtime_error::runtime_error; };
void add_storage(size_t &total, size_t n) {
  if (n > tune_storage_limit - total) throw TuneAdmission("workspace admission limit");
  total += n;
}
size_t guarded_size(size_t n) {
  if (!n) return 0;
  if (n > tune_storage_limit - 2 * guard_bytes) throw TuneAdmission("workspace admission limit");
  return n + 2 * guard_bytes;
}
bool same_mapping(const ScratchAllocationPlan &a, const ScratchAllocationPlan &b) {
  return a.binding_slots == b.binding_slots && a.slot_bytes == b.slot_bytes;
}
bool output_equal(const uint8_t *a, const uint8_t *b, size_t bytes) {
  for (size_t i = 0; i < bytes; i += sizeof(uint32_t)) {
    uint32_t x, y;
    std::memcpy(&x, a + i, 4); std::memcpy(&y, b + i, 4);
    auto nan = [](uint32_t n) { return (n & 0x7fffffffU) > 0x7f800000U; };
    if (x != y && !(nan(x) && nan(y))) return false;
  }
  return true;
}
struct TrialWorkspace {
  Allocations allocations;
  std::vector<size_t> sizes;
  std::vector<std::optional<size_t>> inputs;
  std::vector<std::vector<uint8_t>> expected_inputs;
  size_t reference = 0, candidate = 0, device_bytes = 0, allocated_bytes = 0, host_bytes = 0;
  std::array<std::vector<size_t>, 3> scratch;
  std::vector<uint8_t> staging, expected_output;
  size_t add(size_t bytes) {
    auto index = sizes.size(); sizes.push_back(bytes);
    add_storage(device_bytes, guarded_size(bytes)); return index;
  }
  CUdeviceptr pointer(size_t i) const {
    return sizes[i] ? allocations.slots[i].pointer() + guard_bytes : 0;
  }
  CUresult clear(ContextOperation &op, bool drained) noexcept {
    auto released = CUDA_SUCCESS;
    if (drained) released = allocations.clear(op); else allocations.abandon();
    TUNE_STORAGE(allocated_bytes, false);
    device_bytes = allocated_bytes = 0;
    std::vector<cuda_detail::DeviceAllocation>().swap(allocations.slots);
    std::vector<size_t>().swap(sizes);
    std::vector<std::optional<size_t>>().swap(inputs);
    std::vector<std::vector<uint8_t>>().swap(expected_inputs);
    for (auto &s : scratch) std::vector<size_t>().swap(s);
    std::vector<uint8_t>().swap(staging);
    std::vector<uint8_t>().swap(expected_output);
    TUNE_HOST(0);
    return released;
  }
};
}
void CudaJitKernel::Impl::maybe_tune(ContextOperation &op,
                                   const std::vector<CUdeviceptr> &admitted) const {
  if (tune.state != CudaTuneState::Pending) return;
  tune.state = CudaTuneState::Fallback;
  tune.reason = "tuning attempt incomplete";
  if (!options.tune.budget.count()) {
    tune.reason = "zero tuning budget"; return;
  }
  if (op.state().unresolved()) {
    tune.reason = unresolved_cleanup; return;
  }
  Budget budget(static_cast<double>(options.tune.budget.count()), tune);
  std::optional<cuda_detail::CudaTuneLease> lease;
  std::array<std::unique_ptr<Executable>, 2> candidates;
  struct CandidateCleanup {
    ContextOperation &op;
    CUstream stream;
    std::array<std::unique_ptr<Executable>, 2> &candidates, &deferred;
    ~CandidateCleanup() noexcept {
      for (const auto &c : candidates) if (c && c->module) {
        cuda_detail::cleanup_result(cuda_detail::stream_sync(stream), op.state());
        cuda_detail::cleanup_result(cuda_detail::stream_sync(nullptr), op.state());
        break;
      }
      for (auto &c : candidates) if (c) {
        c->clear(op);
        if (c->module) for (auto &slot : deferred) if (!slot) {
          slot.swap(c); ++op.state().deferred_modules; break;
        }
        if (c && c->module) { cuda_detail::retain_module(op.state(), c->module); c->module = nullptr; }
      }
    }
  } candidate_cleanup{op, stream, candidates, deferred_cleanup};
  std::array<Executable *, 2> chosen{};
  std::array<bool, 2> reuse_requested{};
  TrialWorkspace workspace;
  bool completed = false;
  std::exception_ptr generation_error;
  std::string measured_reason;
  size_t winner = 0;
  double scalar_ms = 0, tile_ms = 0;
  try {
    TUNE_POINT(budget, Begin);
    lease = cuda_detail::cuda_tune_cache().try_begin(*key, identity.device_uuid);
    if (!lease) throw TuneAdmission("device busy or decision already published");
    TUNE_COUNT(reservations);
    auto distinct = plan_scratch(bindings, std::nullopt);
    validate_scratch_plan(bindings, std::nullopt, distinct);
    size_t pre_device = 0, pre_host = 0, max_staging = 0;
    for (const auto &b : bindings) {
      if (b.role == BufferRole::Input) {
        add_storage(pre_device, guarded_size(b.byte_size)); add_storage(pre_host, b.byte_size);
        max_staging = std::max(max_staging, guarded_size(b.byte_size));
      }
    }
    for (size_t n : distinct.slot_bytes) {
      for (size_t i = 0; i < 3; ++i) add_storage(pre_device, guarded_size(n));
      max_staging = std::max(max_staging, guarded_size(n));
    }
    auto output_bytes = bindings.back().byte_size;
    add_storage(pre_device, guarded_size(output_bytes)); add_storage(pre_device, guarded_size(output_bytes));
    add_storage(pre_host, output_bytes);
    max_staging = std::max(max_staging, guarded_size(output_bytes));
    add_storage(pre_host, max_staging);
    if (executable->launches.size() > 64) throw TuneAdmission("launch admission limit");
    for (size_t i = 0; i < 2; ++i) {
      TUNE_POINT(budget, BeforeGeneration); TUNE_COUNT(generations);
      cuda_detail::CudaCandidateCode code;
      try {
        code = requested_access->candidate(i ? CudaTuneCandidate::Tiled : CudaTuneCandidate::Scalar,
                                           executable->kernel.kernel_name, options.reuse_scratch);
      } catch (const cuda_detail::CudaSourceLimit &) { throw; }
        catch (const std::logic_error &) { generation_error = std::current_exception(); throw; }
      TUNE_POINT(budget, AfterGeneration);
      if (code.generated.launches.size() > 64) throw TuneAdmission("launch admission limit");
      reuse_requested[i] = code.matches_requested;
      candidates[i] = std::make_unique<Executable>(std::move(code.generated), std::move(code.access));
      if (reuse_requested[i]) {
        candidates[i]->functions = executable->functions;
        chosen[i] = executable.get();
      } else {
        chosen[i] = candidates[i].get();
        compile_executable(op, *chosen[i], &budget, nullptr);
      }
    }
    workspace.inputs.resize(bindings.size());
    workspace.expected_inputs.resize(bindings.size());
    size_t max_bytes = 0;
    for (size_t i = 0; i < bindings.size(); ++i) if (bindings[i].role == BufferRole::Input) {
      workspace.inputs[i] = workspace.add(bindings[i].byte_size);
      add_storage(workspace.host_bytes, bindings[i].byte_size);
    }
    workspace.reference = workspace.add(output_bytes);
    workspace.candidate = workspace.add(output_bytes);
    std::array<const ScratchAllocationPlan *, 3> mappings{
        &distinct, &chosen[0]->access->allocation(), &chosen[1]->access->allocation()};
    for (size_t m = 0; m < 3; ++m)
      for (size_t n : mappings[m]->slot_bytes) workspace.scratch[m].push_back(workspace.add(n));
    for (size_t n : workspace.sizes) max_bytes = std::max(max_bytes, guarded_size(n));
    add_storage(workspace.host_bytes, output_bytes); add_storage(workspace.host_bytes, max_bytes);
    TUNE_POINT(budget, BeforeAllocate);
    workspace.staging.resize(max_bytes); workspace.expected_output.resize(output_bytes);
    for (size_t i = 0; i < bindings.size(); ++i) if (workspace.inputs[i])
      workspace.expected_inputs[i].resize(bindings[i].byte_size);
    TUNE_POINT(budget, AfterAllocate);
    std::vector<size_t> allocation_sizes;
    for (size_t n : workspace.sizes) allocation_sizes.push_back(guarded_size(n));
    workspace.allocations.slots.reserve(allocation_sizes.size());
    TUNE_HOST(workspace.host_bytes);
    for (size_t n : allocation_sizes) {
      TUNE_POINT(budget, BeforeAllocate);
      workspace.allocations.slots.emplace_back(owner->state);
      workspace.allocations.slots.back().allocate(op, n);
      workspace.allocated_bytes += n; TUNE_STORAGE(n, true);
      TUNE_POINT(budget, AfterAllocate);
    }
    auto dtoh = [&](void *dst, CUdeviceptr src, size_t n) {
      TUNE_POINT(budget, BeforeSnapshot); copy_dtoh(op, dst, src, n); TUNE_POINT(budget, AfterSnapshot);
    };
    auto htod = [&](CUdeviceptr dst, const void *src, size_t n) {
      TUNE_POINT(budget, BeforeSnapshot); copy_htod(op, dst, src, n);
      check(cuda_detail::stream_sync(nullptr), "cuStreamSynchronize trial upload", &op.state());
      TUNE_POINT(budget, AfterSnapshot);
    };
    auto dtod = [&](CUdeviceptr dst, CUdeviceptr src, size_t n) {
      TUNE_POINT(budget, BeforeSnapshot); copy_dtod(op, dst, src, n);
      check(cuda_detail::stream_sync(nullptr), "cuStreamSynchronize trial snapshot", &op.state());
      TUNE_POINT(budget, AfterSnapshot);
    };
    for (size_t i = 0; i < bindings.size(); ++i) if (workspace.inputs[i]) {
      dtod(workspace.pointer(*workspace.inputs[i]), admitted[i], bindings[i].byte_size);
      dtoh(workspace.expected_inputs[i].data(), workspace.pointer(*workspace.inputs[i]), bindings[i].byte_size);
    }
    auto reset = [&] {
      std::fill(workspace.staging.begin(), workspace.staging.end(), guard_value);
      for (size_t i = 0; i < workspace.sizes.size(); ++i)
        htod(workspace.allocations.slots[i].pointer(), workspace.staging.data(), guarded_size(workspace.sizes[i]));
      for (size_t i = 0; i < bindings.size(); ++i) if (workspace.inputs[i])
        dtod(workspace.pointer(*workspace.inputs[i]), admitted[i], bindings[i].byte_size);
    };
    auto trial_pointers = [&](size_t m, bool reference) {
      std::vector<CUdeviceptr> ptrs(bindings.size());
      for (size_t i = 0; i < bindings.size(); ++i) {
        if (workspace.inputs[i]) ptrs[i] = workspace.pointer(*workspace.inputs[i]);
        if (mappings[m]->binding_slots[i])
          ptrs[i] = workspace.pointer(workspace.scratch[m][*mappings[m]->binding_slots[i]]);
      }
      ptrs.back() = workspace.pointer(reference ? workspace.reference : workspace.candidate);
      return ptrs;
    };
    auto guards_and_inputs = [&] {
      for (size_t i = 0; i < workspace.sizes.size(); ++i) {
        size_t bytes = workspace.sizes[i];
        if (!bytes) continue;
        dtoh(workspace.staging.data(), workspace.allocations.slots[i].pointer(), guarded_size(bytes));
        for (size_t g = 0; g < guard_bytes; ++g)
          if (workspace.staging[g] != guard_value ||
              workspace.staging[guard_bytes + bytes + g] != guard_value)
            throw TuneAdmission("trial guard mismatch");
      }
      for (size_t i = 0; i < bindings.size(); ++i) if (workspace.inputs[i]) {
        size_t bytes = bindings[i].byte_size;
        dtoh(workspace.staging.data(), workspace.pointer(*workspace.inputs[i]), bytes);
        if (bytes && std::memcmp(workspace.staging.data(), workspace.expected_inputs[i].data(), bytes))
          throw TuneAdmission("trial input preservation mismatch");
      }
    };
    auto validation = [&](size_t which, size_t mapping, bool reference) {
      reset();
      auto ptrs = trial_pointers(mapping, reference); auto args = arguments(ptrs);
      TUNE_POINT(budget, BeforeValidation);
      ++tune.validation_runs; TUNE_COUNT(validation_runs); TUNE_COUNT(trial_executions);
      execute(op, *chosen[which], args, &budget);
      TUNE_POINT(budget, AfterValidation);
      guards_and_inputs();
      dtoh(workspace.staging.data(), ptrs.back(), output_bytes);
      if (reference) {
        if (output_bytes) std::memcpy(workspace.expected_output.data(), workspace.staging.data(), output_bytes);
      } else if (!output_equal(workspace.expected_output.data(), workspace.staging.data(), output_bytes))
        throw TuneAdmission("trial output mismatch");
      if (!reference && cuda_detail::test::TuneProbeAccess::mismatch())
        throw TuneAdmission("trial output mismatch injected");
    };
    validation(0, 0, true); validation(1, 0, false);
    for (size_t i = 0; i < 2; ++i)
      if (!same_mapping(distinct, *mappings[i+1])) validation(i, i+1, false);
    reset();
    for (size_t i = 0; i < 2; ++i) {
      auto ptrs = trial_pointers(i+1, false); auto args = arguments(ptrs);
      TUNE_POINT(budget, BeforeWarmup); TUNE_COUNT(warmups); TUNE_COUNT(trial_executions);
      execute(op, *chosen[i], args, &budget); TUNE_POINT(budget, AfterWarmup);
    }
    std::array<std::array<double, 3>, 2> samples{};
    for (size_t round = 0; round < 3; ++round) for (size_t order = 0; order < 2; ++order) {
      size_t i = round == 1 ? order : 1 - order;
      auto ptrs = trial_pointers(i+1, false); auto args = arguments(ptrs);
      TUNE_POINT(budget, BeforeSample); TUNE_COUNT(samples); TUNE_COUNT(trial_executions);
      double ms = execute(op, *chosen[i], args, &budget);
      ms = cuda_detail::test::TuneProbeAccess::sample(ms, i == 1);
      TUNE_POINT(budget, AfterSample);
      if (!std::isfinite(ms) || ms < 0) throw TuneAdmission("invalid trial duration");
      samples[i][round] = ms;
    }
    guards_and_inputs();
    for (auto &values : samples) std::sort(values.begin(), values.end());
    scalar_ms = samples[0][1]; tile_ms = samples[1][1];
    winner = scalar_ms > 0 && tile_ms <= scalar_ms * 0.99 ? 1 : 0;
    tune.measurements = {{false, scalar_ms, 3}, {true, tile_ms, 3}};
    measured_reason = "validated median comparison";
    completed = true;
  } catch (const BudgetExpired &) { tune.reason = "tuning budget exceeded"; }
    catch (const std::exception &e) { tune.reason = e.what(); }
    catch (...) { tune.reason = "optional tuning failure"; }
  cuda_detail::test::TuneProbeAccess::checkpoint(cuda_detail::test::TuneCheckpoint::BeforeCleanup);
  budget.expired();
  auto drained = cuda_detail::stream_sync(stream);
  cuda_detail::cleanup_result(drained, op.state());
  auto dma = cuda_detail::stream_sync(nullptr);
  cuda_detail::cleanup_result(dma, op.state());
  auto released = workspace.clear(op, drained == CUDA_SUCCESS && dma == CUDA_SUCCESS);
  if (released != CUDA_SUCCESS) tune.reason = "trial workspace release failed";
  if (drained != CUDA_SUCCESS || dma != CUDA_SUCCESS || released != CUDA_SUCCESS ||
      op.state().poisoned || budget.expired()) completed = false;
  CUresult unload_result = CUDA_SUCCESS;
  for (size_t i = 0; i < candidates.size(); ++i)
    if (candidates[i] && (!completed || i != winner)) {
      auto r = candidates[i]->clear(op);
      if (unload_result == CUDA_SUCCESS) unload_result = r;
      if (r == CUDA_SUCCESS) candidates[i].reset();
    }
  cuda_detail::test::TuneProbeAccess::checkpoint(cuda_detail::test::TuneCheckpoint::AfterCleanup);
  if (budget.expired() || unload_result != CUDA_SUCCESS) completed = false;
  if (!completed) tune.measurements.clear();
  check(drained, "cuStreamSynchronize tuning cleanup", &op.state());
  check(dma, "cuStreamSynchronize tuning DMA cleanup", &op.state());
  check(released, "cuMemFree tuning workspace", &op.state());
  check(unload_result, "cuModuleUnload tuning candidate", &op.state());
  op.state().healthy();
  if (completed) {
    cuda_detail::CudaTuneDecision decision{
        winner ? CudaTuneCandidate::Tiled : CudaTuneCandidate::Scalar, scalar_ms, tile_ms};
    tune.elapsed_ms = budget.duration();
    if (reuse_requested[winner]) {
      candidates[winner]->module = executable->module;
      executable->module = nullptr;
    }
    executable.swap(candidates[winner]);
    tune.state = CudaTuneState::Measured; tune.reason.swap(measured_reason);
    TUNE_COUNT(publications);
    for (auto &candidate : candidates) if (candidate) {
      check(candidate->clear(op), "cuModuleUnload requested fallback", &op.state());
      candidate.reset();
    }
    op.state().healthy();
    cuda_detail::cuda_tune_cache().publish(*lease, decision);
  } else {
    for (auto &candidate : candidates) if (candidate) {
      check(candidate->clear(op), "cuModuleUnload unused candidate", &op.state());
      candidate.reset();
    }
    op.state().healthy();
    tune.measurements.clear();
    if (tune.budget_exceeded) tune.reason = "tuning budget exceeded";
  }
  if (!completed) tune.elapsed_ms = budget.duration();
  if (generation_error) std::rethrow_exception(generation_error);
}
#endif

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
  if (p.options.graphs || p.options.stage_timing || p.options.tune.enabled)
    reject("batched diagnostics require direct launches without stage timing or autotuning");
  run_into_impl(output, repetitions);
}
void CudaJitKernel::run_into_impl(std::span<float> output, size_t repetitions) const {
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
  for (auto &e : p.deferred_cleanup) if (e) {
    check(e->clear(op), "cuModuleUnload deferred cleanup", &op.state());
    e.reset(); --op.state().deferred_modules;
  }
  {
    Allocations temporary_host, temporary_scratch;
    RunCleanup cleanup{op, p.stream, temporary_host, temporary_scratch};
    auto &host = p.options.reuse_device_buffers ? p.retained_host : temporary_host;
    auto t = Clock::now();
    host.allocate(op, p.owner->state, p.host_sizes);
    std::vector<CUdeviceptr> admitted(p.bindings.size());
    for (size_t i = 0; i < admitted.size(); ++i)
      if (p.bindings[i].role != BufferRole::Scratch) admitted[i] = host.slots[i].pointer();
    p.times.allocation_ms = elapsed(t);
    t = Clock::now();
    std::vector<size_t> changed;
    try {
      for (size_t i = 0; i < inputs.size(); ++i) if (p.bindings[i].role == BufferRole::Input) {
        const Tensor *tensor = p.input_tensor(i);
        auto &uploaded = p.bound[i].uploaded_version;
        if (!p.bindings[i].byte_size ||
            (p.options.reuse_device_buffers && tensor && uploaded == tensor->version)) continue;
        uploaded.reset();
        copy_htod(op, admitted[i], inputs[i], p.bindings[i].byte_size);
        if (p.options.reuse_device_buffers && tensor) tensor_detail::drop_host_pages(*tensor);
        changed.push_back(i);
      }
      // Pageable HtoD can return before default-stream DMA completes.
      if (!changed.empty())
        check(cuda_detail::stream_sync(nullptr), "cuStreamSynchronize upload", &op.state());
    } catch (...) { cuda_detail::cleanup_result(cuda_detail::stream_sync(nullptr), op.state()); throw; }
    if (p.options.reuse_device_buffers)
      for (size_t i : changed)
        if (const Tensor *tensor = p.input_tensor(i)) p.bound[i].uploaded_version = tensor->version;
    p.times.upload_ms = elapsed(t);
    p.maybe_tune(op, admitted);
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
    p.times.execution_ms = p.execute(op, selected, args, nullptr, repetitions);
    t = Clock::now(); copy_dtoh(op, output.data(), ptrs.back(), out.byte_size);
    p.times.download_ms = elapsed(t);
    cleanup.finish();
  }
  op.finish();
#else
  (void)repetitions;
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
  for (auto &e : p.deferred_cleanup) if (e) {
    check(e->clear(op), "cuModuleUnload deferred cleanup", &op.state());
    e.reset(); --op.state().deferred_modules;
  }
  {
    Allocations temporary_host, temporary_scratch;
    RunCleanup cleanup{op, p.stream, temporary_host, temporary_scratch};
    std::vector<CUdeviceptr> admitted(p.bindings.size());
    for (size_t i = 0; i < admitted.size(); ++i) if (buffers[i]) admitted[i] = buffers[i]->allocation.pointer();
    admitted.back() = out.allocation.pointer();
    p.maybe_tune(op, admitted);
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
