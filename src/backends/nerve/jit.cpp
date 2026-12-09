#include "backends/nerve/jit.hpp"
#include "backends/cuda/access.hpp"
#include "backends/cuda/scratch_plan.hpp"
#include "backends/nerve/device_internal.hpp"
#include "compiler/kernel_internal.hpp"
#include "runtime/capture_hooks.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <variant>

namespace {
[[noreturn]] void fail(const std::string &message) { throw std::runtime_error("nerve: " + message); }
}

#if INTELLECT_ENABLE_NERVE
#include "backends/cuda/nvrtc_cache.hpp"
#include "backends/cuda/runtime_internal.hpp"
#include "backends/nerve/abi.hpp"
#include "backends/nerve/cubin.hpp"
#include "backends/nerve/program_internal.hpp"
#include "runtime/module_cache.hpp"
#include <cstring>
#include <immintrin.h>
#include <nvrtc.h>

using namespace nerve_detail;
namespace qmd = nvidia_abi::qmd;

namespace {
[[noreturn]] void reject(const std::string &message) { throw std::invalid_argument("nerve: " + message); }

const BufferBinding &input_binding(const GeneratedKernel &kernel, size_t index) {
  if (index >= kernel.bindings.size() || kernel.bindings[index].role != BufferRole::Input)
    reject("argument " + std::to_string(index) + " is not an input binding");
  return kernel.bindings[index];
}

const std::byte *storage(const BufferBinding &b, const std::shared_ptr<const Tensor> &t) {
  return kernel_detail::input_bytes(b, t, "nerve", "input").data();
}

void require_float(const BufferBinding &b, const std::string &why) {
  if (b.storage != StorageType::F32)
    reject("input " + std::to_string(b.argument_index) + " is stored as " + storage_name(b.storage) + why);
}

constexpr std::uint32_t libcuda_stack_top = 0xfffdc0;
constexpr std::uint32_t stack_reserved_bytes = 0x240;
constexpr std::uint32_t max_block = 1024, max_grid = 0x7fffffff;
constexpr std::uint64_t warp_threads = 32, register_file = 65536, register_block = 256, warps_per_register_grant = 4;

std::uint64_t round_up(std::uint64_t value, std::uint64_t to) { return (value + to - 1) / to * to; }

void set(std::uint32_t *descriptor, qmd::Field field, std::uint64_t value) {
  const unsigned width = field.high - field.low + 1;
  if (value & ((1ull << field.shift) - 1)) fail("a launch needs " + std::to_string(value) + " in a descriptor field that drops its low bits");
  value >>= field.shift;
  if (width < 64 && value >> width) fail("a launch needs " + std::to_string(value) + " in a descriptor field of " + std::to_string(width) + " bits");
  for (unsigned bit = field.low; bit <= field.high; ++bit) {
    const std::uint32_t mask = 1u << (bit % 32);
    if ((value >> (bit - field.low)) & 1) descriptor[bit / 32] |= mask;
    else descriptor[bit / 32] &= ~mask;
  }
}

void set(std::uint32_t *descriptor, qmd::Split split, std::uint64_t value) {
  const unsigned width = split.lower.high - split.lower.low + 1;
  if (value & ((1ull << split.lower.shift) - 1)) fail("a launch needs a descriptor address with low bits set");
  value >>= split.lower.shift;
  set(descriptor, qmd::Field{split.lower.high, split.lower.low}, value & ((1ull << width) - 1));
  set(descriptor, split.upper, value >> width);
}

void write_driver_parameters(std::uint8_t *constants, const DriverParameters &layout, const KernelLaunch &launch) {
  const std::uint64_t windows[] = {Gpu::shared_window, Gpu::stack_window};
  const std::uint32_t block_dim[] = {launch.block_x, 1, 1}, grid_dim[] = {launch.grid_x, 1, 1};
  std::memcpy(constants + layout.windows_word * 4, windows, sizeof windows);
  std::memcpy(constants + layout.block_dim_word * 4, block_dim, sizeof block_dim);
  std::memcpy(constants + layout.grid_dim_word * 4, grid_dim, sizeof grid_dim);
  std::memcpy(constants + layout.stack_top_word * 4, &libcuda_stack_top, 4);
}

std::uint64_t descriptor_bytes(const qmd::Format &format) { return round_up(format.words * 4, 256); }

void bind_constants(std::uint32_t *descriptor, const qmd::Format &format, unsigned index, std::uint64_t address,
                    std::uint64_t bytes) {
  set(descriptor, format.constant_buffer_addr.at(index), address);
  set(descriptor, format.constant_buffer_size.at(index), round_up(bytes, 16));
  set(descriptor, format.constant_buffer_valid.at(index), 1);
}

// Finishing `descriptor`'s launch starts the one at `next`, whose constant
// buffer 0 the GPU fetches while this launch runs, as libcuda's graph links
// do. Without that, in a chain of distinct kernels holding more than about
// 100 KiB of code, each launch waited about 0.2 us for its constants
// (benchmarks/studies/2026-11-24-nerve-shared-memory-launches.md).
void start_next(std::uint32_t *descriptor, const qmd::Format &format, std::uint64_t next, std::uint64_t next_constants,
                std::uint64_t next_constant_bytes) {
  const std::uint32_t once_every_sm_sees_its_writes = qmd::CWD_MEMBAR_TYPE_L1_MEMBAR;
  set(descriptor, format.cwd_membar_type, once_every_sm_sees_its_writes);
  for (const qmd::Setting &s : format.starts_next) set(descriptor, s.field, s.value);
  set(descriptor, format.dependent_qmd0_pointer, next);
  set(descriptor, format.dependent_qmd0_action, qmd::DEPENDENT_QMD_ACTION_QMD_SCHEDULE);
  set(descriptor, format.dependent_qmd0_prefetch, 1);
  set(descriptor, format.dependent_qmd0_enable, 1);
  bind_constants(descriptor, format, qmd::next_launch_constants, next_constants, next_constant_bytes);
  const qmd::Setting &prefetch = format.constant_buffer_prefetch_post;
  set(descriptor, prefetch.field.at(qmd::next_launch_constants), prefetch.value);
}

void write_when_finished(std::uint32_t *descriptor, const qmd::Release &release, std::uint64_t address, std::uint32_t value,
                         std::uint32_t structure_size) {
  set(descriptor, release.address, address);
  set(descriptor, release.payload_lower, value);
  set(descriptor, release.structure_size, structure_size);
  set(descriptor, release.enable, 1);
}

struct Stamp {
  std::uint32_t payload, unused;
  std::uint64_t ns;
};
static_assert(sizeof(Stamp) == 16);
constexpr std::uint32_t end_payload(size_t launch) { return Gpu::start_stamp_payload + 1 + static_cast<std::uint32_t>(launch); }

void rtc(nvrtcResult result, const char *call) {
  if (result != NVRTC_SUCCESS) fail(std::string(call) + ": " + nvrtcGetErrorString(result));
}

std::vector<std::string> nvrtc_options(std::string_view target) {
  return {"--gpu-architecture=" + std::string(target), "--fmad=false", "--ftz=false", "--prec-div=true", "--std=c++11"};
}

std::vector<std::uint8_t> compile_cubin(const std::string &source, std::string_view target) {
  struct Program {
    nvrtcProgram value = nullptr;
    ~Program() { if (value) nvrtcDestroyProgram(&value); }
  } program;
  rtc(nvrtcCreateProgram(&program.value, source.c_str(), "kernel.cu", 0, nullptr, nullptr), "nvrtcCreateProgram");
  const std::vector<std::string> options = nvrtc_options(target);
  std::vector<const char *> pointers;
  for (const std::string &option : options) pointers.push_back(option.c_str());
  cuda_detail::test::record_call(cuda_detail::test::DriverCall::Compile);
  const nvrtcResult compiled = nvrtcCompileProgram(program.value, static_cast<int>(pointers.size()), pointers.data());
  if (compiled != NVRTC_SUCCESS) {
    size_t log_bytes = 0;
    std::string log;
    if (nvrtcGetProgramLogSize(program.value, &log_bytes) == NVRTC_SUCCESS && log_bytes) {
      log.resize(log_bytes);
      nvrtcGetProgramLog(program.value, log.data());
    }
    fail(std::string("nvrtcCompileProgram: ") + nvrtcGetErrorString(compiled) + "\n" + log);
  }
  size_t bytes = 0;
  rtc(nvrtcGetCUBINSize(program.value, &bytes), "nvrtcGetCUBINSize");
  std::vector<std::uint8_t> cubin(bytes);
  rtc(nvrtcGetCUBIN(program.value, reinterpret_cast<char *>(cubin.data())), "nvrtcGetCUBIN");
  return cubin;
}

std::vector<std::uint8_t> cached_cubin(const std::string &source, std::string_view target,
                                       const std::filesystem::path &cache) {
  if (cache.empty()) return compile_cubin(source, target);
  const std::string key = cubin_cache_key(source, target);
  if (const auto bytes = module_cache::load(cache, key)) return {bytes->begin(), bytes->end()};
  std::vector<std::uint8_t> cubin = compile_cubin(source, target);
  module_cache::store_bytes(cache, key, std::string_view(reinterpret_cast<const char *>(cubin.data()), cubin.size()));
  return cubin;
}
}

std::string nerve_detail::cubin_cache_key(std::string_view source, std::string_view target) {
  int major = 0, minor = 0;
  rtc(nvrtcVersion(&major, &minor), "nvrtcVersion");
  return cuda_detail::ptx_cache_key(source, nvrtc_options(target), major, minor, cuda_detail::cache_fingerprint());
}

namespace nerve_detail {
struct LoadedCubin {
  Cubin cubin;
  std::shared_ptr<Gpu> state;
  Control code;

  ~LoadedCubin() noexcept {
    if (!state) return;
    std::lock_guard lock(state->mutex);
    state->give_control(code);
  }
};
}

struct NerveKernel::Impl {
  GeneratedKernel kernel;
  std::shared_ptr<Gpu> state;
  std::shared_ptr<const LoadedCubin> shared_code;
  std::shared_ptr<const Work> work;
  std::vector<Memory> owned;
  std::vector<std::uint64_t> own;
  bool own_inputs_and_output = false;
  Control control;
  Memory stamps;
  NerveTimings timings;
  std::uint64_t blocks_at = 0, stride = 0;
  struct Arguments {
    std::uint64_t at;
    std::vector<std::uint32_t> offsets;
    std::uint64_t constant_bytes;
  };
  std::vector<Arguments> launches;
  std::vector<std::uint64_t> bound;
  using Replacement = std::variant<std::span<const float>, std::shared_ptr<const Tensor>>;
  std::vector<std::optional<Replacement>> replacements;
  source_capture::Token capture;
  struct Upload {
    const Tensor *tensor = nullptr;
    std::uint64_t version = 0;
  };
  std::vector<Upload> uploads;

  ~Impl() noexcept {
    if (!state) return;
    std::lock_guard lock(state->mutex);
    for (Memory &m : owned) state->release(m);
    state->release(stamps);
    state->give_control(control);
  }

  const Tensor *input_tensor(size_t i) const {
    const auto &r = replacements[i];
    if (!r) return kernel.bindings[i].input.get();
    if (auto *t = std::get_if<std::shared_ptr<const Tensor>>(&*r)) return t->get();
    return nullptr;
  }
  const std::byte *input_data(size_t i) const {
    const BufferBinding &b = kernel.bindings[i];
    const auto &r = replacements[i];
    if (!r && !b.input)
      reject("input binding " + std::to_string(i) + " has no tensor; bind_input() it or use run_device()");
    if (!r) return storage(b, b.input);
    if (auto *span = std::get_if<std::span<const float>>(&*r)) return std::as_bytes(*span).data();
    return storage(b, std::get<std::shared_ptr<const Tensor>>(*r));
  }

  void allocate_scratch() {
    std::vector<cuda_detail::ScratchAccess> accesses;
    for (const auto &launch : kernel.launches)
      if (launch.output_numel) accesses.push_back({launch.destination_buffer, launch.output_numel, launch.read_buffers});
    const auto plan = cuda_detail::plan_scratch(kernel.bindings, std::span<const cuda_detail::ScratchAccess>(accesses));
    std::vector<std::uint64_t> slots;
    for (size_t bytes : plan.slot_bytes) {
      owned.push_back(state->allocate(std::max<size_t>(bytes, 1)));
      slots.push_back(owned.back().address);
    }
    own.assign(kernel.bindings.size(), 0);
    for (const auto &b : kernel.bindings) {
      if (b.role != BufferRole::Scratch || !b.byte_size) continue;
      if (const auto &slot = plan.binding_slots[b.argument_index]) {
        own[b.argument_index] = slots[*slot];
        continue;
      }
      owned.push_back(state->allocate(b.byte_size));
      own[b.argument_index] = owned.back().address;
    }
  }
  void allocate_inputs_and_output() {
    if (own_inputs_and_output) return;
    for (const auto &b : kernel.bindings) {
      if (b.role == BufferRole::Scratch || !b.byte_size) continue;
      owned.push_back(state->allocate(b.byte_size));
      own[b.argument_index] = owned.back().address;
    }
    own_inputs_and_output = true;
  }

  void load(const Cubin *cubin_ptr, bool timed, const Control *shared_code_control = nullptr,
            std::string_view stage_label = {}) {
    const auto &bindings = kernel.bindings;
    const Generation &generation = *state->generation;
    const qmd::Format &format = *generation.descriptor;
    const std::uint64_t qmd_bytes = descriptor_bytes(format);
    const std::uint32_t driver_parameter_bytes = generation.parameters.words * 4;
    std::vector<const KernelLaunch *> active;
    for (const auto &launch : kernel.launches)
      if (launch.grid_x) active.push_back(&launch);
    Work runs{"running " + (stage_label.empty() ? kernel.kernel_name : std::string(stage_label)), {}};
    if (active.empty()) {
      allocate_scratch();
      bound = own;
      work = std::make_shared<const Work>(std::move(runs));
      return;
    }
    const Cubin &cubin = *cubin_ptr;
    std::uint32_t stack = 0;
    for (size_t i = 0; i < active.size(); ++i) {
      const KernelLaunch &launch = *active[i];
      const auto found = cubin.kernels.find(launch.entry_name);
      if (found == cubin.kernels.end())
        reject("the source defines no extern \"C\" __global__ function " + launch.entry_name);
      const CubinKernel &k = found->second;
      if (k.argument_offsets.size() != bindings.size() || k.argument_base < driver_parameter_bytes)
        fail(launch.entry_name + " does not take one pointer per binding after the driver's parameters");
      for (std::uint32_t offset : k.argument_offsets)
        if (std::uint64_t(k.argument_base) + offset + 8 > k.constant0.size())
          fail("puts an argument of " + launch.entry_name + " outside constant buffer 0");
      if (k.max_threads && launch.block_x > k.max_threads)
        reject(launch.entry_name + " takes at most " + std::to_string(k.max_threads) +
               " threads per block by its __launch_bounds__, got block " + std::to_string(launch.block_x));
      const std::uint64_t warps = register_file / round_up(std::max<std::uint64_t>(k.registers, 1) * warp_threads, register_block);
      const std::uint64_t threads = warps / warps_per_register_grant * warps_per_register_grant * warp_threads;
      if (launch.block_x > max_block || launch.block_x > threads || launch.grid_x > max_grid)
        reject(launch.entry_name + " asks for a launch this GPU cannot run: grid " + std::to_string(launch.grid_x) +
               ", block " + std::to_string(launch.block_x));
      stack = std::max(stack, k.stack_bytes);
      std::string name = stage_label.empty()
                             ? launch.entry_name
                             : (active.size() == 1 ? std::string(stage_label) : stage_name(std::string(stage_label), i));
      runs.stages.push_back({std::move(name)});
    }
    state->need_stack(stack + stack_reserved_bytes);
    allocate_scratch();
    bound = own;

    stride = 0;
    for (const KernelLaunch *launch : active)
      stride = std::max(stride, qmd_bytes + round_up(cubin.kernels.at(launch->entry_name).constant0.size(), 256));
    std::uint64_t code_base = 0;
    if (shared_code_control) {
      blocks_at = 0;
      control = state->take_control(stride * active.size(), 256);
      code_base = shared_code_control->address;
    } else {
      blocks_at = cubin.image.size();
      control = state->take_control(blocks_at + stride * active.size(), 4096);
      std::memcpy(control.host, cubin.image.data(), cubin.image.size());
      cubin.relocate(control.host, control.address);
      code_base = control.address;
    }
    if (timed && !active.empty()) stamps = state->allocate_pinned(sizeof(Stamp) * (active.size() + 1));
    for (size_t i = 0; i < active.size(); ++i) {
      const CubinKernel &k = cubin.kernels.at(active[i]->entry_name);
      runs.stages[i].code_address = code_base + k.text_offset;
      runs.stages[i].code_bytes = k.text_bytes;
    }
    work = std::make_shared<const Work>(std::move(runs));

    std::vector<std::uint8_t> blocks(stride * active.size(), 0);
    for (size_t i = 0; i < active.size(); ++i) {
      const KernelLaunch &launch = *active[i];
      const CubinKernel &k = cubin.kernels.at(launch.entry_name);
      const std::uint64_t descriptor_address = control.address + blocks_at + i * stride;
      const std::uint64_t constants_address = descriptor_address + qmd_bytes, code = code_base + k.text_offset;
      std::uint8_t *constants = blocks.data() + i * stride + qmd_bytes;
      std::memcpy(constants, k.constant0.data(), k.constant0.size());
      write_driver_parameters(constants, generation.parameters, launch);
      for (size_t a = 0; a < bindings.size(); ++a)
        std::memcpy(constants + k.argument_base + k.argument_offsets[a], &bound[a], 8);
      launches.push_back({qmd_bytes + k.argument_base, k.argument_offsets, k.constant0.size()});

      const std::uint64_t shared = round_up(std::uint64_t(shared_reserved_bytes) + k.static_shared_bytes + launch.shared_bytes, 128);
      std::uint64_t shared_config = 0;
      for (std::uint64_t kib : qmd::sm_shared_memory_kib)
        if (!shared_config && kib * 1024 >= shared) shared_config = qmd::sm_config_shared_mem_size(kib);
      if (!shared_config) reject(launch.entry_name + " needs " + std::to_string(shared) + " bytes of shared memory");

      std::vector<std::uint32_t> q(qmd_bytes / 4, 0);
      for (const qmd::Setting &s : format.fixed) set(q.data(), s.field, s.value);
      set(q.data(), format.sass_version, state->sass_version);
      set(q.data(), format.register_count, k.registers);
      set(q.data(), format.shared_memory_size, shared);
      set(q.data(), format.min_sm_config_shared_mem_size, shared_config);
      set(q.data(), format.target_sm_config_shared_mem_size, shared_config);
      set(q.data(), format.shader_local_memory_high_size, state->stack_bytes);
      set(q.data(), format.grid_width, launch.grid_x);
      set(q.data(), format.grid_height, 1);
      set(q.data(), format.grid_depth, 1);
      set(q.data(), format.cta_thread_dimension0, launch.block_x);
      set(q.data(), format.cta_thread_dimension1, 1);
      set(q.data(), format.cta_thread_dimension2, 1);
      set(q.data(), format.program_address, code);
      set(q.data(), format.program_prefetch_addr, code);
      set(q.data(), format.program_prefetch_size, std::min<std::uint64_t>(k.text_bytes >> 8, 0x1ff));
      auto constant_buffer = [&](unsigned index, std::uint64_t address, std::uint64_t bytes) {
        if (index >= qmd::constant_buffers || index == qmd::next_launch_constants)
          fail(launch.entry_name + " uses constant buffer " + std::to_string(index));
        bind_constants(q.data(), format, index, address, bytes);
      };
      constant_buffer(0, constants_address, k.constant0.size());
      for (const auto *list : {&cubin.constants, &k.constants})
        for (const CubinConstants &c : *list) constant_buffer(c.index, code_base + c.offset, c.bytes);
      write_when_finished(q.data(), format.release0, state->finished_stages_signal(), static_cast<std::uint32_t>(i + 1),
                          qmd::RELEASE_STRUCTURE_SIZE_SEMAPHORE_ONE_WORD);
      if (i + 1 < active.size()) {
        start_next(q.data(), format, descriptor_address + stride, descriptor_address + stride + qmd_bytes,
                   cubin.kernels.at(active[i + 1]->entry_name).constant0.size());
      } else {
        const std::uint32_t once_the_host_sees_its_writes = qmd::CWD_MEMBAR_TYPE_L1_SYSMEMBAR;
        set(q.data(), format.cwd_membar_type, once_the_host_sees_its_writes);
      }
      // A four-word release writes the GPU's timer after the payload.
      if (stamps.address)
        write_when_finished(q.data(), format.release1, stamps.address + (i + 1) * sizeof(Stamp), end_payload(i),
                            qmd::RELEASE_STRUCTURE_SIZE_SEMAPHORE_FOUR_WORDS);
      std::memcpy(blocks.data() + i * stride, q.data(), qmd_bytes);
    }
    if (!blocks.empty()) std::memcpy(control.host + blocks_at, blocks.data(), blocks.size());
    _mm_sfence();
    state->caches_stale = true;
  }

  void rewrite(size_t a, std::uint64_t address) {
    if (address == bound[a]) return;
    state->drain();
    for (size_t i = 0; i < launches.size(); ++i)
      std::memcpy(control.host + blocks_at + i * stride + launches[i].at + launches[i].offsets[a], &address, 8);
    bound[a] = address;
    state->caches_stale = true;
  }
  void start(const std::shared_ptr<const Work> &runs) const { state->launch(control.address + blocks_at, runs, stamps.address); }
  void clear_stamps() const {
    if (stamps.host) std::memset(stamps.host, 0, sizeof(Stamp) * (launches.size() + 1));
  }
  void launch(const std::vector<std::uint64_t> &addresses) {
    for (size_t a = 0; a < addresses.size(); ++a) rewrite(a, addresses[a]);
    if (launches.empty()) return;
    clear_stamps();
    start(work);
  }
  const volatile Stamp &stamp(size_t slot) const { return reinterpret_cast<const volatile Stamp *>(stamps.host)[slot]; }
  std::uint64_t start_ns() const {
    if (stamp(0).payload != Gpu::start_stamp_payload) fail("the timestamp of the run's start did not land while " + work->what);
    return stamp(0).ns;
  }
  std::uint64_t append_times(std::uint64_t since, std::vector<double> &ms) const {
    for (size_t i = 0; i < launches.size(); ++i) {
      const volatile Stamp &end = stamp(i + 1);
      if (end.payload != end_payload(i)) fail("the timestamp of stage " + work->stages[i].name + " did not land while " + work->what);
      const std::uint64_t ns = end.ns;
      // A launch's end is stamped more coarsely than the run's start.
      ms.push_back(ns > since ? static_cast<double>(ns - since) / 1e6 : 0.0);
      since = std::max(since, ns);
    }
    return since;
  }
  void record_times() {
    if (!stamps.host) return;
    std::vector<double> ms;
    append_times(start_ns(), ms);
    timings.stage_ms = std::move(ms);
  }
};

NerveKernel::NerveKernel(std::unique_ptr<Impl> impl) : impl(std::move(impl)) {}
NerveKernel::~NerveKernel() noexcept = default;
NerveKernel::NerveKernel(NerveKernel &&) noexcept = default;
NerveKernel &NerveKernel::operator=(NerveKernel &&) noexcept = default;

const NerveKernel::Impl &NerveKernel::checked() const {
  if (!impl) throw std::logic_error("nerve: NerveKernel was moved from");
  return *impl;
}

NerveKernel NerveKernel::compile(GeneratedKernel kernel, const NerveOptions &options, std::source_location where) {
  source_capture::Site site(where);
  if (kernel.backend != genType::CUDA) reject("NerveKernel needs a CUDA kernel");
  if (kernel.bindings.empty() || kernel.bindings.back().role != BufferRole::Output) reject("kernel has no output binding");
  auto impl = std::make_unique<Impl>();
  impl->state = options.context ? options.context->checked() : NerveContext::create(options.device).checked();
  impl->kernel = std::move(kernel);
  impl->replacements.resize(impl->kernel.bindings.size());
  impl->uploads.resize(impl->kernel.bindings.size());
  const Cubin cubin = read_cubin(cached_cubin(impl->kernel.source, impl->state->generation->target,
                                              options.compile_cache_directory));
  {
    std::lock_guard lock(impl->state->mutex);
    impl->state->throw_if_poisoned();
    impl->load(&cubin, options.stage_timing);
  }
  impl->capture.id = source_capture::compiled(impl->kernel);
  return NerveKernel(std::move(impl));
}

const GeneratedKernel &NerveKernel::generated() const { return checked().kernel; }
const NerveTimings &NerveKernel::timings() const { return checked().timings; }
NerveContext NerveKernel::context() const { return NerveContext(checked().state); }

void NerveKernel::bind_input(size_t argument_index, std::span<const float> values) {
  const BufferBinding &b = input_binding(checked().kernel, argument_index);
  require_float(b, ", so it takes a Tensor of that storage, not float values");
  if (values.size() != b.numel || (!values.data() && b.numel))
    reject("replacement for input " + std::to_string(argument_index) + " has " + std::to_string(values.size()) +
           " elements, expected " + std::to_string(b.numel));
  impl->replacements[argument_index] = values;
  impl->uploads[argument_index] = {};
}

void NerveKernel::bind_input(size_t argument_index, std::shared_ptr<const Tensor> input) {
  storage(input_binding(checked().kernel, argument_index), input);
  impl->replacements[argument_index] = std::move(input);
  impl->uploads[argument_index] = {};
}

void NerveKernel::reset_inputs() {
  checked();
  for (auto &r : impl->replacements) r.reset();
  for (auto &u : impl->uploads) u = {};
}

void NerveKernel::run_into(std::span<float> output) const {
  checked();
  Impl &k = *impl;
  k.timings.stage_ms.clear();
  if (source_capture::on_run && !k.capture.sampled) {
    source_capture::on_run(k.capture, this,
                           [](const void *object, std::span<float> values) {
                             static_cast<const NerveKernel *>(object)->run_into(values);
                           },
                           output);
    return;
  }
  source_capture::Profile profile(source_capture::Kind::Kernel, k.capture.id, k.capture.id);
  const auto &bindings = k.kernel.bindings;
  const BufferBinding &out = bindings.back();
  if (output.size() != out.numel)
    reject("output span has " + std::to_string(output.size()) + " elements, expected " + std::to_string(out.numel));
  std::vector<const std::byte *> data(bindings.size(), nullptr);
  for (const auto &b : bindings)
    if (b.role == BufferRole::Input && b.numel) data[b.argument_index] = k.input_data(b.argument_index);
  Gpu &device = *k.state;
  std::lock_guard lock(device.mutex);
  device.throw_if_poisoned();
  k.allocate_inputs_and_output();
  for (const auto &b : bindings) {
    if (b.role != BufferRole::Input || !b.numel) continue;
    const size_t i = b.argument_index;
    const Tensor *tensor = k.input_tensor(i);
    const auto &last = k.uploads[i];
    if (tensor && last.tensor == tensor && last.version == tensor->version) continue;
    k.uploads[i] = {};
    device.upload(k.own[i], data[i], b.byte_size);
    if (tensor) tensor_detail::drop_host_pages(*tensor);
    k.uploads[i] = {tensor, tensor ? tensor->version : 0};
  }
  k.launch(k.own);
  device.download(output.data(), k.own.back(), out.byte_size);
  k.record_times();
}

std::vector<float> NerveKernel::run() const {
  std::vector<float> output(checked().kernel.bindings.back().numel);
  run_into(output);
  return output;
}

void NerveKernel::run_device(std::span<const NerveDeviceInput> inputs, NerveDeviceBuffer &output) const {
  if (source_capture::on_unsupported) source_capture::on_unsupported("run_device()");
  checked();
  Impl &k = *impl;
  k.timings.stage_ms.clear();
  source_capture::Profile profile(source_capture::Kind::Kernel, k.capture.id, k.capture.id);
  const auto &bindings = k.kernel.bindings;
  NerveDeviceBuffer::Impl &out = output.checked();
  std::vector<const NerveDeviceBuffer::Impl *> buffers(bindings.size(), nullptr);
  for (const auto &input : inputs) {
    input_binding(k.kernel, input.argument_index);
    if (!input.buffer) reject("null device input");
    if (buffers[input.argument_index]) reject("duplicate device input binding");
    buffers[input.argument_index] = &input.buffer->checked();
  }
  auto matches = [&](const BufferBinding &b, const NerveDeviceBuffer::Impl &buffer) {
    if (buffer.shape != b.shape || buffer.count != b.numel || buffer.bytes != b.byte_size)
      reject("buffer shape, numel or capacity differs from binding " + std::to_string(b.argument_index));
    if (buffer.state != k.state) reject("buffer belongs to another context");
  };
  matches(bindings.back(), out);
  std::vector<std::uint64_t> addresses = k.own;
  for (const auto &b : bindings) {
    if (b.role != BufferRole::Input) continue;
    require_float(b, ", and device buffers hold float32; run() it on its tensor");
    const NerveDeviceBuffer::Impl *buffer = buffers[b.argument_index];
    if (!buffer) reject("missing device input binding " + std::to_string(b.argument_index));
    matches(b, *buffer);
    if (buffer->bytes && !buffer->ready) reject("input buffer " + std::to_string(b.argument_index) + " is uninitialized");
    if (buffer == &out) reject("device output overlaps input");
    addresses[b.argument_index] = buffer->memory.address;
  }
  addresses.back() = out.memory.address;
  Gpu &device = *k.state;
  std::lock_guard lock(device.mutex);
  device.throw_if_poisoned();
  out.ready = false;
  k.launch(addresses);
  out.ready = true;
  if (k.stamps.host) {
    device.drain();
    k.record_times();
  }
}

namespace nerve_detail {
std::shared_ptr<Gpu> ProgramAccess::state(const NerveContext &context) { return context.checked(); }

std::shared_ptr<const LoadedCubin> ProgramAccess::load_cubin(const std::shared_ptr<Gpu> &device,
                                                             const std::string &source,
                                                             const std::filesystem::path &compile_cache_directory) {
  auto loaded = std::make_shared<LoadedCubin>();
  loaded->cubin = read_cubin(cached_cubin(source, device->generation->target, compile_cache_directory));
  loaded->state = device;
  if (!loaded->cubin.image.empty()) {
    std::lock_guard lock(device->mutex);
    device->throw_if_poisoned();
    loaded->code = device->take_control(loaded->cubin.image.size(), 4096);
    std::memcpy(loaded->code.host, loaded->cubin.image.data(), loaded->cubin.image.size());
    loaded->cubin.relocate(loaded->code.host, loaded->code.address);
    _mm_sfence();
    device->caches_stale = true;
  }
  return loaded;
}

NerveKernel ProgramAccess::instantiate(GeneratedKernel kernel, const std::shared_ptr<const LoadedCubin> &loaded,
                                       const NerveOptions &options, std::string_view stage_label) {
  if (kernel.backend != genType::CUDA) reject("NerveKernel needs a CUDA kernel");
  if (kernel.bindings.empty() || kernel.bindings.back().role != BufferRole::Output) reject("kernel has no output binding");
  auto impl = std::make_unique<NerveKernel::Impl>();
  impl->state = options.context ? options.context->checked() : NerveContext::create(options.device).checked();
  impl->shared_code = loaded;
  impl->kernel = std::move(kernel);
  impl->replacements.resize(impl->kernel.bindings.size());
  impl->uploads.resize(impl->kernel.bindings.size());
  {
    std::lock_guard lock(impl->state->mutex);
    impl->state->throw_if_poisoned();
    impl->load(loaded ? &loaded->cubin : nullptr, options.stage_timing, loaded ? &loaded->code : nullptr, stage_label);
  }
  impl->capture.id = source_capture::compiled(impl->kernel);
  return NerveKernel(std::move(impl));
}

bool ProgramAccess::has_launches(const NerveKernel &kernel) { return !kernel.impl->launches.empty(); }

const std::vector<Work::Stage> &ProgramAccess::stages(const NerveKernel &kernel) { return kernel.impl->work->stages; }

void ProgramAccess::link(NerveKernel &kernel, std::uint32_t offset, const NerveKernel *next) {
  NerveKernel::Impl &k = *kernel.impl;
  const qmd::Format &format = *k.state->generation->descriptor;
  std::vector<std::uint32_t> q(format.words);
  for (size_t i = 0; i < k.launches.size(); ++i) {
    std::uint8_t *descriptor = k.control.host + k.blocks_at + i * k.stride;
    std::memcpy(q.data(), descriptor, q.size() * 4);
    if (next && i + 1 == k.launches.size()) {
      const NerveKernel::Impl &n = *next->impl;
      const std::uint64_t first = n.control.address + n.blocks_at;
      start_next(q.data(), format, first, first + descriptor_bytes(format), n.launches.front().constant_bytes);
    }
    write_when_finished(q.data(), format.release0, k.state->finished_stages_signal(), static_cast<std::uint32_t>(offset + i + 1),
                        qmd::RELEASE_STRUCTURE_SIZE_SEMAPHORE_ONE_WORD);
    std::memcpy(descriptor, q.data(), q.size() * 4);
  }
  _mm_sfence();
  k.state->caches_stale = true;
}

void ProgramAccess::rewrite(NerveKernel &kernel, size_t argument, std::uint64_t address) {
  kernel.impl->rewrite(argument, address);
}

void ProgramAccess::run(const NerveKernel &first, const std::shared_ptr<const Work> &work) { first.impl->start(work); }

void ProgramAccess::clear_stamps(const NerveKernel &kernel) { kernel.impl->clear_stamps(); }

std::uint64_t ProgramAccess::start_ns(const NerveKernel &kernel) { return kernel.impl->start_ns(); }

std::uint64_t ProgramAccess::append_times(const NerveKernel &kernel, std::uint64_t since, std::vector<double> &ms) {
  return kernel.impl->append_times(since, ms);
}

std::uint64_t ProgramAccess::capture_id(const NerveKernel &kernel) { return kernel.impl->capture.id; }
}
#else
namespace {
[[noreturn]] void disabled() { fail("built without Nerve support (INTELLECT_ENABLE_NERVE=0)"); }
}
struct NerveKernel::Impl {
  GeneratedKernel kernel;
};
NerveKernel::NerveKernel(std::unique_ptr<Impl> impl) : impl(std::move(impl)) {}
NerveKernel::~NerveKernel() noexcept = default;
NerveKernel::NerveKernel(NerveKernel &&) noexcept = default;
NerveKernel &NerveKernel::operator=(NerveKernel &&) noexcept = default;
const NerveKernel::Impl &NerveKernel::checked() const {
  if (!impl) throw std::logic_error("nerve: NerveKernel was moved from");
  return *impl;
}
NerveKernel NerveKernel::compile(GeneratedKernel, const NerveOptions &, std::source_location) { disabled(); }
const GeneratedKernel &NerveKernel::generated() const { return checked().kernel; }
const NerveTimings &NerveKernel::timings() const { disabled(); }
NerveContext NerveKernel::context() const { disabled(); }
void NerveKernel::bind_input(size_t, std::span<const float>) { disabled(); }
void NerveKernel::bind_input(size_t, std::shared_ptr<const Tensor>) { disabled(); }
void NerveKernel::reset_inputs() { disabled(); }
void NerveKernel::run_into(std::span<float>) const { disabled(); }
std::vector<float> NerveKernel::run() const { disabled(); }
void NerveKernel::run_device(std::span<const NerveDeviceInput>, NerveDeviceBuffer &) const { disabled(); }
#endif

NerveKernel NerveKernel::compile_source(CudaSourceKernel source, const NerveOptions &options,
                                        std::source_location where) {
  return compile(cuda_detail::source_kernel(std::move(source), "nerve"), options, where);
}
