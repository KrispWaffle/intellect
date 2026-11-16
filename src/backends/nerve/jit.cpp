#include "backends/nerve/jit.hpp"
#include "backends/cuda/scratch_plan.hpp"
#include "backends/nerve/device_internal.hpp"
#include "runtime/capture_hooks.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <variant>

namespace {
[[noreturn]] void reject(const std::string &message) { throw std::invalid_argument("nerve: " + message); }
[[noreturn]] void fail(const std::string &message) { throw std::runtime_error("nerve: " + message); }

const BufferBinding &input_binding(const GeneratedKernel &kernel, size_t index) {
  if (index >= kernel.bindings.size() || kernel.bindings[index].role != BufferRole::Input)
    reject("argument " + std::to_string(index) + " is not an input binding");
  return kernel.bindings[index];
}

const float *storage(const BufferBinding &b, const std::shared_ptr<const Tensor> &t) {
  if (!t) reject("input " + std::to_string(b.argument_index) + " must have array storage");
  if (t->shape != b.shape) reject("input " + std::to_string(b.argument_index) + " changed its shape");
  if (!t->has_storage()) reject("input " + std::to_string(b.argument_index) + " has no storage");
  return t->values().data();
}
}

#if INTELLECT_ENABLE_NERVE
#include "backends/nerve/abi.hpp"
#include "backends/nerve/cubin.hpp"
#include <cstring>
#include <nvrtc.h>

using namespace nerve_detail;
namespace qmd = nvidia_abi::qmd;

namespace {
constexpr std::uint64_t qmd_bytes = 0x200; // the descriptor's 0x60 words, 256 aligned
// Constant buffer 0 starts with the driver's parameters, which compiled code
// reads by fixed offset. On Blackwell they run to word 224, and code built
// for sm_120 reads: where shared and stack memory are (two 64 bit addresses
// from word 188), a memory descriptor that libcuda leaves zero too (214),
// blockDim (three words from 216), gridDim (three from 220) and the stack's
// top (223).
constexpr std::uint32_t driver_parameter_bytes = 224 * 4;
constexpr std::uint32_t word_shared_window = 188, word_block_dim = 216, word_grid_dim = 220, word_stack_limit = 223;
constexpr std::uint32_t stack_limit = 0xfffdc0;
// What every thread's stack holds before the kernel's own frame, and what
// shared memory holds before the kernel's own variables.
constexpr std::uint32_t stack_reserved_bytes = 0x240, shared_reserved_bytes = 0x400;
constexpr std::uint32_t max_block = 1024, max_grid = 0x7fffffff;

std::uint64_t round_up(std::uint64_t value, std::uint64_t to) { return (value + to - 1) / to * to; }

void set(std::uint32_t *descriptor, qmd::Field field, std::uint64_t value) {
  const unsigned width = field.high - field.low + 1;
  if (width < 64 && value >> width) fail("a launch needs " + std::to_string(value) + " in a descriptor field of " + std::to_string(width) + " bits");
  for (unsigned bit = field.low; bit <= field.high; ++bit) {
    const std::uint32_t mask = 1u << (bit % 32);
    if ((value >> (bit - field.low)) & 1) descriptor[bit / 32] |= mask;
    else descriptor[bit / 32] &= ~mask;
  }
}

std::vector<std::uint8_t> compile_cubin(const std::string &source, const std::string &target, const std::string &name) {
  struct Program {
    nvrtcProgram value = nullptr;
    ~Program() { if (value) nvrtcDestroyProgram(&value); }
  } program;
  auto rtc = [](nvrtcResult result, const char *call) {
    if (result != NVRTC_SUCCESS) fail(std::string(call) + ": " + nvrtcGetErrorString(result));
  };
  rtc(nvrtcCreateProgram(&program.value, source.c_str(), (name + ".cu").c_str(), 0, nullptr, nullptr), "nvrtcCreateProgram");
  // The CUDA backend's floating-point options, so both run the same arithmetic.
  const std::string architecture = "--gpu-architecture=" + target;
  const char *options[] = {architecture.c_str(), "--fmad=false", "--ftz=false", "--prec-div=true", "--std=c++11"};
  const nvrtcResult compiled = nvrtcCompileProgram(program.value, static_cast<int>(std::size(options)), options);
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
}

struct NerveKernel::Impl {
  GeneratedKernel kernel;
  std::shared_ptr<Device> state;
  std::string what; // "running <name>"
  // Device memory the kernel owns: scratch from compile, inputs and output
  // from the first run_into.
  std::vector<Memory> owned;
  std::vector<std::uint64_t> own;       // by binding: the kernel's buffer, 0 for none
  bool own_inputs_and_output = false;
  // Control memory: the code image, one descriptor and constant buffer 0 per
  // launch, then the commands that start the first descriptor.
  Control control;
  std::uint64_t blocks_at = 0, commands_at = 0, stride = 0;
  struct Arguments {
    std::uint32_t base;
    std::vector<std::uint32_t> offsets; // by binding
  };
  std::vector<Arguments> launches;      // launches with work, in order
  std::vector<std::uint64_t> bound;     // by binding: the address the launches hold
  // The host rewrote memory the GPU may have cached: code or arguments.
  bool stale = true;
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
    state->give_control(control);
  }

  const Tensor *input_tensor(size_t i) const {
    const auto &r = replacements[i];
    if (!r) return kernel.bindings[i].input.get();
    if (auto *t = std::get_if<std::shared_ptr<const Tensor>>(&*r)) return t->get();
    return nullptr;
  }
  const float *input_data(size_t i) const {
    const BufferBinding &b = kernel.bindings[i];
    const auto &r = replacements[i];
    if (!r) return storage(b, b.input);
    if (auto *span = std::get_if<std::span<const float>>(&*r)) return span->data();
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

  // Loads the code and builds the launch chain. Requires the device's mutex.
  void load(const Cubin &cubin) {
    const auto &bindings = kernel.bindings;
    std::vector<const KernelLaunch *> active;
    std::uint32_t stack = 0;
    for (const auto &launch : kernel.launches) {
      if (!launch.grid_x) continue;
      const auto found = cubin.kernels.find(launch.entry_name);
      if (found == cubin.kernels.end()) fail("NVRTC produced no code for " + launch.entry_name);
      const CubinKernel &k = found->second;
      if (k.argument_offsets.size() != bindings.size() || k.argument_base < driver_parameter_bytes)
        fail(launch.entry_name + " does not take one pointer per binding after the driver's parameters");
      // The register file holds 65536 registers, handed out per warp in
      // blocks of 256, four warps at a time.
      const std::uint64_t threads = (65536 / round_up(std::max<std::uint64_t>(k.registers, 1) * 32, 256)) / 4 * 4 * 32;
      if (launch.block_x > max_block || launch.block_x > threads || launch.grid_x > max_grid)
        reject(launch.entry_name + " asks for a launch this GPU cannot run: grid " + std::to_string(launch.grid_x) +
               ", block " + std::to_string(launch.block_x));
      stack = std::max(stack, k.stack_bytes);
      active.push_back(&launch);
    }
    state->need_stack(stack + stack_reserved_bytes);
    allocate_scratch();
    bound = own;

    stride = 0;
    for (const KernelLaunch *launch : active)
      stride = std::max(stride, qmd_bytes + round_up(cubin.kernels.at(launch->entry_name).constant0.size(), 256));
    blocks_at = cubin.image.size();
    commands_at = blocks_at + round_up(stride * active.size(), 256);
    control = state->take_control(commands_at + 64, 4096);
    std::memcpy(control.host, cubin.image.data(), cubin.image.size());
    cubin.relocate(control.host, control.address);

    std::vector<std::uint8_t> blocks(stride * active.size(), 0);
    for (size_t i = 0; i < active.size(); ++i) {
      const KernelLaunch &launch = *active[i];
      const CubinKernel &k = cubin.kernels.at(launch.entry_name);
      const std::uint64_t descriptor_address = control.address + blocks_at + i * stride;
      const std::uint64_t constants_address = descriptor_address + qmd_bytes, code = control.address + k.text_offset;
      std::uint8_t *constants = blocks.data() + i * stride + qmd_bytes;
      std::memcpy(constants, k.constant0.data(), k.constant0.size());
      const std::uint64_t windows[] = {Device::shared_window, Device::stack_window};
      std::memcpy(constants + word_shared_window * 4, windows, sizeof windows);
      const std::uint32_t block_dim[] = {launch.block_x, 1, 1}, grid_dim[] = {launch.grid_x, 1, 1};
      std::memcpy(constants + word_block_dim * 4, block_dim, sizeof block_dim);
      std::memcpy(constants + word_grid_dim * 4, grid_dim, sizeof grid_dim);
      std::memcpy(constants + word_stack_limit * 4, &stack_limit, 4);
      for (size_t a = 0; a < bindings.size(); ++a)
        std::memcpy(constants + k.argument_base + k.argument_offsets[a], &bound[a], 8);
      launches.push_back({k.argument_base, k.argument_offsets});

      const std::uint64_t shared = round_up(std::uint64_t(shared_reserved_bytes) + k.static_shared_bytes + launch.shared_bytes, 128);
      // Each SM offers 32, 64 or 100 KiB of shared memory per block.
      std::uint64_t shared_config = 0;
      for (std::uint64_t kib : {32, 64, 100})
        if (!shared_config && kib * 1024 >= shared) shared_config = kib * 1024 / 4096 + 1;
      if (!shared_config) reject(launch.entry_name + " needs " + std::to_string(shared) + " bytes of shared memory");

      std::vector<std::uint32_t> q(qmd_bytes / 4, 0);
      set(q.data(), qmd::QMD_MAJOR_VERSION, 5);
      set(q.data(), qmd::QMD_TYPE, qmd::QMD_TYPE_GRID_CTA);
      set(q.data(), qmd::QMD_GROUP_ID, 0x3f);
      set(q.data(), qmd::SASS_VERSION, state->sass_version);
      set(q.data(), qmd::API_VISIBLE_CALL_LIMIT, 1);
      set(q.data(), qmd::SAMPLER_INDEX, 1);
      set(q.data(), qmd::BARRIER_COUNT, 1);
      set(q.data(), qmd::REGISTER_COUNT, k.registers);
      set(q.data(), qmd::SHARED_MEMORY_SIZE_SHIFTED7, shared >> 7);
      set(q.data(), qmd::MIN_SM_CONFIG_SHARED_MEM_SIZE, shared_config);
      set(q.data(), qmd::TARGET_SM_CONFIG_SHARED_MEM_SIZE, shared_config);
      set(q.data(), qmd::MAX_SM_CONFIG_SHARED_MEM_SIZE, 0x1a);
      set(q.data(), qmd::SHADER_LOCAL_MEMORY_HIGH_SIZE_SHIFTED4, state->stack_bytes >> 4);
      set(q.data(), qmd::GRID_WIDTH, launch.grid_x);
      set(q.data(), qmd::GRID_HEIGHT, 1);
      set(q.data(), qmd::GRID_DEPTH, 1);
      set(q.data(), qmd::CTA_THREAD_DIMENSION0, launch.block_x);
      set(q.data(), qmd::CTA_THREAD_DIMENSION1, 1);
      set(q.data(), qmd::CTA_THREAD_DIMENSION2, 1);
      set(q.data(), qmd::PROGRAM_ADDRESS_LOWER_SHIFTED4, static_cast<std::uint32_t>(code >> 4));
      set(q.data(), qmd::PROGRAM_ADDRESS_UPPER_SHIFTED4, code >> 36);
      set(q.data(), qmd::PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED, static_cast<std::uint32_t>(code >> 8));
      set(q.data(), qmd::PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED, code >> 40);
      set(q.data(), qmd::PROGRAM_PREFETCH_SIZE, std::min<std::uint64_t>(k.text_bytes >> 8, 0x1ff));
      auto constant_buffer = [&](unsigned index, std::uint64_t address, std::uint64_t bytes) {
        if (index >= qmd::constant_buffers) fail(launch.entry_name + " uses constant buffer " + std::to_string(index));
        set(q.data(), qmd::CONSTANT_BUFFER_ADDR_LOWER_SHIFTED6(index), static_cast<std::uint32_t>(address >> 6));
        set(q.data(), qmd::CONSTANT_BUFFER_ADDR_UPPER_SHIFTED6(index), address >> 38);
        set(q.data(), qmd::CONSTANT_BUFFER_SIZE_SHIFTED4(index), round_up(bytes, 16) >> 4);
        set(q.data(), qmd::CONSTANT_BUFFER_VALID(index), 1);
        set(q.data(), qmd::CONSTANT_BUFFER_INVALIDATE(index), 1);
      };
      constant_buffer(0, constants_address, k.constant0.size());
      for (const CubinConstants &c : cubin.constants) constant_buffer(c.index, control.address + c.offset, c.bytes);
      // A launch reads what earlier launches and the host wrote, so it must
      // not trust the data its SM cached.
      set(q.data(), qmd::INVALIDATE_SHADER_DATA_CACHE, 1);
      if (i + 1 < active.size()) {
        // Finishing this launch starts the next, once its writes are visible
        // to every SM.
        set(q.data(), qmd::CWD_MEMBAR_TYPE, qmd::CWD_MEMBAR_TYPE_L1_MEMBAR);
        set(q.data(), qmd::DEPENDENT_QMD0_POINTER, (descriptor_address + stride) >> 8);
        set(q.data(), qmd::DEPENDENT_QMD0_ACTION, qmd::DEPENDENT_QMD_ACTION_QMD_SCHEDULE);
        set(q.data(), qmd::DEPENDENT_QMD0_PREFETCH, 1);
        set(q.data(), qmd::DEPENDENT_QMD0_ENABLE, 1);
      } else {
        // Finishing the last one tells the host, once its writes are visible
        // outside the GPU too.
        set(q.data(), qmd::CWD_MEMBAR_TYPE, qmd::CWD_MEMBAR_TYPE_L1_SYSMEMBAR);
        set(q.data(), qmd::RELEASE_SEMAPHORE0_ADDR_LOWER, static_cast<std::uint32_t>(state->compute_signal()));
        set(q.data(), qmd::RELEASE_SEMAPHORE0_ADDR_UPPER, state->compute_signal() >> 32);
        set(q.data(), qmd::RELEASE_SEMAPHORE0_PAYLOAD_LOWER, 1);
        set(q.data(), qmd::RELEASE0_STRUCTURE_SIZE, qmd::RELEASE_STRUCTURE_SIZE_SEMAPHORE_ONE_WORD);
        set(q.data(), qmd::RELEASE0_ENABLE, 1);
      }
      std::memcpy(blocks.data() + i * stride, q.data(), qmd_bytes);
    }
    if (!blocks.empty()) std::memcpy(control.host + blocks_at, blocks.data(), blocks.size());

    using namespace nvidia_abi;
    const std::uint32_t commands[] = {
        method_header(SUBCHANNEL_COMPUTE, NVC6C0_INVALIDATE_SHADER_CACHES_NO_WFI, 1), NVC6C0_INVALIDATE_SHADER_CACHES_NO_WFI_ALL,
        method_header(SUBCHANNEL_COMPUTE, NVC6C0_SEND_PCAS_A, 1), static_cast<std::uint32_t>((control.address + blocks_at) >> 8),
        method_header(SUBCHANNEL_COMPUTE, NVC6C0_SEND_SIGNALING_PCAS2_B, 1), NVC6C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_PREFETCH_SCHEDULE};
    std::memcpy(control.host + commands_at, commands, sizeof commands);
  }

  // Runs every launch on the buffers at `addresses`. Requires the device's
  // mutex. Not const: it records what the launches now hold.
  void launch(const std::vector<std::uint64_t> &addresses) {
    for (size_t a = 0; a < addresses.size(); ++a) {
      if (addresses[a] == bound[a]) continue;
      for (size_t i = 0; i < launches.size(); ++i)
        std::memcpy(control.host + blocks_at + i * stride + qmd_bytes + launches[i].base + launches[i].offsets[a], &addresses[a], 8);
      bound[a] = addresses[a];
      stale = true;
    }
    if (launches.empty()) return;
    // The stale commands start two words earlier, with the cache invalidation.
    state->run(control.address + commands_at + (stale ? 0 : 8), stale ? 6 : 4, what);
    stale = false;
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
  impl->what = "running " + impl->kernel.kernel_name;
  impl->replacements.resize(impl->kernel.bindings.size());
  impl->uploads.resize(impl->kernel.bindings.size());
  const Cubin cubin = read_cubin(compile_cubin(impl->kernel.source, impl->state->target, impl->kernel.kernel_name));
  {
    std::lock_guard lock(impl->state->mutex);
    impl->state->healthy();
    impl->load(cubin);
  }
  impl->capture.id = source_capture::compiled(impl->kernel);
  return NerveKernel(std::move(impl));
}

const GeneratedKernel &NerveKernel::generated() const { return checked().kernel; }
NerveContext NerveKernel::context() const { return NerveContext(checked().state); }

void NerveKernel::bind_input(size_t argument_index, std::span<const float> values) {
  const BufferBinding &b = input_binding(checked().kernel, argument_index);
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
  std::vector<const float *> data(bindings.size(), nullptr);
  for (const auto &b : bindings)
    if (b.role == BufferRole::Input && b.numel) data[b.argument_index] = k.input_data(b.argument_index);
  Device &device = *k.state;
  std::lock_guard lock(device.mutex);
  device.healthy();
  k.allocate_inputs_and_output();
  for (const auto &b : bindings) {
    if (b.role != BufferRole::Input || !b.numel) continue;
    const size_t i = b.argument_index;
    const Tensor *tensor = k.input_tensor(i);
    const auto &last = k.uploads[i];
    if (tensor && last.tensor == tensor && last.version == tensor->version) continue;
    k.uploads[i] = {};
    device.upload(k.own[i], data[i], b.byte_size);
    k.uploads[i] = {tensor, tensor ? tensor->version : 0};
  }
  k.launch(k.own);
  if (out.byte_size) device.download(output.data(), k.own.back(), out.byte_size);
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
    const NerveDeviceBuffer::Impl *buffer = buffers[b.argument_index];
    if (!buffer) reject("missing device input binding " + std::to_string(b.argument_index));
    matches(b, *buffer);
    if (buffer->bytes && !buffer->ready) reject("input buffer " + std::to_string(b.argument_index) + " is uninitialized");
    if (buffer == &out) reject("device output overlaps input");
    addresses[b.argument_index] = buffer->memory.address;
  }
  addresses.back() = out.memory.address;
  Device &device = *k.state;
  std::lock_guard lock(device.mutex);
  device.healthy();
  out.ready = false;
  k.launch(addresses);
  out.ready = true;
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
NerveContext NerveKernel::context() const { disabled(); }
void NerveKernel::bind_input(size_t, std::span<const float>) { disabled(); }
void NerveKernel::bind_input(size_t, std::shared_ptr<const Tensor>) { disabled(); }
void NerveKernel::reset_inputs() { disabled(); }
void NerveKernel::run_into(std::span<float>) const { disabled(); }
std::vector<float> NerveKernel::run() const { disabled(); }
void NerveKernel::run_device(std::span<const NerveDeviceInput>, NerveDeviceBuffer &) const { disabled(); }
#endif
