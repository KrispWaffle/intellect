#include "runtime/execution.hpp"
#include "runtime/capture_hooks.hpp"
#include "runtime/schedule_search_internal.hpp"
#include "viz/trace.hpp"
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

[[noreturn]] static void reject(const std::string &msg) {
  throw std::invalid_argument("execution: " + msg);
}

static bool known_backend(Backend backend) {
  switch (backend) {
  case Backend::LLVM:
  case Backend::C:
  case Backend::ASM:
  case Backend::CUDA:
  case Backend::WGSL:
    return true;
  }
  return false;
}

static std::string backend_name(Backend backend) {
  switch (backend) {
  case Backend::LLVM:
    return "LLVM";
  case Backend::C:
    return "C";
  case Backend::ASM:
    return "ASM";
  case Backend::CUDA:
    return "CUDA";
  case Backend::WGSL:
    return "WGSL";
  }
  return "unknown backend " + std::to_string(static_cast<int>(backend));
}

static std::string device_name(Device device) {
  switch (device.kind()) {
  case Device::Kind::CPU:
    return "CPU";
  case Device::Kind::CUDA:
    return "CUDA device " + std::to_string(device.ordinal());
  case Device::Kind::WebGPU:
    return "WebGPU adapter " + std::to_string(device.ordinal());
  case Device::Kind::Nerve:
    return "Nerve device " + std::to_string(device.ordinal());
  }
  return "unknown device";
}

Backend default_backend(Device device) {
  switch (device.kind()) {
  case Device::Kind::CUDA:
  case Device::Kind::Nerve:
    return Backend::CUDA;
  case Device::Kind::WebGPU:
    return Backend::WGSL;
  case Device::Kind::CPU:
    break;
  }
  return Backend::C;
}

static void check_known(Backend backend, const char *what) {
  if (!known_backend(backend))
    reject(std::string(what) + " is an " + backend_name(backend));
}

static void check_pair(Device device, Backend backend) {
  const bool cpu_backend = backend == Backend::C || backend == Backend::LLVM || backend == Backend::ASM;
  if (device.kind() == Device::Kind::CPU ? !cpu_backend : backend != default_backend(device))
    reject("backend " + backend_name(backend) + " cannot run on " +
           device_name(device));
}

static void check_options(Device device, const CompileOptions &options) {
  if (device.kind() != Device::Kind::CUDA) {
    const CudaExecutionOptions defaults;
    const CudaExecutionOptions &cuda = options.cuda;
    if (cuda.context)
      reject("options.cuda.context requires a CUDA device");
    if (cuda.reuse_device_buffers != defaults.reuse_device_buffers)
      reject("options.cuda.reuse_device_buffers requires a CUDA device");
    if (cuda.reuse_scratch != defaults.reuse_scratch)
      reject("options.cuda.reuse_scratch requires a CUDA device");
    if (cuda.graphs != defaults.graphs)
      reject("options.cuda.graphs requires a CUDA device");
    if (cuda.timing != defaults.timing)
      reject("options.cuda.timing requires a CUDA device");
    if (cuda.stage_timing != defaults.stage_timing)
      reject("options.cuda.stage_timing requires a CUDA device");
    if (cuda.compile_cache_directory != defaults.compile_cache_directory)
      reject("options.cuda.compile_cache_directory requires a CUDA device");
    if (cuda.compile_timeout)
      reject("options.cuda.compile_timeout requires a CUDA device");
  }
  if (device.kind() != Device::Kind::Nerve &&
      !options.nerve.compile_cache_directory.empty())
    reject("options.nerve.compile_cache_directory requires a Nerve device");
  if (device.kind() != Device::Kind::Nerve && options.nerve.stage_timing)
    reject("options.nerve.stage_timing requires a Nerve device");
  if (options.nerve.context) {
    if (device.kind() != Device::Kind::Nerve)
      reject("options.nerve.context requires an Nerve device");
    int context_device = options.nerve.context->device();
    if (context_device != device.ordinal())
      reject("options.nerve.context belongs to Nerve device " +
             std::to_string(context_device) + ", not " + device_name(device));
  }
  if (device.kind() == Device::Kind::CPU)
    return;
  const JitOptions defaults;
  const JitOptions &native = options.native;
  if (native.compiler != defaults.compiler)
    reject("options.native.compiler requires the CPU device");
  if (native.work_root != defaults.work_root)
    reject("options.native.work_root requires the CPU device");
  if (native.compile_timeout != defaults.compile_timeout)
    reject("options.native.compile_timeout requires the CPU device");
  if (native.compile_memory_limit != defaults.compile_memory_limit)
    reject("options.native.compile_memory_limit requires the CPU device");
  if (native.keep_artifacts != defaults.keep_artifacts)
    reject("options.native.keep_artifacts requires the CPU device");
  if (native.compile_cache_directory != defaults.compile_cache_directory)
    reject("options.native.compile_cache_directory requires the CPU device");
  if (native.shared_library != defaults.shared_library)
    reject("options.native.shared_library requires the CPU device");
  if (options.cuda.context) {
    int context_device = options.cuda.context->device();
    if (context_device != device.ordinal())
      reject("options.cuda.context belongs to CUDA device " +
             std::to_string(context_device) + ", not " + device_name(device));
  }
}

Device Device::cuda(int ordinal) {
  if (ordinal < 0)
    reject("CUDA device ordinal must be nonnegative, got " +
           std::to_string(ordinal));
  return Device(Kind::CUDA, ordinal);
}

Device Device::nerve(int ordinal) {
  if (ordinal < 0)
    reject("Nerve device ordinal must be nonnegative, got " +
           std::to_string(ordinal));
  return Device(Kind::Nerve, ordinal);
}

Device Device::webgpu(int ordinal) {
  if (ordinal < 0)
    reject("WebGPU adapter ordinal must be nonnegative, got " +
           std::to_string(ordinal));
  return Device(Kind::WebGPU, ordinal);
}

struct Kernel::Impl {
  Device device;
  std::variant<JitKernel, CudaJitKernel, WebGpuKernel, NerveKernel> executor;
  std::uint64_t viz_id = 0;
  std::string lane;

  static std::unique_ptr<Impl> create(Device device, GeneratedKernel kernel,
                                      const CompileOptions &options) {
    std::uint64_t viz_id = kernel.viz_id;
    std::string lane = device_name(device);
    viz::Span span("compile", viz_id, lane);
    std::unique_ptr<Impl> impl;
    if (device.kind() == Device::Kind::CPU) {
      impl = std::make_unique<Impl>(
          device, JitKernel::compile(std::move(kernel), options.native));
    } else if (device.kind() == Device::Kind::WebGPU) {
      impl = std::make_unique<Impl>(
          device, WebGpuKernel::compile(std::move(kernel), WebGpuOptions{device.ordinal()}));
    } else if (device.kind() == Device::Kind::Nerve) {
      impl = std::make_unique<Impl>(
          device, NerveKernel::compile(std::move(kernel), NerveOptions{device.ordinal(), options.nerve.context,
                                                               options.nerve.compile_cache_directory,
                                                               options.nerve.stage_timing}));
    } else {
      CudaJitOptions cuda;
      cuda.device = device.ordinal();
      cuda.context = options.cuda.context;
      cuda.reuse_device_buffers = options.cuda.reuse_device_buffers;
      cuda.reuse_scratch = options.cuda.reuse_scratch;
      cuda.graphs = options.cuda.graphs;
      cuda.timing = options.cuda.timing;
      cuda.stage_timing = options.cuda.stage_timing;
      cuda.compile_cache_directory = options.cuda.compile_cache_directory;
      cuda.compile_timeout = options.cuda.compile_timeout;
      impl = std::make_unique<Impl>(
          device, CudaJitKernel::compile(std::move(kernel), cuda));
    }
    impl->viz_id = viz_id;
    impl->lane = std::move(lane);
    if (const auto *cuda = std::get_if<CudaJitKernel>(&impl->executor);
        cuda && span.active()) {
      span.detail("nvrtc", cuda->timings().nvrtc_ms);
      span.detail("module load", cuda->timings().module_load_ms);
    }
    return impl;
  }

  template <class F> auto traced_run(F &&body) const {
    viz::Span span("run", viz_id, lane);
    if constexpr (std::is_void_v<decltype(body())>) {
      body();
      add_breakdown(span);
    } else {
      auto result = body();
      add_breakdown(span);
      return result;
    }
  }

  void add_breakdown(viz::Span &span) const {
    const auto *cuda = std::get_if<CudaJitKernel>(&executor);
    if (!cuda || !span.active())
      return;
    const CudaTimings &t = cuda->timings();
    span.detail("allocation", t.allocation_ms);
    span.detail("upload", t.upload_ms);
    span.detail("execution", t.execution_ms);
    span.detail("download", t.download_ms);
  }
};

Kernel::Kernel(std::unique_ptr<Impl> impl) : impl(std::move(impl)) {}
Kernel::~Kernel() noexcept = default;
Kernel::Kernel(Kernel &&) noexcept = default;

Kernel &Kernel::operator=(Kernel &&other) noexcept {
  if (this != &other)
    impl = std::move(other.impl);
  return *this;
}

const Kernel::Impl &Kernel::checked() const {
  if (!impl)
    throw std::logic_error("execution: Kernel was moved from");
  return *impl;
}

Kernel Kernel::compile(const std::shared_ptr<Tensor> &output,
                       const CompileOptions &options, std::source_location where) {
  source_capture::Site site(where);
  Device device = options.device.value_or(Device::cpu());
  Backend backend = options.backend.value_or(default_backend(device));
  check_known(backend, "options.backend");
  check_pair(device, backend);
  check_options(device, options);

  const GraphCompileOptions graph =
      options.graph.value_or(GraphCompileOptions{});
  GenerateOptions generate_options;
  generate_options.backend = backend;
  generate_options.kernel_name = graph.kernel_name;
  generate_options.optimize = graph.optimize;
  generate_options.x86_abi = graph.x86_abi;
  generate_options.schedule = graph.schedule;
  GeneratedKernel generated = generate(output, generate_options);
  CompileOptions compile = options;
  compile.device = device;
  if (const auto search = compile_search())
    generated = schedule_search_detail::search_compiled(std::move(generated), compile, *search);
  return Kernel(Impl::create(device, std::move(generated), compile));
}

Kernel Kernel::compile(GeneratedKernel kernel, const CompileOptions &options,
                       std::source_location where) {
  source_capture::Site site(where);
  check_known(kernel.backend, "GeneratedKernel::backend");
  if (options.backend) {
    check_known(*options.backend, "options.backend");
    if (*options.backend != kernel.backend)
      reject("options.backend " + backend_name(*options.backend) +
             " does not match the generated " + backend_name(kernel.backend) +
             " kernel");
  }
  Device device = options.device.value_or(
      kernel.backend == Backend::CUDA   ? Device::cuda(0)
      : kernel.backend == Backend::WGSL ? Device::webgpu(0)
                                        : Device::cpu());
  check_pair(device, kernel.backend);
  if (options.graph)
    reject("options.graph applies only when compiling an expression");
  check_options(device, options);
  return Kernel(Impl::create(device, std::move(kernel), options));
}

Device Kernel::device() const { return checked().device; }

Backend Kernel::backend() const { return generated().backend; }

const GeneratedKernel &Kernel::generated() const {
  return std::visit(
      [](const auto &e) -> const GeneratedKernel & { return e.generated(); },
      checked().executor);
}

void Kernel::bind_input(size_t argument_index, std::span<const float> values) {
  checked();
  std::visit([&](auto &e) { e.bind_input(argument_index, values); },
             impl->executor);
}

void Kernel::bind_input(size_t argument_index,
                        std::shared_ptr<const Tensor> input) {
  checked();
  std::visit(
      [&](auto &e) { e.bind_input(argument_index, std::move(input)); },
      impl->executor);
}

void Kernel::reset_inputs() {
  checked();
  std::visit([](auto &e) { e.reset_inputs(); }, impl->executor);
}

void Kernel::run_into(std::span<float> output) const {
  const Impl &self = checked();
  self.traced_run([&] {
    std::visit([&](const auto &e) { e.run_into(output); }, self.executor);
  });
  viz::check_output(self.viz_id, output);
}

std::vector<float> Kernel::run() const {
  const Impl &self = checked();
  std::vector<float> output = self.traced_run([&] {
    return std::visit([](const auto &e) { return e.run(); }, self.executor);
  });
  viz::check_output(self.viz_id, output);
  return output;
}

const CudaJitKernel &Kernel::cuda() const {
  const auto *executor = std::get_if<CudaJitKernel>(&checked().executor);
  if (!executor)
    throw std::logic_error("execution: cuda() requires a CUDA kernel, this one runs on " +
                           device_name(checked().device));
  return *executor;
}

const WebGpuKernel &Kernel::webgpu() const {
  const auto *executor = std::get_if<WebGpuKernel>(&checked().executor);
  if (!executor)
    throw std::logic_error("execution: webgpu() requires a WebGPU kernel, this one runs on " +
                           device_name(checked().device));
  return *executor;
}

const NerveKernel &Kernel::nerve() const {
  const auto *executor = std::get_if<NerveKernel>(&checked().executor);
  if (!executor)
    throw std::logic_error("execution: nerve() requires an Nerve kernel, this one runs on " +
                           device_name(checked().device));
  return *executor;
}
