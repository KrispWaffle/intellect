#include "compiler/kernel.hpp"
#include "compiler/kernel_internal.hpp"
#include "compiler/linearize.hpp"
#include "render/cstyle.hpp"
#include "backends/cuda/render.hpp"
#include "backends/webgpu/render.hpp"
#include "render/llvm.hpp"
#include "viz/trace.hpp"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

static BufferBinding make_binding(size_t index, const BufferDescriptor &spec,
                                  std::shared_ptr<const Tensor> input) {
  const StorageType storage = buffer_storage(spec);
  size_t numel = static_cast<size_t>(checked_numel(spec.shape));
  return {index, spec.role, Dtype::FLOAT, spec.shape, numel, storage_size(storage, numel),
          std::move(input), storage};
}

struct NarrowLoads {
  const char *backend;
  bool read;
};
static NarrowLoads narrow_loads(genType backend) {
  switch (backend) {
  case genType::C:
    return {"C", true};
  case genType::LLVM:
    return {"LLVM", true};
  case genType::ASM:
    return {"assembly", false};
  case genType::CUDA:
    return {"CUDA", true};
  case genType::WGSL:
    return {"WGSL", true};
  }
  return {"an unknown backend", false};
}

static void refuse_unread_storage(const std::vector<BufferBinding> &bindings, genType backend) {
  const auto [name, read] = narrow_loads(backend);
  if (read)
    return;
  for (const auto &b : bindings)
    if (b.storage != StorageType::F32) {
      std::string readers;
      for (auto other : {genType::C, genType::LLVM, genType::ASM, genType::CUDA, genType::WGSL})
        if (narrow_loads(other).read)
          readers += std::string(readers.empty() ? "" : " or ") + narrow_loads(other).backend;
      throw std::invalid_argument(
          std::string("generate: ") + name + " source cannot read input binding " +
          std::to_string(b.argument_index) + " " + shape_to_str(b.shape) + ", stored as " +
          storage_name(b.storage) + "; widen() it to float32" +
          (tensor_detail::kept_by_half_floats(b.storage) ? " or load it with nn::HalfFloats::Widen" : "") +
          (readers.empty() ? "" : ", or generate " + readers));
    }
}

static std::string binding_name(const BufferBinding &b) {
  const char *role = b.role == BufferRole::Input     ? "input"
                     : b.role == BufferRole::Scratch ? "scratch"
                                                     : "output";
  return std::string(role) + " binding " + std::to_string(b.argument_index);
}

void kernel_detail::check_binding_layout(const BufferBinding &b, const std::string &who) {
  const std::string name = who + ": " + binding_name(b);
  if (b.dtype != Dtype::FLOAT)
    throw std::invalid_argument(name + " has dtype " + dtype_to_str(b.dtype) + ", expected FLOAT");
  size_t numel;
  try {
    numel = static_cast<size_t>(checked_numel(b.shape));
  } catch (const std::exception &e) {
    throw std::invalid_argument(name + " has invalid shape " + shape_to_str(b.shape) + ": " + e.what());
  }
  if (b.numel != numel)
    throw std::invalid_argument(name + " has numel " + std::to_string(b.numel) + ", shape " +
                                shape_to_str(b.shape) + " has " + std::to_string(numel));
  const StorageType storage = b.role != BufferRole::Input ? StorageType::F32
                              : b.input                   ? b.input->storage_type()
                                                          : b.storage;
  if (b.storage != storage)
    throw std::invalid_argument(name + " declares " + storage_name(b.storage) + " storage, expected " +
                                storage_name(storage));
  if (numel > (static_cast<size_t>(-1) - 7) / storage_bits(storage))
    throw std::invalid_argument(name + " byte size overflows size_t");
  if (b.byte_size != storage_size(storage, numel))
    throw std::invalid_argument(name + " has byte_size " + std::to_string(b.byte_size) + ", expected " +
                                std::to_string(storage_size(storage, numel)));
}

std::span<const std::byte> kernel_detail::input_bytes(const BufferBinding &b,
                                                      const std::shared_ptr<const Tensor> &t,
                                                      const std::string &who, const std::string &what) {
  const std::string name = who + ": " + what + " for " + binding_name(b);
  if (!t)
    throw std::invalid_argument(name + " is null");
  if (t->shape != b.shape)
    throw std::invalid_argument(name + " has shape " + shape_to_str(t->shape) + ", expected " +
                                shape_to_str(b.shape));
  if (t->storage_type() != b.storage)
    throw std::invalid_argument(name + " holds " + storage_name(t->storage_type()) + ", expected " +
                                storage_name(b.storage));
  if (!t->has_storage())
    throw std::invalid_argument(name + " has no storage");
  return t->bytes();
}

std::vector<size_t> cpu_stage_outputs(const std::vector<BufferBinding> &bindings) {
  std::vector<size_t> outputs;
  for (const auto &b : bindings)
    if (b.role != BufferRole::Input && b.numel)
      outputs.push_back(b.numel);
  return outputs;
}

static std::string without_comments_or_literals(std::string_view source) {
  std::string code;
  for (size_t i = 0; i < source.size();) {
    if (source.substr(i, 2) == "//") {
      i = std::min(source.find('\n', i), source.size());
    } else if (source.substr(i, 2) == "/*") {
      i = std::min(source.find("*/", i + 2), source.size() - 2) + 2;
      code += ' ';
    } else if (source[i] == '"' || source[i] == '\'') {
      const char quote = source[i++];
      while (i < source.size() && source[i] != quote) i += source[i] == '\\' ? 2 : 1;
      i = std::min(i + 1, source.size());
      code += ' ';
    } else {
      code += source[i++];
    }
  }
  return code;
}

static bool names(const std::string &code, const std::string &entry) {
  auto identifier = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
  for (auto at = code.find(entry); at != std::string::npos; at = code.find(entry, at + 1)) {
    auto end = at + entry.size();
    if ((!at || !identifier(code[at - 1])) && (end == code.size() || !identifier(code[end])))
      return true;
  }
  return false;
}

void kernel_detail::check_cuda_launch(const std::string &who, const std::string &source, const std::string &entry,
                       std::uint32_t grid, std::uint32_t block, std::uint32_t shared_bytes) {
  constexpr std::uint32_t max_grid = std::numeric_limits<std::int32_t>::max(), max_block = 1024,
                          max_shared = 48 * 1024;
  auto reject = [&](const std::string &message) { throw std::invalid_argument(who + ": " + message); };
  if (source.empty())
    reject("source is empty");
  if (source.find('\0') != std::string::npos)
    reject("source contains a NUL character, where NVRTC would stop reading");
  try {
    validate_kernel_name(entry);
  } catch (const std::exception &e) {
    reject("entry '" + entry + "' is not a valid kernel name (" + e.what() + ")");
  }
  if (!names(without_comments_or_literals(source), entry))
    reject("source never names entry '" + entry + "'");
  if (!grid || grid > max_grid)
    reject("grid must be between 1 and " + std::to_string(max_grid) + " blocks, got " + std::to_string(grid));
  if (!block || block > max_block)
    reject("block must be between 1 and " + std::to_string(max_block) + " threads, got " + std::to_string(block));
  if (shared_bytes > max_shared)
    reject("shared_bytes must be at most " + std::to_string(max_shared) + ", got " + std::to_string(shared_bytes));
}

GeneratedKernel generate(const std::shared_ptr<Tensor> &output,
                         const GenerateOptions &options) {
  validate_kernel_name(options.kernel_name);
  if (options.backend != genType::C && options.backend != genType::LLVM &&
      options.backend != genType::ASM && options.backend != genType::CUDA &&
      options.backend != genType::WGSL)
    throw std::invalid_argument(
        "unsupported backend genType(" +
        std::to_string(static_cast<int>(options.backend)) + ")");
  if (options.x86_abi != X86ABI::SystemV && options.x86_abi != X86ABI::Windows)
    throw std::invalid_argument(
        "unsupported x86 ABI X86ABI(" +
        std::to_string(static_cast<int>(options.x86_abi)) + ")");
  if (options.precision != Precision::Strict && options.precision != Precision::FMA &&
      options.precision != Precision::TF32 && options.precision != Precision::FP16 &&
      options.precision != Precision::BF16)
    throw std::invalid_argument(
        "unsupported precision Precision(" +
        std::to_string(static_cast<int>(options.precision)) + ")");
  if (options.cuda_arch < 0)
    throw std::invalid_argument("cuda_arch must be nonnegative");
  if (!output)
    throw std::invalid_argument("cannot generate a kernel for a null Tensor");

  viz::KernelTrace trace(options);
  ComputationGraph cg;
  IOpPtr root = cg.lower(output);
  trace.lowered(cg, {&output, 1}, {&root, 1});
  const auto output_shape = root->shape;
  if (options.optimize) {
    cg.optimize(root, trace.rewrites());
    trace.optimized();
  }
  KernelPlan plan = plan_stages(root, options.backend, options.schedule, trace.partitions({&root, 1}));
  trace.planned(plan);

  auto kernel = kernel_detail::render_plan(std::move(plan), options);
  if (kernel.bindings.back().shape != output_shape)
    throw std::logic_error("kernel plan lost the " +
                           shape_to_str(output_shape) + " output");
  trace.finish(kernel);
  return kernel;
}

GeneratedKernel kernel_detail::render_plan(KernelPlan plan,
                                           const GenerateOptions &options) {
  const auto shape = plan.root->shape;
  GeneratedKernel kernel;
  kernel.kernel_name = options.kernel_name;
  kernel.backend = options.backend;
  kernel.x86_abi = options.x86_abi;
  kernel.schedule = options.schedule;
  kernel.precision = options.precision;
  for (const auto &spec : plan.buffer_specs) {
    std::shared_ptr<const Tensor> input;
    if (spec.role == BufferRole::Input) {
      input = spec.source->tensor;
      if (!input || input->shape != spec.shape)
        throw std::logic_error("input ARRAY id " +
                               std::to_string(spec.source->id) +
                               " lost its Tensor");
    }
    kernel.bindings.push_back(make_binding(kernel.bindings.size(), spec, input));
  }
  if (kernel.bindings.empty() ||
      kernel.bindings.back().role != BufferRole::Output ||
      kernel.bindings.back().shape != shape)
    throw std::logic_error("kernel plan lost the " +
                           shape_to_str(shape) + " output");
  refuse_unread_storage(kernel.bindings, options.backend);

  switch (options.backend) {
  case genType::CUDA: {
    auto code = generate_cuda(plan, options.kernel_name, options.precision, options.cuda_arch);
    kernel.source = std::move(code.source);
    kernel.launches = std::move(code.launches);
    break;
  }
  case genType::WGSL: {
    auto code = generate_wgsl(plan, options.kernel_name);
    kernel.source = std::move(code.source);
    kernel.launches = std::move(code.launches);
    break;
  }
  case genType::C: {
    auto code = generate_c(plan, options.kernel_name);
    kernel.source = std::move(code.source);
    kernel.cpu_stages = std::move(code.stages);
    break;
  }
  case genType::LLVM:
    kernel.source = generate_llvm(plan, options.kernel_name);
    break;
  case genType::ASM: {
    Linearizer lin;
    lin.linearize(plan, genType::ASM, true);
    CodegenX86 codegen(options.x86_abi);
    kernel.source = codegen.generate(lin, options.kernel_name);
    break;
  }
  }
  kernel.plan = std::move(plan);
  return kernel;
}
