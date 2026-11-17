#include "compiler/kernel.hpp"
#include "compiler/kernel_internal.hpp"
#include "compiler/linearize.hpp"
#include "render/cstyle.hpp"
#include "backends/cuda/render.hpp"
#include "backends/webgpu/render.hpp"
#include "render/llvm.hpp"
#include "viz/trace.hpp"
#include <stdexcept>
#include <string>

static BufferBinding make_binding(size_t index, const BufferDescriptor &spec,
                                  std::shared_ptr<const Tensor> input) {
  const StorageType storage = buffer_storage(spec);
  size_t numel = static_cast<size_t>(checked_numel(spec.shape));
  return {index, spec.role, Dtype::FLOAT, spec.shape, numel, numel * storage_bytes(storage),
          std::move(input), storage};
}

struct NarrowLoads {
  const char *backend;
  bool read;
};
static NarrowLoads narrow_loads(genType backend) {
  switch (backend) {
  case genType::C:
    return {"C", false};
  case genType::LLVM:
    return {"LLVM", false};
  case genType::ASM:
    return {"assembly", false};
  case genType::CUDA:
    return {"CUDA", false};
  case genType::WGSL:
    return {"WGSL", false};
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
          (readers.empty() ? "" : ", or generate " + readers));
    }
}

std::vector<size_t> cpu_stage_outputs(const std::vector<BufferBinding> &bindings) {
  std::vector<size_t> outputs;
  for (const auto &b : bindings)
    if (b.role != BufferRole::Input && b.numel)
      outputs.push_back(b.numel);
  return outputs;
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
    auto code = generate_cuda(plan, options.kernel_name);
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
