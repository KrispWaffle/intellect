#include "backends/cuda/access.hpp"
#include "backends/cuda/render.hpp"
#include "compiler/kernel_internal.hpp"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>

namespace cuda_detail {
namespace {
[[noreturn]] void reject(const std::string &s) {
  throw std::invalid_argument("cuda jit: " + s);
}

bool same_launch(const KernelLaunch &a, const KernelLaunch &b) {
  return a.entry_name == b.entry_name && a.grid_x == b.grid_x &&
         a.block_x == b.block_x && a.output_numel == b.output_numel &&
         a.destination_buffer == b.destination_buffer &&
         a.read_buffers == b.read_buffers && a.schedule == b.schedule &&
         a.shared_bytes == b.shared_bytes;
}
void validate_launches(const GeneratedKernel &k, const std::vector<KernelLaunch> &expected) {
  if (expected.size() != k.launches.size())
    reject("plan and launch counts disagree");
  for (size_t i = 0; i < expected.size(); ++i)
    if (!same_launch(expected[i], k.launches[i]))
      reject("plan and launch metadata disagree");
}

bool valid_entry(const std::string &name) {
  try {
    validate_kernel_name(name);
    return true;
  } catch (const std::exception &) {
    return false;
  }
}

bool validate_metadata(const GeneratedKernel &k) {
  validate_kernel_name(k.kernel_name);
  if (k.backend != genType::CUDA)
    reject("expected CUDA backend");
  if (k.bindings.empty())
    reject("empty bindings");
  if (k.source.empty() && !k.launches.empty())
    reject("empty source for nonempty launch plan");
  bool has_plan = k.plan.root || !k.plan.buffer_specs.empty() || !k.plan.stages.empty();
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
    kernel_detail::check_binding_layout(b, "cuda jit");
    if (role == 0 && !b.input && has_plan)
      reject("input binding must retain a Tensor");
    if (role != 0 && b.input)
      reject("non-input binding retains a Tensor");
  }
  std::vector<const StagePlan *> planned;
  std::vector<std::optional<RowGroup>> groups;
  if (has_plan) {
    validate_plan(k.plan, genType::CUDA);
    groups = row_groups(k.plan);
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
    if ((has_plan ? l.entry_name != stage_name(k.kernel_name, i) : !valid_entry(l.entry_name)) ||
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
      if (stage.destination_buffer != d || stage.read_buffers != l.read_buffers ||
          stage.schedule != s)
        reject("plan and launch destination, reads or schedule disagree");
    }
    if (s.row_threads && s.kind != ScheduleKind::CudaTreeRow)
      reject("unexpected reduction schedule fields");
    if (s.kind != ScheduleKind::Scalar && !s.transforms.empty())
      reject("only a scalar schedule takes loop transformations");
    const bool caller_geometry = !has_plan && s == StageSchedule{};
    if (caller_geometry) {
      if (!l.grid_x || !l.block_x)
        reject("a plan-less launch needs a grid and block of at least 1");
    } else if (s.kind == ScheduleKind::Scalar && groups_steps(s)) {
      if (!has_plan)
        reject("a grouped reduction requires its stage plan");
      size_t groups = 0;
      bool legal = true;
      for (const Transform &t : s.transforms) {
        if (t.kind == TransformKind::Split)
          continue;
        legal = legal && t.kind == TransformKind::Group &&
                (groups == 0 ? t.amount == 32
                             : t.amount >= 2 && t.amount <= 32 && !(t.amount & (t.amount - 1)));
        ++groups;
      }
      if (!legal || groups > 3)
        reject("invalid grouped reduction");
      const CudaTree tree = *cuda_tree(s);
      const uint64_t outputs = static_cast<uint64_t>(tree.outputs_per_block());
      if (l.shared_bytes || l.block_x != outputs * static_cast<uint64_t>(tree.threads) ||
          (static_cast<uint64_t>(l.output_numel) + outputs - 1) / outputs *
                  static_cast<uint64_t>(tree.blocks) != l.grid_x)
        reject("invalid grouped reduction schedule or grid");
    } else if (s.kind == ScheduleKind::Scalar && block_local(s)) {
      if (!has_plan)
        reject("a block-local stage requires its stage plan");
      uint64_t threads = 1, blocks = 1;
      bool shares = false;
      try {
        const LoopNest nest = loop_nest(*planned[i]);
        threads = static_cast<uint64_t>(nest.threads());
        shares = nest.shared_steps() != 0;
        for (const Axis &axis : nest.axes)
          if (axis.kind == AxisKind::Loop)
            blocks *= static_cast<uint64_t>(axis.extent);
      } catch (const std::invalid_argument &) {
        reject("invalid block-local schedule");
      }
      if (l.block_x != threads || l.grid_x != blocks || l.shared_bytes % sizeof(float) || l.shared_bytes > 48 * 1024u ||
          (!shares && l.shared_bytes))
        reject("invalid block-local schedule or grid");
    } else if (s.kind == ScheduleKind::Scalar) {
      uint64_t lanes = 1;
      for (const Transform &t : s.transforms)
        if (t.kind == TransformKind::Unroll) {
          if (t.amount < 2 || lanes > static_cast<uint64_t>(max_unrolled_lanes / t.amount))
            reject("invalid unrolled lanes");
          lanes *= static_cast<uint64_t>(t.amount);
        }
      uint64_t positions = l.output_numel;
      if (std::any_of(s.transforms.begin(), s.transforms.end(),
                      [](const Transform &t) { return t.kind == TransformKind::Pad; })) {
        if (!has_plan)
          reject("a padded stage requires its stage plan");
        try {
          positions = static_cast<uint64_t>(loop_nest(*planned[i]).positions);
        } catch (const std::invalid_argument &) {
          reject("invalid padded schedule");
        }
      }
      if (l.shared_bytes || l.block_x != 256 || positions % lanes ||
          (positions / lanes + 255) / 256 != l.grid_x)
        reject("invalid scalar schedule or grid");
    } else if (s.kind == ScheduleKind::CudaScatter) {
      if (!has_plan)
        reject("CUDA scatter schedule requires its stage plan");
      if (l.shared_bytes || l.block_x != 256 ||
          (cuda_scatter_chunks(*planned[i]->compute).warps() + 7) / 8 != l.grid_x)
        reject("invalid CUDA scatter schedule or grid");
    } else if (s.kind == ScheduleKind::CudaWalk) {
      if (!has_plan)
        reject("CUDA walk schedule requires its stage plan");
      if (l.shared_bytes || l.block_x != 256 ||
          (static_cast<uint64_t>(cuda_walk_columns(*planned[i]->compute).threads()) + 255) / 256 !=
              l.grid_x)
        reject("invalid CUDA walk schedule or grid");
    } else if (s.kind == ScheduleKind::ScatterInPlace) {
      if (!has_plan)
        reject("in-place scatter schedule requires its stage plan");
      // One thread for each column of each slice's rows.
      const IOp &scatter = *planned[i]->compute;
      if (l.shared_bytes || l.block_x != 256 ||
          (l.output_numel / static_cast<uint64_t>(scatter.shape[scatter.axis]) + 255) / 256 != l.grid_x)
        reject("invalid in-place scatter schedule or grid");
    } else if (s.kind == ScheduleKind::CudaOp) {
      if (!has_plan)
        reject("CUDA operation schedule requires its stage plan");
    } else if (s.kind == ScheduleKind::CudaTreeRow) {
      if (!has_plan)
        reject("CUDA row schedule requires its stage plan");
      const auto &group = groups[static_cast<size_t>(planned[i] - k.plan.stages.data())];
      uint64_t t = s.row_threads;
      if (!group || t < 32 || t > 256 || (t & (t - 1)) || l.shared_bytes || l.block_x != t ||
          l.grid_x != static_cast<uint64_t>(group->rows))
        reject("invalid CUDA row schedule or grid");
    } else {
      reject("unknown stage schedule");
    }
    produced[d] = true;
  }
  for (size_t i = 0; i < k.bindings.size(); ++i)
    if (k.bindings[i].role != BufferRole::Input && k.bindings[i].numel &&
        !produced[i])
      reject("nonempty buffer has no producer");
  return has_plan;
}

size_t add_bytes(size_t total, size_t bytes) {
  if (bytes > std::numeric_limits<size_t>::max() - total)
    reject("scratch byte total overflows size_t");
  return total + bytes;
}
}

struct CudaAccessPlan::Impl {
  struct VerifiedCudaAccess {
    const std::vector<BufferBinding> bindings;
    const std::vector<ScratchAccess> accesses;

    VerifiedCudaAccess(std::vector<BufferBinding> bindings,
                       const std::vector<KernelLaunch> &launches)
        : bindings(std::move(bindings)), accesses([&] {
            std::vector<ScratchAccess> result;
            result.reserve(launches.size());
            for (const auto &l : launches)
              result.push_back({l.destination_buffer, l.output_numel, l.read_buffers});
            return result;
          }()) {}
  };
  std::unique_ptr<const VerifiedCudaAccess> verified;
  ScratchAllocationPlan allocation;
  size_t logical_bytes = 0;
  size_t physical_bytes = 0;

  void allocate(std::vector<BufferBinding> bindings,
                const std::vector<KernelLaunch> *launches, bool reuse_scratch) {
    for (auto &b : bindings) b.input.reset();
    if (launches)
      verified = std::make_unique<const VerifiedCudaAccess>(std::move(bindings), *launches);
    auto owned = verified ? std::span<const BufferBinding>(verified->bindings)
                          : std::span<const BufferBinding>(bindings);
    ScratchAccesses accesses;
    if (reuse_scratch && verified)
      accesses = std::span<const ScratchAccess>(verified->accesses);
    allocation = plan_scratch(owned, accesses);
    validate_scratch_plan(owned, accesses, allocation);
    for (const auto &b : owned)
      if (b.role == BufferRole::Scratch)
        logical_bytes = add_bytes(logical_bytes, b.byte_size);
    for (auto bytes : allocation.slot_bytes)
      physical_bytes = add_bytes(physical_bytes, bytes);
  }
};

CudaAccessPlan::CudaAccessPlan(std::unique_ptr<const Impl> p) : impl(std::move(p)) {}
CudaAccessPlan::~CudaAccessPlan() = default;
bool CudaAccessPlan::verified_access() const noexcept { return bool(impl->verified); }
size_t CudaAccessPlan::logical_bytes() const noexcept { return impl->logical_bytes; }
size_t CudaAccessPlan::physical_bytes() const noexcept { return impl->physical_bytes; }
const ScratchAllocationPlan &CudaAccessPlan::allocation() const noexcept {
  return impl->allocation;
}

namespace {
// A function type drops each parameter's top-level const and __restrict__.
const std::string entry_check = R"(
template <class intellect_T> struct intellect_buffer { enum { intellect_value = 0 }; };
template <> struct intellect_buffer<float *> { enum { intellect_value = 1 }; };
template <> struct intellect_buffer<const float *> { enum { intellect_value = 1 }; };
template <class... intellect_P> struct intellect_buffers { enum { intellect_value = 1 }; };
template <class intellect_F, class... intellect_P> struct intellect_buffers<intellect_F, intellect_P...> {
  enum { intellect_value = intellect_buffer<intellect_F>::intellect_value && intellect_buffers<intellect_P...>::intellect_value };
};
template <unsigned intellect_N, class intellect_F> struct intellect_entry { enum { intellect_value = 0 }; };
template <unsigned intellect_N, class... intellect_P> struct intellect_entry<intellect_N, void (*)(intellect_P...)> {
  enum { intellect_value = sizeof...(intellect_P) == intellect_N && intellect_buffers<intellect_P...>::intellect_value };
};
)";
BufferBinding source_binding(size_t i, BufferRole role, const std::vector<int> &shape,
                             const std::string &name) {
  for (int d : shape)
    if (d < 1)
      throw std::invalid_argument(name + " has shape " + shape_to_str(shape) + "; every dimension must be at least 1");
  size_t numel = 0;
  try {
    numel = static_cast<size_t>(checked_numel(shape));
  } catch (const std::overflow_error &) {
    throw std::invalid_argument(name + " has shape " + shape_to_str(shape) + " with more than INT_MAX elements");
  }
  return {i, role, Dtype::FLOAT, shape, numel, numel * sizeof(float), nullptr};
}
}

GeneratedKernel source_kernel(CudaSourceKernel s, const std::string &who) {
  kernel_detail::check_cuda_launch(who, s.source, s.entry, s.grid, s.block, s.shared_bytes);
  GeneratedKernel k;
  k.source = std::move(s.source);
  k.kernel_name = s.entry;
  k.backend = genType::CUDA;
  k.x86_abi = native_x86_abi;
  const size_t n = s.inputs.size();
  std::vector<size_t> reads(n);
  for (size_t i = 0; i < n; ++i) {
    k.bindings.push_back(source_binding(i, BufferRole::Input, s.inputs[i], who + ": input " + std::to_string(i)));
    reads[i] = i;
  }
  k.bindings.push_back(source_binding(n, BufferRole::Output, s.output, who + ": output"));
  k.launches.push_back({s.entry, s.grid, s.block, k.bindings.back().numel, n, std::move(reads), {},
                        s.shared_bytes});
  const std::string pointers = std::to_string(n + 1) + (n ? " float pointers" : " float pointer");
  k.source += entry_check + "static_assert(intellect_entry<" + std::to_string(n + 1) + ", decltype(&" + s.entry +
              ")>::intellect_value,\n              \"" + s.entry + " must take " + pointers +
              ": one per input, then the output\");\n";
  return k;
}

std::shared_ptr<const CudaAccessPlan>
prepare_cuda_access(const GeneratedKernel &k, CudaAccessRequest request) {
  bool has_plan = validate_metadata(k);
  auto p = std::make_unique<CudaAccessPlan::Impl>();
  bool verified = false;
  if (has_plan) {
    if (request.reuse_scratch) {
      auto expected = generate_cuda(k.plan, k.kernel_name);
      validate_launches(k, expected.launches);
      verified = k.source == expected.source;
    } else {
      validate_launches(k, cuda_launches(k.plan, k.kernel_name));
    }
  }
  p->allocate(k.bindings, verified ? &k.launches : nullptr, request.reuse_scratch);
  return std::shared_ptr<const CudaAccessPlan>(new CudaAccessPlan(std::move(p)));
}
}
