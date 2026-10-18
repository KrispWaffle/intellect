#include "cuda_access.hpp"
#include "render/cuda.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace cuda_detail {
namespace {
[[noreturn]] void reject(const std::string &s) {
  throw std::invalid_argument("cuda jit: " + s);
}

bool same_schedule(const StageSchedule &a, const StageSchedule &b) {
  return a.kind == b.kind && a.tile_m == b.tile_m && a.tile_n == b.tile_n &&
         a.tile_k == b.tile_k && a.output_block == b.output_block &&
         a.reduction_chunk == b.reduction_chunk;
}
bool same_launch(const KernelLaunch &a, const KernelLaunch &b) {
  return a.entry_name == b.entry_name && a.grid_x == b.grid_x &&
         a.block_x == b.block_x && a.output_numel == b.output_numel &&
         a.destination_buffer == b.destination_buffer &&
         a.read_buffers == b.read_buffers && same_schedule(a.schedule, b.schedule) &&
         a.lhs_buffer == b.lhs_buffer && a.rhs_buffer == b.rhs_buffer &&
         a.shared_bytes == b.shared_bytes;
}
void validate_launches(const GeneratedKernel &k, const CudaCode &expected) {
  if (expected.launches.size() != k.launches.size())
    reject("plan and launch counts disagree");
  for (size_t i = 0; i < expected.launches.size(); ++i)
    if (!same_launch(expected.launches[i], k.launches[i]))
      reject("plan and launch metadata disagree");
}

bool validate_metadata(const GeneratedKernel &k) {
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
    if (role == 0 && !b.input)
      reject("input binding must retain a Tensor");
    if (role != 0 && b.input)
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
  return has_plan;
}

KernelPlan snapshot_plan(const KernelPlan &plan) {
  std::unordered_map<const IOp *, IOpPtr> copies;
  std::vector<const IOp *> pending;
  auto clone = [&](const IOpPtr &node) -> IOpPtr {
    if (!node) return nullptr;
    auto it = copies.find(node.get());
    if (it != copies.end()) return it->second;
    auto copy = std::make_shared<IOp>();
    copy->op = node->op;
    copy->dtype = node->dtype;
    copy->arg = node->arg;
    if (auto value = std::get_if<float>(&node->arg))
      copy->arg = std::bit_cast<float>(std::bit_cast<uint32_t>(*value));
    copy->id = node->id;
    copy->shape = node->shape;
    copy->reduction = node->reduction;
    copy->tensor = node->tensor;
    copies.emplace(node.get(), copy);
    pending.push_back(node.get());
    return copy;
  };
  KernelPlan snapshot;
  snapshot.root = clone(plan.root);
  for (const auto &b : plan.buffer_specs)
    snapshot.buffer_specs.push_back({b.role, b.shape, clone(b.source)});
  for (const auto &stage : plan.stages) {
    auto copy = stage;
    copy.value = clone(stage.value);
    copy.compute = clone(stage.compute);
    snapshot.stages.push_back(std::move(copy));
  }
  for (size_t i = 0; i < pending.size(); ++i) {
    const auto *node = pending[i];
    auto copy = copies.at(node);
    copy->src.reserve(node->src.size());
    for (const auto &source : node->src)
      copy->src.push_back(clone(source));
  }
  return snapshot;
}

size_t add_bytes(size_t total, size_t bytes) {
  if (bytes > std::numeric_limits<size_t>::max() - total)
    reject("scratch byte total overflows size_t");
  return total + bytes;
}
} // namespace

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
};

CudaAccessPlan::CudaAccessPlan(std::unique_ptr<const Impl> p) : impl(std::move(p)) {}
CudaAccessPlan::~CudaAccessPlan() = default;
bool CudaAccessPlan::verified_access() const noexcept { return bool(impl->verified); }
size_t CudaAccessPlan::logical_bytes() const noexcept { return impl->logical_bytes; }
size_t CudaAccessPlan::physical_bytes() const noexcept { return impl->physical_bytes; }
const ScratchAllocationPlan &CudaAccessPlan::allocation() const noexcept {
  return impl->allocation;
}

std::shared_ptr<const CudaAccessPlan>
prepare_cuda_access(const GeneratedKernel &k, bool reuse_scratch) {
  bool has_plan = validate_metadata(k);
  auto p = std::make_unique<CudaAccessPlan::Impl>();
  auto bindings = k.bindings;
  for (auto &b : bindings) b.input.reset();
  if (has_plan) {
    // An unchanged launch contract is mandatory even for caller-edited source.
    auto expected = reuse_scratch ? generate_cuda(snapshot_plan(k.plan), k.kernel_name)
                                 : generate_cuda(k.plan, k.kernel_name);
    validate_launches(k, expected);
    if (reuse_scratch && k.source == expected.source)
      p->verified = std::make_unique<const CudaAccessPlan::Impl::VerifiedCudaAccess>(
          std::move(bindings), expected.launches);
  }
  auto owned = p->verified ? std::span<const BufferBinding>(p->verified->bindings)
                           : std::span<const BufferBinding>(bindings);
  ScratchAccesses accesses;
  if (p->verified) accesses = std::span<const ScratchAccess>(p->verified->accesses);
  p->allocation = plan_scratch(owned, accesses);
  validate_scratch_plan(owned, accesses, p->allocation);
  for (const auto &b : owned)
    if (b.role == BufferRole::Scratch)
      p->logical_bytes = add_bytes(p->logical_bytes, b.byte_size);
  for (auto bytes : p->allocation.slot_bytes)
    p->physical_bytes = add_bytes(p->physical_bytes, bytes);
  return std::shared_ptr<const CudaAccessPlan>(new CudaAccessPlan(std::move(p)));
}
} // namespace cuda_detail
