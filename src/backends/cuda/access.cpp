#include "backends/cuda/access.hpp"
#include "backends/cuda/render.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <string_view>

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
         a.lhs_buffer == b.lhs_buffer && a.rhs_buffer == b.rhs_buffer &&
         a.lhs_shape == b.lhs_shape && a.rhs_shape == b.rhs_shape &&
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
  std::unordered_set<const IOp *> materialized;
  if (has_plan) {
    validate_plan(k.plan, genType::CUDA);
    for (const auto &stage : k.plan.stages)
      materialized.insert(stage.value.get());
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
    if (l.entry_name != stage_name(k.kernel_name, i) ||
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
      if (s.kind == ScheduleKind::CudaMatmul &&
          (l.lhs_buffer >= k.plan.buffer_specs.size() ||
           l.rhs_buffer >= k.plan.buffer_specs.size() ||
           k.plan.buffer_specs[l.lhs_buffer].source !=
               matmul_operand(k.plan.buffer_specs, stage.compute->src[0]).source ||
           k.plan.buffer_specs[l.rhs_buffer].source !=
               matmul_operand(k.plan.buffer_specs, stage.compute->src[1]).source ||
           l.lhs_shape != stage.compute->src[0]->shape ||
           l.rhs_shape != stage.compute->src[1]->shape))
        reject("plan and launch matmul operand identities disagree");
    }
    if (s.kind != ScheduleKind::CudaMatmul && (!l.lhs_shape.empty() || !l.rhs_shape.empty()))
      reject("only a tiled matmul launch has operand shapes");
    if (s.kind != ScheduleKind::CudaReduction &&
        (s.output_block || (s.reduction_chunk && s.kind != ScheduleKind::CudaTreeRow)))
      reject("unexpected reduction schedule fields");
    if (s.kind != ScheduleKind::Scalar && !s.transforms.empty())
      reject("only a scalar schedule takes loop transformations");
    if (s.kind == ScheduleKind::Scalar && groups_steps(s)) {
      // Each thread's steps follow the plan's REDUCE loop, so the plan is required.
      if (!has_plan)
        reject("a grouped reduction requires its stage plan");
      // A warp's 32 lanes, then up to 32 warps, then up to 32 blocks: bounded
      // before they size the block and the grid. A split changes neither, and
      // a grouped stage has no lanes.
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
      if (s.tile_m || s.tile_n || s.tile_k || l.lhs_buffer || l.rhs_buffer || l.shared_bytes ||
          l.block_x != outputs * static_cast<uint64_t>(tree.threads) ||
          (static_cast<uint64_t>(l.output_numel) + outputs - 1) / outputs *
                  static_cast<uint64_t>(tree.blocks) != l.grid_x)
        reject("invalid grouped reduction schedule or grid");
    } else if (s.kind == ScheduleKind::Scalar && block_local(s)) {
      // The blocks and their threads follow the stage's nest, so the plan is required.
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
      if (s.tile_m || s.tile_n || s.tile_k || l.lhs_buffer || l.rhs_buffer || l.block_x != threads ||
          l.grid_x != blocks || l.shared_bytes % sizeof(float) || l.shared_bytes > 48 * 1024u ||
          (!shares && l.shared_bytes))
        reject("invalid block-local schedule or grid");
    } else if (s.kind == ScheduleKind::Scalar) {
      // One thread per iteration, each writing an output per lane.
      uint64_t lanes = 1;
      for (const Transform &t : s.transforms)
        if (t.kind == TransformKind::Unroll) {
          if (t.amount < 2 || lanes > static_cast<uint64_t>(max_unrolled_lanes / t.amount))
            reject("invalid unrolled lanes");
          lanes *= static_cast<uint64_t>(t.amount);
        }
      // A padded nest runs the positions of its padded index.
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
      if (s.tile_m || s.tile_n || s.tile_k || l.lhs_buffer || l.rhs_buffer ||
          l.shared_bytes || l.block_x != 256 || positions % lanes ||
          (positions / lanes + 255) / 256 != l.grid_x)
        reject("invalid scalar schedule or grid");
    } else if (s.kind == ScheduleKind::CudaMatmul) {
      const uint64_t t = static_cast<uint64_t>(cuda_matmul_tile(s));
      if (!t || l.shared_bytes != t * 16 * 2 * sizeof(float) || l.block_x != 256 ||
          l.lhs_buffer >= k.bindings.size() ||
          l.rhs_buffer >= k.bindings.size() ||
          !std::binary_search(l.read_buffers.begin(), l.read_buffers.end(), l.lhs_buffer) ||
          !std::binary_search(l.read_buffers.begin(), l.read_buffers.end(), l.rhs_buffer))
        reject("invalid tiled matmul schedule, operands or shared memory");
      // An operand read in place through a reshape or permute declares its
      // shape; it must cover exactly the buffer it reads.
      const auto &lhs_buffer = k.bindings[l.lhs_buffer], &rhs_buffer = k.bindings[l.rhs_buffer];
      const auto &a = l.lhs_shape.empty() ? lhs_buffer.shape : l.lhs_shape;
      const auto &rhs = l.rhs_shape.empty() ? rhs_buffer.shape : l.rhs_shape;
      if (a.size() < 2 || rhs.size() < 2 ||
          static_cast<size_t>(checked_numel(a)) != lhs_buffer.numel ||
          static_cast<size_t>(checked_numel(rhs)) != rhs_buffer.numel ||
          matmul_shape(a, rhs) != b.shape)
        reject("invalid tiled matmul operand or destination shape");
      uint64_t m = a[a.size() - 2], n = rhs.back(), inner = a.back();
      if (!m || !n || !inner)
        reject("tiled matmul requires nonempty matrices and K");
      uint64_t batches = static_cast<uint64_t>(b.numel) / m / n;
      uint64_t grid = batches * ((m + t - 1) / t) * ((n + t - 1) / t);
      if (grid > std::numeric_limits<uint32_t>::max() || grid != l.grid_x)
        reject("invalid tiled matmul grid");
    } else if (s.kind == ScheduleKind::CudaReduction) {
      // Layout is only derivable from the plan's REDUCE operand.
      if (!has_plan)
        reject("CUDA reduction schedule requires its stage plan");
      const auto *layout = cuda_reduction_layout(s);
      if (!layout || s.tile_m || s.tile_n || s.tile_k || l.lhs_buffer || l.rhs_buffer ||
          l.block_x != layout->threads || l.shared_bytes != layout->shared_bytes ||
          layout->blocks(l.output_numel) != l.grid_x)
        reject("invalid CUDA reduction schedule or grid");
    } else if (s.kind == ScheduleKind::CudaScatter) {
      // One warp per chunk of a table row, eight to a block.
      if (!has_plan)
        reject("CUDA scatter schedule requires its stage plan");
      if (s.tile_m || s.tile_n || s.tile_k || l.lhs_buffer || l.rhs_buffer ||
          l.shared_bytes || l.block_x != 256 ||
          (cuda_scatter_chunks(*planned[i]->compute).warps() + 7) / 8 != l.grid_x)
        reject("invalid CUDA scatter schedule or grid");
    } else if (s.kind == ScheduleKind::CudaTreeRow) {
      // The row count comes from the plan's row group.
      if (!has_plan)
        reject("CUDA row schedule requires its stage plan");
      const auto group = row_group(planned[i]->value, materialized);
      uint64_t t = s.reduction_chunk;
      if (!group || s.tile_m || s.tile_n || s.tile_k || t < 32 || t > 256 || (t & (t - 1)) ||
          l.lhs_buffer || l.rhs_buffer || l.shared_bytes || l.block_x != t ||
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
    copy->permutation = node->permutation;
    copy->axis = node->axis;
    copy->starts = node->starts;
    copy->steps = node->steps;
    copy->tensor = node->op == Op::ARRAY ? node->tensor : nullptr;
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

constexpr size_t candidate_source_limit = 2 * 1024 * 1024;
constexpr size_t candidate_launch_limit = 64;
constexpr size_t workspace_limit = 64 * 1024 * 1024;

bool tile_eligible(const StagePlan &stage) {
  const auto &m = stage.compute;
  if (!m || m->op != Op::MATMUL || m->src[0]->shape.size() < 2 ||
      m->src[1]->shape.size() < 2 || m->src[0]->shape.back() == 0 ||
      checked_numel(stage.value->shape) == 0)
    return false;
  const auto &a = m->src[0]->shape, &b = m->src[1]->shape;
  uint64_t batches = static_cast<uint64_t>(checked_numel(m->shape)) /
                     static_cast<uint64_t>(a[a.size() - 2]) / b.back();
  uint64_t grid = batches * ((uint64_t(a[a.size() - 2]) + 15) / 16) *
                  ((uint64_t(b.back()) + 15) / 16);
  return grid && grid <= std::numeric_limits<uint32_t>::max();
}

bool tuning_admitted(const GeneratedKernel &k) {
  if (k.launches.empty() || k.launches.size() > candidate_launch_limit ||
      k.source.size() > candidate_source_limit ||
      k.kernel_name.size() > candidate_source_limit || k.bindings.size() > 256 ||
      k.plan.stages.size() > 256)
    return false;
  if (std::none_of(k.plan.stages.begin(), k.plan.stages.end(), tile_eligible))
    return false;
  size_t diagnostics = 0;
  for (const auto &stage : k.plan.stages) {
    if (stage.reason.size() > 65536 - diagnostics) return false;
    diagnostics += stage.reason.size();
  }
  // Distinct workspaces dominate either shared candidate's scratch requirement.
  size_t bytes = 0;
  for (const auto &b : k.bindings) {
    size_t copies = b.role == BufferRole::Input ? 2 : 4;
    if (b.byte_size > (workspace_limit - bytes) / copies) return false;
    bytes += b.byte_size * copies;
    if (copies * 256 > workspace_limit - bytes) return false;
    bytes += copies * 256;
  }
  // Bound optional cloning before retaining any nodes, including oversized Args.
  std::unordered_set<const IOp *> seen;
  std::vector<const IOp *> pending{k.plan.root.get()};
  size_t words = 0, args = 0;
  while (!pending.empty()) {
    const auto *node = pending.back(); pending.pop_back();
    if (!seen.insert(node).second) continue;
    if (seen.size() > 4096) return false;
    size_t n = node->shape.size() + node->src.size() + node->reduction.axes.size();
    if (n > 16384 - words) return false;
    words += n;
    if (const auto *text = std::get_if<std::string>(&node->arg)) {
      if (text->size() > 65536 - args) return false;
      args += text->size();
    }
    for (const auto &child : node->src) pending.push_back(child.get());
  }
  // Actual compiler identity is checked later; this only admits graph storage.
  CudaTuneIdentity identity{{cuda_key_serializer_version, cuda_key_numerical_version,
      cuda_key_planner_version, cuda_key_passes_version, cuda_key_codegen_version,
      cuda_key_candidates_version, cuda_key_allocator_version, "admission"},
      12,0,1,1,1,0,1,1,1,1,{}, {},false};
  return make_cuda_semantic_key(k.plan, k.bindings, identity).has_value();
}

bool same_source(const std::string &a, const std::vector<KernelLaunch> &al,
                 const std::string &b, const std::vector<KernelLaunch> &bl) {
  if (al.size() != bl.size()) return false;
  size_t ap = 0, bp = 0;
  for (size_t i = 0; i < al.size(); ++i) {
    auto an = a.find(al[i].entry_name, ap), bn = b.find(bl[i].entry_name, bp);
    if (an == std::string::npos || bn == std::string::npos ||
        std::string_view(a).substr(ap, an - ap) !=
        std::string_view(b).substr(bp, bn - bp)) return false;
    ap = an + al[i].entry_name.size(); bp = bn + bl[i].entry_name.size();
    auto ac = al[i], bc = bl[i]; ac.entry_name.clear(); bc.entry_name.clear();
    if (!same_launch(ac, bc)) return false;
  }
  return std::string_view(a).substr(ap) == std::string_view(b).substr(bp);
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
  struct FrozenCudaSemantics {
    const KernelPlan plan;
    const std::vector<BufferBinding> bindings;
    const std::string source;
    const std::vector<KernelLaunch> launches;
    const X86ABI x86_abi;
    const ScheduleMode schedule;
    FrozenCudaSemantics(KernelPlan plan, const GeneratedKernel &k)
        : plan(std::move(plan)), bindings(k.bindings), source(k.source),
          launches(k.launches), x86_abi(k.x86_abi), schedule(k.schedule) {}
  };
  std::unique_ptr<const FrozenCudaSemantics> frozen;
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

bool CudaAccessPlan::tuning_eligible() const noexcept { return bool(impl->frozen); }
std::optional<CudaSemanticKey>
CudaAccessPlan::tuning_key(const CudaTuneIdentity &identity) const {
  if (!impl->frozen) return std::nullopt;
  return make_cuda_semantic_key(impl->frozen->plan, impl->frozen->bindings, identity);
}

CudaCandidateCode CudaAccessPlan::candidate(CudaTuneCandidate choice,
    const std::string &name, bool reuse_scratch) const {
  if (!impl->frozen) reject("no admitted tuning semantics");
  if (choice != CudaTuneCandidate::Scalar && choice != CudaTuneCandidate::Tile16)
    reject("unknown tuning candidate");
  const auto &f = *impl->frozen;
  auto plan = snapshot_plan(f.plan);
  bool schedules_match = true;
  for (auto &stage : plan.stages) if (tile_eligible(stage)) {
    // The tiled candidate keeps a requested register tile, and a tile
    // requested as transformations; tile16 replaces the rest.
    const int t = cuda_matmul_tile(stage.schedule) == 64 ? 64 : 16;
    auto schedule = choice == CudaTuneCandidate::Scalar ? StageSchedule{} :
                    block_local(stage.schedule) ? stage.schedule :
                    StageSchedule{ScheduleKind::CudaMatmul,t,t,16,0,0};
    if (stage.schedule != schedule) {
      schedules_match = false;
      stage.reason = choice == CudaTuneCandidate::Scalar ? "tuning candidate scalar"
                                                         : "tuning candidate tile" + std::to_string(t);
      if (stage.compute != stage.value) stage.reason += "; fused matmul epilogue";
    }
    stage.schedule = schedule;
  }
  validate_plan(plan, genType::CUDA);
  auto code = generate_cuda(plan, name, candidate_source_limit);
  if (code.launches.size() > candidate_launch_limit)
    throw CudaSourceLimit();
  bool matches = schedules_match && same_source(f.source, f.launches, code.source, code.launches);
  auto p = std::make_unique<Impl>();
  p->allocate(f.bindings, &code.launches, reuse_scratch);
  GeneratedKernel generated{std::move(code.source), name, genType::CUDA, f.x86_abi,
                            f.bindings, std::move(code.launches), {}, std::move(plan), f.schedule};
  auto access = std::shared_ptr<const CudaAccessPlan>(new CudaAccessPlan(std::move(p)));
  return {std::move(generated), std::move(access), matches};
}

std::shared_ptr<const CudaAccessPlan>
prepare_cuda_access(const GeneratedKernel &k, bool reuse_scratch) {
  return prepare_cuda_access(k, CudaAccessRequest{reuse_scratch, false});
}

std::shared_ptr<const CudaAccessPlan>
prepare_cuda_access(const GeneratedKernel &k, CudaAccessRequest request) {
  bool has_plan = validate_metadata(k);
  auto p = std::make_unique<CudaAccessPlan::Impl>();
  bool verified = false;
  KernelPlan snapshot;
  bool admitted = has_plan && request.tuning && tuning_admitted(k);
  if (has_plan) {
    if (admitted) snapshot = snapshot_plan(k.plan);
    // Launch agreement remains mandatory for edited or oversized ordinary source.
    auto expected = generate_cuda(admitted ? snapshot : k.plan, k.kernel_name);
    validate_launches(k, expected);
    verified = (request.reuse_scratch || request.tuning) && k.source == expected.source;
  }
  if (admitted && verified)
    p->frozen = std::make_unique<const CudaAccessPlan::Impl::FrozenCudaSemantics>(
        std::move(snapshot), k);
  p->allocate(k.bindings, verified ? &k.launches : nullptr, request.reuse_scratch);
  return std::shared_ptr<const CudaAccessPlan>(new CudaAccessPlan(std::move(p)));
}
} // namespace cuda_detail
