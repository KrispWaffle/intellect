#include "backends/cuda/access.hpp"
#include "backends/cuda/render.hpp"
#include "compiler/kernel_internal.hpp"
#include <algorithm>
#include <bit>
#include <cctype>
#include <cstdint>
#include <limits>
#include <optional>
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
      const auto walk = cuda_walk_columns(*planned[i]->compute);
      if (!walk || l.shared_bytes || l.block_x != 256 ||
          (static_cast<uint64_t>(walk->threads()) + 255) / 256 != l.grid_x)
        reject("invalid CUDA walk schedule or grid");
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

std::optional<StageSchedule> tile16(const StagePlan &stage) {
  StagePlan scalar = stage;
  scalar.schedule = {};
  try {
    return shared_tile(scalar, 1);
  } catch (const std::invalid_argument &) {
    return std::nullopt;
  }
}
bool tile_eligible(const StagePlan &stage) { return tile16(stage).has_value(); }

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
  size_t bytes = 0;
  for (const auto &b : k.bindings) {
    size_t copies = b.role == BufferRole::Input ? 2 : 4;
    if (b.byte_size > (workspace_limit - bytes) / copies) return false;
    bytes += b.byte_size * copies;
    if (copies * 256 > workspace_limit - bytes) return false;
    bytes += copies * 256;
  }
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
  CudaTuneIdentity identity{1,1,0,1,1,1,1,{},{},false};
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
  if (choice != CudaTuneCandidate::Scalar && choice != CudaTuneCandidate::Tiled)
    reject("unknown tuning candidate");
  const auto &f = *impl->frozen;
  auto plan = snapshot_plan(f.plan);
  bool schedules_match = true;
  for (auto &stage : plan.stages) if (tile_eligible(stage)) {
    auto schedule = choice == CudaTuneCandidate::Scalar ? StageSchedule{} :
                    block_local(stage.schedule) ? stage.schedule : *tile16(stage);
    if (stage.schedule != schedule) {
      schedules_match = false;
      stage.reason = choice == CudaTuneCandidate::Scalar ? "tuning candidate scalar"
                                                         : "tuning candidate tile16";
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

namespace {
bool names(const std::string &source, const std::string &entry) {
  auto identifier = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
  for (auto at = source.find(entry); at != std::string::npos; at = source.find(entry, at + 1)) {
    auto end = at + entry.size();
    if ((!at || !identifier(source[at - 1])) && (end == source.size() || !identifier(source[end])))
      return true;
  }
  return false;
}
BufferBinding source_binding(size_t i, BufferRole role, const std::vector<int> &shape,
                             const std::string &name) {
  for (int d : shape)
    if (d < 1)
      reject(name + " has shape " + shape_to_str(shape) + "; every dimension must be at least 1");
  size_t numel = 0;
  try {
    numel = static_cast<size_t>(checked_numel(shape));
  } catch (const std::overflow_error &) {
    reject(name + " has shape " + shape_to_str(shape) + " with more than INT_MAX elements");
  }
  return {i, role, Dtype::FLOAT, shape, numel, numel * sizeof(float), nullptr};
}
}

void check_entry_parameters(std::string_view ptx, const std::string &entry, size_t pointers) {
  std::string code;
  for (size_t i = 0; i < ptx.size();) {
    if (ptx.substr(i, 2) == "//") i = std::min(ptx.find('\n', i), ptx.size());
    else if (ptx.substr(i, 2) == "/*") i = std::min(ptx.find("*/", i + 2), ptx.size() - 2) + 2;
    else if (ptx[i] == '"') {
      const auto start = i++;
      while (i < ptx.size() && ptx[i] != '"') i += ptx[i] == '\\' ? 2 : 1;
      i = std::min(i + 1, ptx.size());
      code.append(ptx.substr(start, i - start));
    } else code += ptx[i++];
  }
  const std::string head = ".entry " + entry + "(";
  const auto at = code.find(head);
  if (at == std::string::npos) return;
  const auto begin = at + head.size(), end = code.find(')', begin);
  if (end == std::string::npos) reject("PTX entry " + entry + " has no parameter list");
  size_t count = 0;
  for (auto list = std::string_view(code).substr(begin, end - begin); list.find(".param") != std::string_view::npos;
       ++count) {
    list.remove_prefix(list.find(".param"));
    const auto next = list.find(',');
    const auto param = list.substr(0, next);
    if ((param.rfind(".param .u64", 0) != 0 && param.rfind(".param .b64", 0) != 0) ||
        param.find('[') != std::string_view::npos)
      reject("entry " + entry + " parameter " + std::to_string(count) +
             " is not a 64-bit integer (.u64 or .b64), as a pointer is");
    list = next == std::string_view::npos ? std::string_view{} : list.substr(next);
  }
  if (count != pointers)
    reject("entry " + entry + " takes " + std::to_string(count) + " parameters, expected " +
           std::to_string(pointers) + " pointers: one per input, then the output");
}

GeneratedKernel source_kernel(CudaSourceKernel s) {
  constexpr std::uint32_t max_grid = std::numeric_limits<std::int32_t>::max(), max_block = 1024,
                          max_shared = 48 * 1024;
  if (s.source.empty())
    reject("source is empty");
  try {
    validate_kernel_name(s.entry);
  } catch (const std::exception &e) {
    reject("entry '" + s.entry + "' is not a valid kernel name (" + e.what() + ")");
  }
  if (!names(s.source, s.entry))
    reject("source never names entry '" + s.entry + "'");
  if (!s.grid || s.grid > max_grid)
    reject("grid must be between 1 and " + std::to_string(max_grid) + " blocks, got " +
           std::to_string(s.grid));
  if (!s.block || s.block > max_block)
    reject("block must be between 1 and " + std::to_string(max_block) + " threads, got " +
           std::to_string(s.block));
  if (s.shared_bytes > max_shared)
    reject("shared_bytes must be at most " + std::to_string(max_shared) + ", got " +
           std::to_string(s.shared_bytes));
  GeneratedKernel k;
  k.source = std::move(s.source);
  k.kernel_name = s.entry;
  k.backend = genType::CUDA;
  k.x86_abi = native_x86_abi;
  const size_t n = s.inputs.size();
  std::vector<size_t> reads(n);
  for (size_t i = 0; i < n; ++i) {
    k.bindings.push_back(source_binding(i, BufferRole::Input, s.inputs[i], "input " + std::to_string(i)));
    reads[i] = i;
  }
  k.bindings.push_back(source_binding(n, BufferRole::Output, s.output, "output"));
  k.launches.push_back({s.entry, s.grid, s.block, k.bindings.back().numel, n, std::move(reads), {},
                        s.shared_bytes});
  return k;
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
    const auto &plan = admitted ? snapshot : k.plan;
    if (request.reuse_scratch || request.tuning) {
      auto expected = generate_cuda(plan, k.kernel_name);
      validate_launches(k, expected.launches);
      verified = k.source == expected.source;
    } else {
      validate_launches(k, cuda_launches(plan, k.kernel_name));
    }
  }
  if (admitted && verified)
    p->frozen = std::make_unique<const CudaAccessPlan::Impl::FrozenCudaSemantics>(
        std::move(snapshot), k);
  p->allocate(k.bindings, verified ? &k.launches : nullptr, request.reuse_scratch);
  return std::shared_ptr<const CudaAccessPlan>(new CudaAccessPlan(std::move(p)));
}
}
