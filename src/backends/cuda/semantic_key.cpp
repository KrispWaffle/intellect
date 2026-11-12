#include "backends/cuda/semantic_key.hpp"
#include <bit>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>

namespace cuda_detail {
namespace {
constexpr size_t key_limit = 64 * 1024;
constexpr size_t node_limit = 4096;
constexpr size_t word_limit = 16384;
constexpr size_t buffer_limit = 256;
constexpr size_t stage_limit = 256;
struct AdmissionLimit {};
[[noreturn]] void reject(const char *s) {
  throw std::invalid_argument(std::string("cuda semantic key: ") + s);
}
void admit(size_t count, size_t limit) {
  if (count > limit) throw AdmissionLimit{};
}
struct Writer {
  std::vector<uint8_t> bytes;
  void room(size_t n) {
    if (n > key_limit - bytes.size()) throw AdmissionLimit{};
    if (bytes.capacity() < bytes.size() + n) bytes.reserve(key_limit);
  }
  void u8(uint8_t v) { room(1); bytes.push_back(v); }
  void u32(uint32_t v) {
    room(4);
    for (int i = 0; i < 4; ++i) bytes.push_back(uint8_t(v >> (8 * i)));
  }
  void count(size_t n) {
    admit(n, key_limit);
    u32(static_cast<uint32_t>(n));
  }
  void raw(std::span<const uint8_t> v) {
    room(v.size()); bytes.insert(bytes.end(), v.begin(), v.end());
  }
  void text(const std::string &v) {
    admit(v.size(), key_limit - 4);
    room(v.size() + 4);
    count(v.size());
    raw({reinterpret_cast<const uint8_t *>(v.data()), v.size()});
  }
  void shape(const std::vector<int> &v) {
    count(v.size());
    for (int d : v) {
      if (d < 0) reject("negative shape dimension");
      u32(static_cast<uint32_t>(d));
    }
  }
};
uint8_t op_tag(Op op) {
  switch (op) {
  case Op::ARRAY: return 1;
  case Op::CONST: return 2;
  case Op::ADD: return 3;
  case Op::SUB: return 4;
  case Op::MUL: return 5;
  case Op::DIV: return 6;
  case Op::MATMUL: return 7;
  case Op::REDUCE: return 8;
  case Op::MINIMUM: return 9;
  case Op::MAXIMUM: return 10;
  case Op::CMPLT: return 11;
  case Op::CMPEQ: return 12;
  case Op::EXP: return 13;
  case Op::LOG: return 14;
  case Op::SQRT: return 15;
  case Op::RESHAPE: return 16;
  case Op::PERMUTE: return 17;
  case Op::EXPAND: return 18;
  case Op::WHERE: return 19;
  case Op::GATHER: return 20;
  case Op::SCATTER_ADD: return 21;
  case Op::ABS: return 22;
  case Op::TANH: return 23;
  case Op::ERF: return 24;
  case Op::POW: return 25;
  case Op::SIN: return 26;
  case Op::COS: return 27;
  case Op::SCATTER: return 28;
  case Op::SLICE: return 29;
  case Op::PAD: return 30;
  case Op::RAND: return 31;
  default: reject("unsupported operation");
  }
}
uint8_t role_tag(BufferRole role) {
  switch (role) {
  case BufferRole::Input: return 1;
  case BufferRole::Scratch: return 2;
  case BufferRole::Output: return 3;
  default: reject("unknown buffer role");
  }
}
uint8_t reduction_tag(ReduceKind kind) {
  switch (kind) {
  case ReduceKind::Sum: return 1;
  case ReduceKind::Mean: return 2;
  case ReduceKind::Min: return 3;
  case ReduceKind::Max: return 4;
  default: reject("unknown reduction kind");
  }
}
void schedule(Writer &out, const StageSchedule &s) {
  switch (s.kind) {
  case ScheduleKind::Scalar: out.u8(1); break;
  case ScheduleKind::CudaMatmul: out.u8(2); break;
  case ScheduleKind::CudaReduction: out.u8(4); break;
  case ScheduleKind::CudaTreeReduction: out.u8(5); break;
  case ScheduleKind::CudaRow: out.u8(6); break;
  case ScheduleKind::CudaTreeRow: out.u8(7); break;
  case ScheduleKind::CudaScatter: out.u8(8); break;
  default: reject("unknown schedule kind");
  }
  for (int n : {s.tile_m, s.tile_n, s.tile_k, s.output_block, s.reduction_chunk}) {
    if (n < 0) reject("negative schedule field");
    out.u32(static_cast<uint32_t>(n));
  }
  // Only tree reductions encode a split, so other schedules keep their bytes.
  if (s.kind == ScheduleKind::CudaTreeReduction) {
    if (s.reduction_blocks < 0) reject("negative schedule field");
    out.u32(static_cast<uint32_t>(s.reduction_blocks));
  } else if (s.reduction_blocks) {
    reject("unexpected reduction block split");
  }
  // Only a transformed schedule encodes its transformations, so the others
  // keep their bytes.
  for (const Transform &t : s.transforms) {
    if (t.axis < 0 || t.amount < 0) reject("negative transformation field");
    out.u8(static_cast<uint8_t>(0x80 + static_cast<int>(t.kind)));
    out.u32(static_cast<uint32_t>(t.axis));
    out.u32(static_cast<uint32_t>(t.amount));
  }
}
void identity(Writer &out, const CudaTuneIdentity &i) {
  const auto &v = i.versions;
  for (uint32_t n : {v.serializer, v.numerical, v.planner, v.passes,
                     v.codegen, v.candidates, v.allocator}) {
    if (!n) reject("zero version");
    out.u32(n);
  }
  if (v.host_build.empty()) reject("empty host build identity");
  const int fields[] = {i.nvrtc_major, i.nvrtc_minor, i.driver_version,
      i.compute_target, i.compute_major, i.compute_minor, i.max_grid_x,
      i.max_block_x, i.max_threads_per_block, i.max_shared_bytes_per_block};
  for (size_t k = 0; k < std::size(fields); ++k) {
    if (fields[k] < 0 || (!fields[k] && k != 1 && k != 5))
      reject("invalid compiler or device limit");
  }
  out.text(v.host_build);
  for (int n : fields) out.u32(static_cast<uint32_t>(n));
  out.raw(i.device_uuid);
  out.u8(i.reuse_scratch ? 1 : 0);
  out.count(i.nvrtc_options.size());
  for (const auto &option : i.nvrtc_options) {
    if (option.empty() || option.find('\0') != std::string::npos)
      reject("invalid NVRTC option");
    out.text(option);
  }
}
struct Visit {
  const IOp *node;
  size_t next = 0;
};
struct RecordLess {
  bool operator()(const std::vector<uint8_t> &a,
                  const std::vector<uint8_t> &b) const {
    for (size_t n = 0; n < a.size() && n < b.size(); ++n)
      if (a[n] != b[n]) return a[n] < b[n];
    return a.size() < b.size();
  }
};
struct NodeState {
  bool done = false;
  uint32_t canonical = 0;
};
struct CanonicalGraph {
  std::unordered_map<const IOp *, NodeState> state;
  std::vector<const IOp *> order;
};
CanonicalGraph bounded_graph(const IOp *root) {
  if (!root) reject("null root");
  CanonicalGraph graph;
  std::vector<Visit> stack;
  size_t words = 0;
  auto enter = [&](const IOp *n) {
    if (!n) reject("null graph source");
    op_tag(n->op);
    if (n->dtype != Dtype::FLOAT) reject("non-float graph node");
    size_t arity = n->op == Op::ARRAY || n->op == Op::CONST ? 0 :
                   n->op == Op::REDUCE || n->op == Op::EXP ||
                   n->op == Op::LOG || n->op == Op::SQRT ||
                   n->op == Op::ABS || n->op == Op::TANH || n->op == Op::ERF ||
                   n->op == Op::SIN || n->op == Op::COS || n->op == Op::RAND ||
                   n->op == Op::RESHAPE || n->op == Op::PERMUTE ||
                   n->op == Op::EXPAND || n->op == Op::SLICE ||
                   n->op == Op::PAD ? 1 :
                   n->op == Op::WHERE || n->op == Op::SCATTER ||
                   n->op == Op::SCATTER_ADD ? 3 : 2;
    if (n->src.size() != arity) reject("invalid operation arity");
    if ((n->op == Op::CONST && !n->shape.empty()) ||
        ((n->op == Op::CONST || n->op == Op::PAD) && !std::holds_alternative<float>(n->arg)))
      reject("invalid float constant");
    if (n->op == Op::REDUCE) reduction_tag(n->reduction.kind);
    admit(n->shape.size(), word_limit);
    if (n->op == Op::REDUCE) admit(n->reduction.axes.size(), word_limit);
    if (n->op == Op::PERMUTE) admit(n->permutation.size(), word_limit);
    admit(n->starts.size() + n->steps.size(), word_limit);
    auto add = n->shape.size() + arity +
               (n->op == Op::REDUCE ? n->reduction.axes.size() : 0) +
               (n->op == Op::PERMUTE ? n->permutation.size() : 0) +
               n->starts.size() + n->steps.size();
    if (add > word_limit - words) throw AdmissionLimit{};
    words += add;
    element_count(n->shape);
    admit(graph.state.size() + 1, node_limit);
    graph.state.emplace(n, NodeState{});
    stack.push_back({n});
  };
  enter(root);
  while (!stack.empty()) {
    auto &f = stack.back();
    if (f.next == f.node->src.size()) {
      graph.state.at(f.node).done = true;
      graph.order.push_back(f.node);
      stack.pop_back();
      continue;
    }
    const auto *child = f.node->src[f.next++].get();
    if (!child) reject("null graph source");
    auto it = graph.state.find(child);
    if (it == graph.state.end()) enter(child);
    else if (!it->second.done) reject("cycle in graph");
  }
  return graph;
}
std::optional<CudaSemanticKey> make_key(const KernelPlan &plan,
    std::span<const BufferBinding> bindings, const CudaTuneIdentity &i) {
  Writer out;
  out.raw(std::array<uint8_t, 4>{'I','C','T','K'});
  out.u32(cuda_key_serializer_version);
  identity(out, i);
  auto graph = bounded_graph(plan.root.get());
  admit(plan.buffer_specs.size(), buffer_limit);
  admit(plan.stages.size(), stage_limit);
  if (bindings.size() != plan.buffer_specs.size() || bindings.empty())
    reject("binding coverage mismatch");
  size_t words = 0;
  for (const auto &b : plan.buffer_specs) {
    if (!b.source || !graph.state.count(b.source.get()))
      reject("buffer source outside root graph");
    role_tag(b.role);
    admit(b.shape.size(), word_limit - words);
    words += b.shape.size();
  }
  for (const auto &s : plan.stages) {
    if (!s.value || !graph.state.count(s.value.get()) ||
        (s.compute && !graph.state.count(s.compute.get())))
      reject("stage outside root graph");
    admit(s.read_buffers.size(), word_limit - words);
    words += s.read_buffers.size();
  }
  // Admission precedes the shared validator's temporary graph/partition tables.
  validate_plan(plan, genType::CUDA);
  std::unordered_map<const IOp *, uint32_t> inputs;
  for (size_t n = 0; n < bindings.size(); ++n) {
    const auto &b = bindings[n];
    const auto &spec = plan.buffer_specs[n];
    size_t count = static_cast<size_t>(checked_numel(spec.shape));
    if (b.argument_index != n || b.role != spec.role || b.dtype != Dtype::FLOAT ||
        b.shape != spec.shape || b.numel != count || b.byte_size != count * 4)
      reject("binding metadata mismatch");
    if (b.role == BufferRole::Input) {
      if (!b.input || b.input.get() != spec.source->tensor.get())
        reject("input binding identity mismatch");
      inputs.emplace(spec.source.get(), static_cast<uint32_t>(inputs.size()));
    } else if (b.input) reject("non-input binding owns Tensor");
  }
  std::map<std::vector<uint8_t>, uint32_t, RecordLess> canonical;
  Writer records;
  size_t record_bytes = 0;
  for (const auto *node : graph.order) {
    Writer record;
    record.u8(op_tag(node->op));
    record.u8(1); // float32
    record.shape(node->shape);
    record.count(node->src.size());
    for (const auto &child : node->src)
      record.u32(graph.state.at(child.get()).canonical);
    if (node->op == Op::ARRAY) record.u32(inputs.at(node));
    if (node->op == Op::CONST || node->op == Op::PAD)
      record.u32(std::bit_cast<uint32_t>(std::get<float>(node->arg)));
    if (node->op == Op::RAND) {
      if (!std::holds_alternative<int>(node->arg)) reject("invalid random stream");
      record.u32(std::bit_cast<uint32_t>(std::get<int>(node->arg)));
    }
    if (node->op == Op::REDUCE) {
      record.u8(reduction_tag(node->reduction.kind));
      record.shape(node->reduction.axes);
      record.u8(node->reduction.keepdims ? 1 : 0);
    }
    if (node->op == Op::PERMUTE) record.shape(node->permutation);
    if (node->op == Op::SLICE || node->op == Op::PAD) {
      record.shape(node->starts);
      record.shape(node->steps);
    }
    if (has_axis(node->op)) {
      if (node->axis < 0) reject("negative gather axis");
      record.u32(static_cast<uint32_t>(node->axis));
    }
    auto found = canonical.find(record.bytes);
    if (found != canonical.end()) {
      graph.state.at(node).canonical = found->second;
      continue;
    }
    if (record.bytes.size() > key_limit - record_bytes) throw AdmissionLimit{};
    record_bytes += record.bytes.size();
    uint32_t id = static_cast<uint32_t>(canonical.size());
    records.count(record.bytes.size()); records.raw(record.bytes);
    graph.state.at(node).canonical = id;
    // Copy exact size, not the checked writer's reserved capacity.
    std::vector<uint8_t> exact(record.bytes.begin(), record.bytes.end());
    canonical.emplace(std::move(exact), id);
  }
  out.count(canonical.size()); out.raw(records.bytes);
  out.u32(graph.state.at(plan.root.get()).canonical);
  out.shape(plan.root->shape);
  out.count(inputs.size());
  for (const auto &spec : plan.buffer_specs) if (spec.role == BufferRole::Input) {
    out.u32(inputs.at(spec.source.get()));
    out.u32(graph.state.at(spec.source.get()).canonical);
    out.u8(1); out.shape(spec.shape);
  }
  out.count(plan.buffer_specs.size());
  for (const auto &spec : plan.buffer_specs) {
    out.u8(role_tag(spec.role)); out.u8(1); out.shape(spec.shape);
    out.u32(graph.state.at(spec.source.get()).canonical);
  }
  out.count(plan.stages.size());
  for (const auto &s : plan.stages) {
    out.u32(graph.state.at(s.value.get()).canonical);
    out.u8(s.compute ? 1 : 0);
    if (s.compute) out.u32(graph.state.at(s.compute.get()).canonical);
    out.count(s.destination_buffer);
    out.count(s.read_buffers.size());
    for (size_t r : s.read_buffers) out.count(r);
    schedule(out, s.schedule);
  }
  return CudaSemanticKey{std::move(out.bytes)};
}
}
std::optional<CudaSemanticKey> make_cuda_semantic_key(const KernelPlan &plan,
    std::span<const BufferBinding> bindings, const CudaTuneIdentity &i) {
  try { return make_key(plan, bindings, i); }
  catch (const AdmissionLimit &) { return std::nullopt; }
}
}
