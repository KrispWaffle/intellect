#include "backends/cuda/render.hpp"
#include "backends/cuda/source_text.hpp"
#include <algorithm>
#include <bit>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

cuda_detail::CudaSourceLimit::CudaSourceLimit()
    : std::length_error("CUDA candidate source limit exceeded") {}

namespace {
using cuda_detail::CudaText;

std::string float_literal(float value) {
  char bits[32];
  std::snprintf(bits, sizeof(bits), "__uint_as_float(0x%08xu)", float_bits(value));
  return bits;
}

class ConstantDivision {
public:
  static std::string expression(const std::string &lhs, float divisor) {
    uint32_t bits = float_bits(divisor);
    const uint32_t magnitude = bits & 0x7fffffffu;
    const uint32_t exponent = magnitude >> 23;
    const bool normal_power = !(magnitude & 0x007fffffu) && exponent > 0 && exponent < 254;
    // 2^-127 is subnormal, but its reciprocal 2^127 is still normal.
    const bool half_min_normal = magnitude == 0x00400000u;
    const char *intrinsic = "__fdiv_rn";
    if (normal_power || half_min_normal) {
      // Scaling by an exact normal reciprocal has the same single rounding as
      // division, including underflow. Construct its bits without host arithmetic.
      bits = (bits & 0x80000000u) |
             (half_min_normal ? 0x7f000000u : (254u - exponent) << 23);
      intrinsic = "__fmul_rn";
    }
    return std::string(intrinsic) + "(" + lhs + ", " + float_literal(std::bit_cast<float>(bits)) +
           ")";
  }
};

// RAND's float from the unsigned int h that c_rand_hash declares.
std::string rand_value(const std::string &h) {
  return "__fmul_rn(__uint2float_rn(" + h + " >> 8), " + float_literal(0x1p-24f) + ")";
}

std::vector<std::string> rand_hash(const std::string &h, const std::string &seed,
                                   const std::string &index, const IOp &node) {
  return c_rand_hash(h, "__float_as_uint(" + seed + ")", index,
                     static_cast<uint32_t>(std::get<int>(node.arg)));
}

// MINIMUM/MAXIMUM keep a when it is better or NaN and otherwise take b, so NaN
// propagates and a tie takes the right operand, as the scalar recurrence does.
std::string keeps_left(Op op, const std::string &a, const std::string &b) {
  return "(" + a + (op == Op::MINIMUM ? " < " : " > ") + b + " || " + a + " != " + a + ")";
}

// The one CUDA spelling of each elementwise operation, over its operands'
// expressions. Scalar and row stages both emit through it.
std::string elementwise_expression(const IOp &node, const std::vector<std::string> &args) {
  auto call = [&](const char *function) {
    std::string text = std::string(function) + "(" + args[0];
    for (size_t i = 1; i < args.size(); i++)
      text += ", " + args[i];
    return text + ")";
  };
  switch (node.op) {
  case Op::ADD:
    return call("__fadd_rn");
  case Op::SUB:
    return call("__fsub_rn");
  case Op::MUL:
    return call("__fmul_rn");
  case Op::DIV:
    if (node.src[1]->op == Op::CONST)
      return ConstantDivision::expression(args[0], std::get<float>(node.src[1]->arg));
    return call("__fdiv_rn");
  case Op::MINIMUM:
  case Op::MAXIMUM:
    return keeps_left(node.op, args[0], args[1]) + " ? " + args[0] + " : " + args[1];
  case Op::CMPLT:
  case Op::CMPEQ:
    return "(" + args[0] + (node.op == Op::CMPLT ? " < " : " == ") + args[1] +
           ") ? __uint_as_float(0x3f800000u) : __uint_as_float(0u)";
  case Op::WHERE:
    return "(" + args[0] + " != 0.0f) ? " + args[1] + " : " + args[2];
  case Op::EXP:
    return call("expf");
  case Op::LOG:
    return call("logf");
  case Op::SQRT:
    return call("__fsqrt_rn");
  case Op::ABS:
    return call("fabsf");
  case Op::TANH:
    return call("tanhf");
  case Op::ERF:
    return call("erff");
  case Op::POW:
    return call("powf");
  case Op::SIN:
    return call("sinf");
  case Op::COS:
    return call("cosf");
  default:
    throw std::logic_error("CUDA: no elementwise spelling for " + op_to_str(node.op));
  }
}

std::string int_literal(int value) {
  return value == INT_MIN ? std::string("(-2147483647 - 1)") : std::to_string(value);
}

std::string literal(const IOp &constant) {
  return constant.dtype == Dtype::FLOAT ? float_literal(std::get<float>(constant.arg))
                                        : int_literal(std::get<int>(constant.arg));
}

using Names = std::unordered_map<int, std::string>;

Names bind_externals(const Linearizer &lin, const KernelInfo &info,
                     const StageDescriptor &stage) {
  Names names;
  for (const auto &u : lin.iops)
    if (u->op == Op::DEFINE_GLOBAL)
      names[u->id] = param_name(info, std::get<int>(u->arg));
  for (const auto &u : stage.external_dependencies)
    if (u->op == Op::CONST)
      names[u->id] = literal(*u);
  return names;
}

template <class Emit>
void emit_instruction(const IOp &u, Names &names, Emit &emit) {
  auto val = [&](const IOpPtr &s) -> const std::string & { return names.at(s->id); };
  const std::string name = "v" + std::to_string(u.id);
  switch (u.op) {
  case Op::CONST:
    names[u.id] = literal(u);
    return;
  case Op::IADD:
  case Op::IMUL:
  case Op::IDIV:
  case Op::IREM: {
    const char *symbol = u.op == Op::IADD   ? " + "
                         : u.op == Op::IMUL ? " * "
                         : u.op == Op::IDIV ? " / " : " % ";
    emit("int ", name, " = ", val(u.src[0]), symbol, val(u.src[1]), ";");
    break;
  }
  case Op::INDEX: {
    const std::string &x = val(u.src[0]);
    const int bound = std::get<int>(u.arg);
    if (u.src.size() == 2) {
      const std::string d = "(" + x + " - " + val(u.src[1]) + ")";
      emit("int ", name, " = (unsigned)", d, " < ", bound, "u ? ", d, " : 0;");
    } else {
      emit("int ", name, " = (", x, " >= 0.0f && ", x, " < ",
           float_literal(static_cast<float>(bound)), ") ? __float2int_rz(", x, ") : 0;");
    }
    break;
  }
  case Op::ITOF:
    emit("float ", name, " = __int2float_rn(", val(u.src[0]), ");");
    break;
  case Op::LOAD:
    emit("float ", name, " = ", val(u.src[0]), "[", val(u.src[1]), "];");
    break;
  case Op::STORE:
    if (u.src.size() != 3)
      throw std::invalid_argument("CUDA: a masked STORE belongs to a stage of loop transformations");
    emit(val(u.src[0]), "[", val(u.src[1]), "] = ", val(u.src[2]), ";");
    return;
  case Op::DEFINE_ACC:
  case Op::READ_ACC:
    emit("float ", name, " = ", val(u.src[0]), ";");
    break;
  case Op::WRITE_ACC:
    emit(val(u.src[0]), " = ", val(u.src[1]), ";");
    return;
  case Op::RAND:
    for (const auto &line : rand_hash(name + "_h", val(u.src[0]), val(u.src[1]), u))
      emit(line);
    emit("float ", name, " = ", rand_value(name + "_h"), ";");
    break;
  default: {
    std::vector<std::string> args;
    for (const auto &operand : u.src)
      args.push_back(val(operand));
    emit("float ", name, " = ", elementwise_expression(u, args), ";");
  }
  }
  names[u.id] = name;
}

void parameters(const KernelInfo &info, CudaText &out) {
  // The kernel ABI keeps inputs disjoint from writable storage. Read-only
  // inputs may alias each other; scratch slots may be reused across stages.
  for (size_t i = 0; i < info.num_globals; ++i) {
    if (i) out << ", ";
    out << (info.roles[i] == BufferRole::Input
                ? "const float *__restrict__ " : "float *")
        << param_name(info, i);
  }
}

// Folds each lane's partial into lane 0 of its output. Sums add in a fixed
// shuffle tree. Min/max take the other partial when it is NaN and this one is
// not, or when neither is NaN and it is better or ties at a later index; NaN
// against NaN keeps the earlier index. That matches the sequential recurrence.
// With a split, each block stores its partial and the last block to finish
// folds all of them in block order, then rearms the completion count.
template <class Emit>
void tree_combine(const std::string &acc, const std::string &at, Op op, int lanes,
                  int split, const std::string &entry, Emit &emit) {
  const bool select = op != Op::ADD;
  auto shuffle = [&](const std::string &pad, int first) {
    emit(pad, "for (unsigned offset = ", first, "u; offset > 0u; offset >>= 1) {");
    emit(pad, "  const float other = __shfl_down_sync(0xffffffffu, ", acc, ", offset);");
    if (!select) {
      emit(pad, "  ", acc, " = __fadd_rn(", acc, ", other);");
    } else {
      emit(pad, "  const int other_at = __shfl_down_sync(0xffffffffu, ", at, ", offset);");
      emit(pad, "  if (other != other ? (", acc, " == ", acc, " || other_at < ", at,
           ") : (", acc, " == ", acc, " && (other", op == Op::MINIMUM ? " < " : " > ",
           acc, " || (other == ", acc, " && other_at > ", at, ")))) {");
      emit(pad, "    ", acc, " = other;");
      emit(pad, "    ", at, " = other_at;");
      emit(pad, "  }");
    }
    emit(pad, "}");
  };
  // Lanes at or past count never feed lane 0 at these offsets.
  auto fold = [&](int count, const std::string &value, const std::string &index) {
    emit("if (lane < 32u) {");
    emit("  if (lane < ", count, "u) {");
    emit("    ", acc, " = ", value, ";");
    if (select)
      emit("    ", at, " = ", index, ";");
    emit("  }");
    shuffle("  ", count / 2);
    emit("}");
  };
  shuffle("", std::min(lanes, 32) / 2);
  if (lanes > 32) {
    int warps = lanes / 32;
    emit("__shared__ float tree_value[", warps, "];");
    if (select)
      emit("__shared__ int tree_at[", warps, "];");
    emit("if (lane % 32u == 0u) {");
    emit("  tree_value[lane / 32u] = ", acc, ";");
    if (select)
      emit("  tree_at[lane / 32u] = ", at, ";");
    emit("}");
    emit("__syncthreads();");
    fold(warps, "tree_value[lane]", "tree_at[lane]");
  }
  if (split == 1)
    return;
  std::string slot = "tid * " + std::to_string(split) + "ull + ";
  emit("__shared__ bool tree_last;");
  emit("if (lane == 0u) {");
  emit("  ", entry, "_value[", slot, "part] = ", acc, ";");
  if (select)
    emit("  ", entry, "_at[", slot, "part] = ", at, ";");
  emit("  __threadfence();");
  emit("  tree_last = atomicAdd(&", entry, "_done[tid], 1u) == ", split - 1, "u;");
  emit("}");
  emit("__syncthreads();");
  emit("if (!tree_last) return;");
  // L2 loads: other blocks' partials never passed through this block's L1.
  fold(split, "__ldcg(&" + entry + "_value[" + slot + "lane])",
       "__ldcg(&" + entry + "_at[" + slot + "lane])");
  emit("if (lane == 0u) ", entry, "_done[tid] = 0u;");
}

// Scalar stages give each iteration one thread. When the stage's nest has
// Group axes (see cuda_tree), each output gets a thread per partial: the
// threads deal the reduction's steps among themselves, then fold their
// partials with warp shuffles and, past one warp, shared memory.
// Min/max lanes also track the last index of their selection, so the combine
// reproduces the sequential result, NaN and signed-zero ties included.
void scalar_stage(const Linearizer &lin, const KernelInfo &info,
                   const StageDescriptor &stage,
                   const std::string &entry_name, CudaText &out,
                   const StageSchedule &schedule = {}) {
  size_t indent_level = 1;
  auto emit = [&](const auto &...parts) {
    if (indent_level > std::numeric_limits<size_t>::max() / 2)
      throw cuda_detail::CudaSourceLimit();
    out.spaces(indent_level * 2);
    (out << ... << parts);
    out << "\n";
  };

  const std::optional<CudaTree> shape = cuda_tree(schedule);
  const bool tree = shape.has_value();
  if (tree && !stage.reduction)
    throw std::invalid_argument(
        "CUDA: a grouped reduction needs one step loop that updates one accumulator");
  const StageReduction r = tree ? *stage.reduction : StageReduction{};
  const Op tree_op = r.update ? r.update->op : Op::ADD;
  const int lanes = tree ? shape->threads : 1;
  const int split = tree ? shape->blocks : 1;
  std::string at; // step index of a min/max accumulator's current selection

  if (split > 1) {
    // Zeroed at module load; the folding block rearms each count it consumes.
    uint64_t slots = static_cast<uint64_t>(stage.output_numel) * split;
    out << "__device__ float " << entry_name << "_value[" << slots << "];\n";
    if (tree_op != Op::ADD)
      out << "__device__ int " << entry_name << "_at[" << slots << "];\n";
    out << "__device__ unsigned " << entry_name << "_done[" << stage.output_numel
        << "];\n";
  }
  out << "extern \"C\" __global__ void "
      << entry_name << "(";
  parameters(info, out);
  out << ") {\n";
  // The threads of a block-local stage's block (see StageDescriptor::local).
  uint64_t block_threads = 1;
  for (size_t k = stage.loops.size() - stage.local; k < stage.loops.size(); k++)
    block_threads *= static_cast<uint64_t>(std::get<int>(stage.loops[k]->src[0]->arg));
  size_t shared_offset = 0;
  if (stage.local) {
    if (stage.shared_floats)
      emit("extern __shared__ float shared[];");
    emit("const unsigned long long tid = blockIdx.x, lid = threadIdx.x;");
  } else if (!tree) {
    emit("unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;");
  } else if (shape->outputs_per_block() > 1) {
    emit("const unsigned lane = threadIdx.x % ", lanes, "u;");
    emit("unsigned long long tid = (unsigned long long)blockIdx.x * ", shape->outputs_per_block(),
         "ull + threadIdx.x / ", lanes, "u;");
  } else if (split > 1) {
    emit("const unsigned lane = threadIdx.x;");
    emit("unsigned long long tid = blockIdx.x / ", split, "u;");
    emit("const unsigned long long part = blockIdx.x % ", split, "u;");
  } else {
    emit("const unsigned lane = threadIdx.x;");
    emit("unsigned long long tid = blockIdx.x;");
  }
  // All lanes of an output return together, so shuffles and barriers stay
  // uniform. A block-local stage launches exactly its blocks.
  if (!stage.local)
    emit("if (tid >= ", stage.iterations, "ull) return;");
  Names val_map = bind_externals(lin, info, stage);
  auto val = [&](const IOpPtr &u) -> const std::string & { return val_map.at(u->id); };

  for (size_t pos = stage.instruction_begin; pos < stage.instruction_end; pos++) {
    const auto &u = lin.iops[pos];
    std::string id = std::to_string(u->id);
    std::string name = "v" + id;
    switch (u->op) {
    case Op::LOOP: {
      std::string index = "i" + id;
      val_map[u->id] = index;
      if (const auto own = std::find(stage.loops.begin(), stage.loops.end(), u);
          own != stage.loops.end()) {
        // A thread runs one iteration of the stage's nest: its loop indices
        // are the digits of the thread's index, the outermost loop's first.
        // In a block-local stage the block's index has the digits of the
        // loops over blocks and the thread's index in its block the others'.
        const auto blocks_end = stage.loops.end() - static_cast<std::ptrdiff_t>(stage.local);
        const bool in_block = own >= blocks_end;
        const auto first = in_block ? blocks_end : stage.loops.begin();
        const auto last = in_block || !stage.local ? stage.loops.end() : blocks_end;
        const std::string source = in_block && stage.local ? "lid" : "tid";
        uint64_t inner = 1;
        for (auto loop = own + 1; loop != last; ++loop)
          inner *= static_cast<uint64_t>(std::get<int>((*loop)->src[0]->arg));
        std::string digit = inner == 1 ? source : source + " / " + std::to_string(inner) + "ull";
        if (own != first)
          digit = (inner == 1 ? digit : "(" + digit + ")") + " % " +
                  std::to_string(std::get<int>(u->src[0]->arg)) + "ull";
        emit("int ", index, " = (int)", inner == 1 && own == first ? digit : "(" + digit + ")", ";");
      } else if (std::find(stage.dealt.begin(), stage.dealt.end(), u) != stage.dealt.end()) {
        // The block's threads share the iterations, a thread every one of
        // them: neighbors take neighbors.
        // Unrolled: a thread copies a few elements of a tile. With every
        // copy of a 64x64 register tile at 1024^3 dealt so (RTX 5070, CUDA
        // 12.8, benchmarks/2026-11-12-cuda-shared-tiles/ablation.csv) the
        // stage took 0.288 ms, and 0.313 ms as a plain loop.
        emit("#pragma unroll");
        emit("for (int ", index, " = (int)lid; ", index, " < ", val(u->src[0]), "; ", index,
             " += ", block_threads, ") {");
        indent_level++;
      } else if (std::find(stage.shared_steps.begin(), stage.shared_steps.end(), u) !=
                 stage.shared_steps.end()) {
        // The same stage took 0.228 ms with a chunk's 16 steps unrolled
        // against 0.267 ms as a loop; a handwritten kernel of the tile took
        // 0.273 ms.
        emit("#pragma unroll 16");
        emit("for (int ", index, " = ", int_literal(std::get<int>(u->arg)), "; ", index, " < ",
             val(u->src[0]), "; ", index, "++) {");
        indent_level++;
      } else if (tree && u == r.loop) {
        // 64-bit stepping: the int bound may sit within one stride of INT_MAX.
        std::string first = split > 1 ? "(long long)(part * " + std::to_string(lanes) +
                                             "ull + lane)"
                                       : "(long long)lane";
        emit("for (long long ", index, "_ = ", int_literal(std::get<int>(u->arg)), " + ",
             first, "; ", index, "_ < ", val(u->src[0]), "; ", index, "_ += ",
             lanes * split, ") {");
        indent_level++;
        emit("int ", index, " = (int)", index, "_;");
      } else {
        emit("for (int ", index, " = ", int_literal(std::get<int>(u->arg)),
             "; ", index, " < ", val(u->src[0]), "; ", index, "++) {");
        indent_level++;
      }
      break;
    }
    case Op::ENDLOOP:
      if (std::find(stage.loops.begin(), stage.loops.end(), u->src[0]) == stage.loops.end()) {
        indent_level--;
        emit("}");
      }
      if (tree && u->src[0] == r.loop) {
        tree_combine(val(r.acc), at, tree_op, lanes, split, entry_name, emit);
        // All shuffles and barriers have finished. Only the result lane runs
        // mean's division and any row epilogue before storing the output.
        emit("if (lane != 0u) return;");
      }
      break;
    case Op::STORE: {
      // After the combine only lane 0 holds the whole reduction. A masked
      // STORE runs where each padded digit is a position of the output.
      std::string when = tree ? "lane == 0u" : "";
      for (size_t k = 3; k < u->src.size(); k++)
        when += (when.empty() ? "" : " && ") + val(u->src[k]->src[0]) + " < " +
                std::to_string(std::get<int>(u->src[k]->arg));
      emit(when.empty() ? "" : "if (" + when + ") ", val(u->src[0]), "[", val(u->src[1]),
           "] = ", val(u->src[2]), ";");
      break;
    }
    case Op::DEFINE_SHARED:
      val_map[u->id] = "(shared + " + std::to_string(shared_offset) + ")";
      shared_offset += static_cast<size_t>(std::get<int>(u->arg));
      break;
    case Op::BARRIER:
      emit("__syncthreads();");
      break;
    case Op::DEFINE_ACC:
    case Op::READ_ACC:
      emit_instruction(*u, val_map, emit);
      if (tree && u == r.acc && tree_op != Op::ADD) {
        // Every lane seeds with step 0; repeating it cannot change a min/max.
        at = name + "_at";
        emit("int ", at, " = 0;");
      }
      break;
    case Op::ADD:
    case Op::MINIMUM:
    case Op::MAXIMUM:
      if (!at.empty() && u == r.update) {
        const std::string a = val(u->src[0]), b = val(u->src[1]);
        // Taking the right operand moves the selection to this step.
        emit("const bool ", name, "_keep = ", keeps_left(u->op, a, b), ";");
        emit("float ", name, " = ", name, "_keep ? ", a, " : ", b, ";");
        emit("if (!", name, "_keep) ", at, " = ", val(r.loop), ";");
        val_map[u->id] = name;
        break;
      }
      emit_instruction(*u, val_map, emit);
      break;
    case Op::DEFINE_GLOBAL:
    case Op::BUFFER:
    case Op::ARRAY:
    case Op::REDUCE:
    case Op::MATMUL:
    case Op::RESHAPE:
    case Op::PERMUTE:
    case Op::EXPAND:
    case Op::DETACH:
    case Op::GATHER:
    case Op::SCATTER:
    case Op::SCATTER_ADD:
    case Op::SLICE:
    case Op::PAD:
      throw std::runtime_error("CUDA: unsupported stage instruction");
    default:
      emit_instruction(*u, val_map, emit);
    }
  }
  indent_level = 0;
  emit("}");
}

size_t buffer_index(const KernelPlan &plan, const IOpPtr &node) {
  for (size_t i = 0; i < plan.buffer_specs.size(); i++)
    if (plan.buffer_specs[i].source == node)
      return i;
  throw std::invalid_argument("CUDA: stage operand has no buffer");
}

// Loads a 32x32 tile of 32 outputs x 32 consecutive terms; each owner keeps
// its scalar order.
void reduction_stage(const KernelPlan &plan, const KernelInfo &info,
                      const StagePlan &stage, const KernelLaunch &launch,
                      CudaText &out) {
  const auto &reduce = stage.compute;
  ReduceKind kind = reduce->reduction.kind;
  bool select = kind == ReduceKind::Min || kind == ReduceKind::Max;
  auto layout = contiguous_layout(*reduce);
  if (layout.inner != 1 || layout.extent <= 0 ||
      static_cast<size_t>(layout.outer) != launch.output_numel)
    throw std::invalid_argument("CUDA: tiled reduction needs contiguous suffix axes");
  uint64_t count = layout.extent, outputs = layout.outer;
  std::string r = std::to_string(count) + "ull", o = std::to_string(outputs) + "ull";
  auto x = param_name(info, buffer_index(plan, reduce->src[0]));
  out << "extern \"C\" __global__ void " << launch.entry_name << "(";
  parameters(info, out);
  out << ") {\n"
      << "  extern __shared__ float tile[];\n"
      << "  const unsigned t = threadIdx.x;\n"
      << "  const unsigned long long first = (unsigned long long)blockIdx.x * 32ull;\n"
      << "  const bool owner = t < 32u && first + t < " << o << ";\n"
      << "  float acc = __uint_as_float(0u);\n"
      << "  for (unsigned long long base = 0; base < " << r << "; base += 32ull) {\n"
      << "    for (unsigned j = t; j < 1024u; j += 256u) {\n"
      << "      const unsigned long long row = first + j / 32u, col = base + j % 32u;\n"
      << "      tile[j / 32u * 33u + j % 32u] = (row < " << o << " && col < " << r
      << ") ? " << x << "[row * " << r << " + col] : __uint_as_float(0u);\n"
      << "    }\n"
      << "    __syncthreads();\n"
      << "    const int valid = (" << r << " - base < 32ull) ? (int)(" << r
      << " - base) : 32;\n"
      << "    if (owner) {\n";
  if (select) {
    // Seeded with the first element, so NaN and ties follow the scalar order.
    const char *less = kind == ReduceKind::Min ? " < " : " > ";
    out << "      int p = 0;\n"
        << "      if (base == 0ull) {\n"
        << "        acc = tile[t * 33u];\n"
        << "        p = 1;\n"
        << "      }\n"
        << "      for (; p < valid; p++) {\n"
        << "        float v = tile[t * 33u + p];\n"
        << "        acc = (acc" << less << "v || acc != acc) ? acc : v;\n"
        << "      }\n";
  } else {
    out << "      for (int p = 0; p < valid; p++)\n"
        << "        acc = __fadd_rn(acc, tile[t * 33u + p]);\n";
  }
  out << "    }\n"
      << "    __syncthreads();\n"
      << "  }\n";
  std::string value = "acc";
  if (kind == ReduceKind::Mean)
    value = ConstantDivision::expression("acc", static_cast<float>(count));
  out << "  if (owner)\n"
      << "    " << param_name(info, stage.destination_buffer) << "[first + t] = "
      << value << ";\n}\n";
}

// A scatter operand's element at index: its buffer's, or a broadcast constant.
std::string scatter_operand(const KernelPlan &plan, const KernelInfo &info, const IOpPtr &node,
                            const std::string &index) {
  if (node->op == Op::CONST)
    return literal(*node);
  if (broadcast_constant(*node))
    return literal(*node->src[0]);
  return param_name(info, buffer_index(plan, node)) + "[" + index + "]";
}

// A CudaScatter stage: one warp per chunk of a table row (CudaScatterChunks),
// eight to a block. Lane l keeps the chunk's columns l, l + 32, ... in
// registers, starting from the table. The warp takes the ids 32 at a time:
// each lane compares one id with the row as the scalar stage does, and the
// warp applies the matching positions in ascending order, each lane to its own
// columns: acc + value for SCATTER_ADD, value for SCATTER. So each element gets
// the scalar stage's updates in its order, and positions that name another row
// cost one compare per 32. Each chunk of a wide row scans the ids on its own.
void scatter_stage(const KernelPlan &plan, const KernelInfo &info, const StagePlan &stage,
                   const KernelLaunch &launch, CudaText &out) {
  const IOp &node = *stage.compute;
  const IOpPtr &ids = node.src[0], &values = node.src[1], &table = node.src[2];
  const auto split = cuda_scatter_chunks(node);
  const uint64_t count = static_cast<uint64_t>(element_count(ids->shape));
  const std::string k = std::to_string(node.shape[node.axis]) + "ull",
                    w = std::to_string(split.width) + "ull", n = std::to_string(count) + "ull",
                    j = std::to_string(split.per_lane);
  // Column j of this lane, and whether it lies in the row.
  const std::string at = "column + 32ull * j", inside = "if (" + at + " < " + w + ")";
  out << "extern \"C\" __global__ void " << launch.entry_name << "(";
  parameters(info, out);
  out << ") {\n"
      << "  const unsigned long long warp = (unsigned long long)blockIdx.x * 8ull + threadIdx.x / 32u;\n"
      << "  if (warp >= " << split.warps() << "ull) return;\n"
      << "  const unsigned long long row = warp / " << split.chunks << "ull;\n"
      << "  const unsigned long long column = warp % " << split.chunks << "ull * "
      << split.per_lane * 32 << "ull + threadIdx.x % 32u;\n"
      << "  float acc[" << j << "];\n"
      << "#pragma unroll\n"
      << "  for (int j = 0; j < " << j << "; j++)\n"
      << "    " << inside << "\n"
      << "      acc[j] = " << scatter_operand(plan, info, table, "row * " + w + " + " + at) << ";\n";
  if (count) {
    const std::string value = scatter_operand(plan, info, values, "(position + q) * " + w + " + " + at);
    out << "  const float k = __int2float_rn((int)(row % " << k << "));\n"
        << "  const unsigned long long position = row / " << k << " * " << n << ";\n"
        << "  for (unsigned long long first = 0; first < " << n << "; first += 32ull) {\n"
        << "    const unsigned long long p = first + threadIdx.x % 32u;\n"
        << "    unsigned hits = __ballot_sync(0xffffffffu, p < " << n << " && "
        << scatter_operand(plan, info, ids, "p") << " == k);\n"
        << "    while (hits) {\n"
        << "      const unsigned long long q = first + (unsigned)(__ffs(hits) - 1);\n"
        << "      hits &= hits - 1u;\n"
        << "#pragma unroll\n"
        << "      for (int j = 0; j < " << j << "; j++)\n"
        << "        " << inside << "\n"
        << "          acc[j] = "
        << (node.op == Op::SCATTER_ADD ? "__fadd_rn(acc[j], " + value + ")" : value) << ";\n"
        << "    }\n"
        << "  }\n";
  }
  out << "#pragma unroll\n"
      << "  for (int j = 0; j < " << j << "; j++)\n"
      << "    " << inside << "\n"
      << "      " << param_name(info, stage.destination_buffer) << "[row * " << w << " + " << at
      << "] = acc[j];\n"
      << "}\n";
}

// One block per row of group.shape. Each reduction, in dependency order,
// stages its operand row in shared memory, then folds it with the scalar
// stage's operations: sums and means across the block in the tree reduction's
// order, which reassociates them, and min/max with its exact combine. Every
// thread reaches every barrier, so no thread returns early.
void row_stage(const KernelPlan &plan, const KernelInfo &info, const StagePlan &stage,
               const RowGroup &group, const std::unordered_set<const IOp *> &materialized,
               const KernelLaunch &launch, CudaText &out) {
  const auto &shape = group.shape;
  const size_t rank = shape.size();
  auto per_row = shape;
  per_row.back() = 1;
  const std::string columns = std::to_string(group.columns);

  // Coordinate dim of the [lead..., columns] row space: the column is j, or 0
  // for a per-row value.
  auto coordinate = [&](size_t dim, bool column) -> std::string {
    if (dim + 1 == rank)
      return column ? "j" : "0";
    int inner = 1;
    for (size_t d = dim + 1; d + 1 < rank; d++)
      inner *= shape[d];
    std::string c = "row";
    if (inner != 1)
      c += " / " + std::to_string(inner);
    if (dim != 0)
      c += " % " + std::to_string(shape[dim]);
    return c;
  };
  // Element index of a terminal with these dims and strides, broadcast
  // right-aligned into the row space.
  auto index = [&](const std::vector<int> &dims, const std::vector<std::int64_t> &strides,
                   bool column) -> std::string {
    const size_t lead = rank - dims.size();
    size_t first = 0;
    while (first < dims.size() && dims[first] == 1)
      first++;
    const int count = checked_numel(dims);
    if (count == 1)
      return "0";
    auto suffix_of = [&](const std::vector<int> &space) {
      return std::equal(dims.begin() + first, dims.end(), space.begin() + lead + first);
    };
    if (strides == contiguous_strides(dims)) {
      if (column && suffix_of(shape)) {
        if (count == group.columns)
          return "j";
        std::string r = count == group.rows * group.columns
                            ? "row"
                            : "row % " + std::to_string(count / group.columns);
        return r + " * " + columns + " + j";
      }
      if (suffix_of(per_row))
        return count == group.rows ? "row" : "row % " + std::to_string(count);
    }
    std::string sum;
    for (size_t d = first; d < dims.size(); d++) {
      if (dims[d] == 1)
        continue;
      std::string term = coordinate(lead + d, column);
      if (strides[d] != 1)
        term += " * " + std::to_string(strides[d]);
      sum += (sum.empty() ? "" : " + ") + term;
    }
    return sum;
  };

  std::unordered_map<const IOp *, std::string> stats;
  // Per phase: scope 0 holds per-row values, which every thread evaluates
  // before the column loop; scope 1 holds values at column j.
  std::unordered_map<const IOp *, std::string> names[2];
  std::vector<std::string> lines[2];
  size_t next = 0;
  auto terminal = [&](const IOpPtr &node) {
    return node != stage.value &&
           (node->op == Op::ARRAY || node->op == Op::RESHAPE || node->op == Op::PERMUTE ||
            materialized.count(node.get()));
  };
  // A terminal is read in its consumer's scope. Any other value broadcasts
  // into shape, so it varies with the column exactly when its last extent does.
  auto scope_of = [&](const IOpPtr &node, bool consumer) {
    return terminal(node) ? consumer : !node->shape.empty() && node->shape.back() != 1;
  };
  auto known = [&](const IOpPtr &node, bool scope) -> std::optional<std::string> {
    if (node->op == Op::CONST)
      return float_literal(std::get<float>(node->arg));
    if (auto stat = stats.find(node.get()); stat != stats.end())
      return stat->second;
    if (auto found = names[scope].find(node.get()); found != names[scope].end())
      return found->second;
    return std::nullopt;
  };
  // Emits the values root needs, operands first, with an explicit stack so
  // expression depth is not bounded by the native stack.
  auto eval = [&](const IOpPtr &root, bool consumer) {
    struct Frame {
      IOpPtr node;
      bool scope, ready;
    };
    std::vector<Frame> pending{{root, scope_of(root, consumer), false}};
    while (!pending.empty()) {
      auto [node, scope, ready] = std::move(pending.back());
      pending.pop_back();
      if (known(node, scope))
        continue;
      if (!terminal(node) && !ready) {
        pending.push_back({node, scope, true});
        for (auto it = node->src.rbegin(); it != node->src.rend(); ++it)
          pending.push_back({*it, scope_of(*it, scope), false});
        continue;
      }
      std::string name = "v" + std::to_string(next++);
      std::string value;
      if (terminal(node)) {
        const auto source = materialized.count(node.get()) || node->op == Op::ARRAY
                                ? StridedView{node, contiguous_strides(node->shape)}
                                : *strided_view(node);
        value = param_name(info, buffer_index(plan, source.source)) + "[" +
                index(node->shape, source.strides, scope) + "]";
      } else {
        std::vector<std::string> args;
        for (const auto &operand : node->src)
          args.push_back(*known(operand, scope_of(operand, scope)));
        if (node->op == Op::RAND) {
          const auto at = index(node->shape, contiguous_strides(node->shape), scope);
          for (auto &line : rand_hash(name + "_h", args[0], at, *node))
            lines[scope].push_back(std::move(line));
          value = rand_value(name + "_h");
        } else {
          value = elementwise_expression(*node, args);
        }
      }
      lines[scope].push_back("const float " + name + " = " + value + ";");
      names[scope].emplace(node.get(), std::move(name));
    }
    return *known(root, scope_of(root, consumer));
  };
  // One phase: its per-row values, then a column loop or a thread 0 store.
  auto phase = [&](const IOpPtr &node, bool column, const std::string &store) {
    for (int scope : {0, 1}) {
      names[scope].clear();
      lines[scope].clear();
    }
    const std::string value = eval(node, column);
    out << "  {\n";
    for (const auto &line : lines[0])
      out << "    " << line << "\n";
    if (column) {
      out << "    for (int j = (int)threadIdx.x; j < " << columns
          << "; j += (int)blockDim.x) {\n";
      for (const auto &line : lines[1])
        out << "      " << line << "\n";
      out << "      " << store << " = " << value << ";\n    }\n";
    } else {
      out << "    if (threadIdx.x == 0u) " << store << " = " << value << ";\n";
    }
    out << "  }\n";
  };

  auto emit = [&](const auto &...parts) {
    out << "    ";
    (out << ... << parts);
    out << "\n";
  };
  out << "extern \"C\" __global__ void " << launch.entry_name << "(";
  parameters(info, out);
  out << ") {\n"
      << "  __shared__ float row_terms[" << columns << "];\n"
      << "  __shared__ float row_stats[" << group.reductions.size() << "];\n"
      << "  const unsigned lane = threadIdx.x;\n"
      << "  const int row = (int)blockIdx.x;\n";
  for (const auto &reduce : group.reductions) {
    const std::string stat = "row_stats[" + std::to_string(stats.size()) + "]";
    phase(reduce->src[0], true, "row_terms[j]");
    const auto kind = reduce->reduction.kind;
    out << "  __syncthreads();\n";
    if (kind == ReduceKind::Min || kind == ReduceKind::Max) {
      // Each thread folds its strided columns from term 0, as scalar tree lanes
      // do, and tracks the column of its selection; tree_combine then picks the
      // sequential result. The braces scope the combine's shared arrays.
      const Op op = kind == ReduceKind::Min ? Op::MINIMUM : Op::MAXIMUM;
      out << "  {\n";
      emit("float acc = row_terms[0];");
      emit("int at = 0;");
      emit("for (int j = 1 + (int)lane; j < ", columns, "; j += (int)blockDim.x) {");
      emit("  const float term = row_terms[j];");
      emit("  if (!", keeps_left(op, "acc", "term"), ") {");
      emit("    acc = term;");
      emit("    at = j;");
      emit("  }");
      emit("}");
      tree_combine("acc", "at", op, stage.schedule.reduction_chunk, 1, launch.entry_name, emit);
      emit("if (lane == 0u) ", stat, " = acc;");
      out << "  }\n";
    } else {
      const std::string total =
          kind == ReduceKind::Mean
              ? ConstantDivision::expression("acc", static_cast<float>(group.columns))
              : std::string("acc");
      // Reassociated: each thread sums its strided columns from +0, then the
      // block adds the partials in tree_combine's fixed order.
      out << "  {\n";
      emit("float acc = __uint_as_float(0u);");
      emit("for (int j = (int)lane; j < ", columns, "; j += (int)blockDim.x)");
      emit("  acc = __fadd_rn(acc, row_terms[j]);");
      tree_combine("acc", "", Op::ADD, stage.schedule.reduction_chunk, 1, launch.entry_name,
                   emit);
      emit("if (lane == 0u) ", stat, " = ", total, ";");
      out << "  }\n";
    }
    out << "  __syncthreads();\n";
    stats.emplace(reduce.get(), stat);
  }
  const auto destination = param_name(info, stage.destination_buffer);
  if (stage.value->shape == shape)
    phase(stage.value, true, destination + "[row * " + columns + " + j]");
  else
    phase(stage.value, false, destination + "[row]");
  out << "}\n";
}
} // namespace

std::string CodegenCUDA::generate(const Linearizer &lin,
                                  const std::string &kernel_name) {
  auto info = validate_stages(lin, kernel_name);
  // A CPU scatter's LOOP runs slices, not elements.
  for (const auto &stage : lin.stage_specs)
    if (stage.loops.size() != 1 || stage.iterations != stage.output_numel)
      throw std::invalid_argument("CUDA: each thread runs one element of a flat stage "
                                  "LOOP; linearize without loop nests or CPU scatters");
  reset();
  CudaText text(std::numeric_limits<size_t>::max());
  for (size_t i = 0; i < lin.stage_specs.size(); i++)
    scalar_stage(lin, info, lin.stage_specs[i], stage_name(kernel_name, i), text);
  return text.take();
}

CudaCode generate_cuda(const KernelPlan &plan, const std::string &kernel_name) {
  return generate_cuda(plan, kernel_name, std::numeric_limits<size_t>::max());
}

CudaCode generate_cuda(const KernelPlan &plan, const std::string &kernel_name,
                       size_t max_source_bytes) {
  validate_kernel_name(kernel_name);
  validate_plan(plan, genType::CUDA);
  Linearizer lin;
  lin.linearize(plan, genType::CUDA);
  auto info = validate_stages(lin, kernel_name);
  CudaCode code;
  auto stages = lowered_stages(plan, lin);
  std::unordered_set<const IOp *> materialized;
  for (const auto &stage : plan.stages)
    materialized.insert(stage.value.get());
  CudaText text(max_source_bytes);
  for (size_t emitted = 0; emitted < stages.size(); emitted++) {
    const auto &stage = *stages[emitted];
    const auto &scalar = lin.stage_specs[emitted];
    size_t count = scalar.output_numel;
    // One thread per iteration: an output each, or one per lane.
    uint64_t grid = (static_cast<uint64_t>(scalar.iterations) + 255) / 256;
    KernelLaunch launch{stage_name(kernel_name, emitted), 0, 256, count,
                        stage.destination_buffer, stage.read_buffers};
    launch.schedule = stage.schedule;
    const auto &s = stage.schedule;
    const auto *layout = cuda_reduction_layout(s);
    if (s.kind != ScheduleKind::CudaReduction &&
        (s.output_block || (s.reduction_chunk && s.kind != ScheduleKind::CudaTreeRow)))
      throw std::invalid_argument("CUDA: unexpected reduction schedule fields");
    std::optional<RowGroup> group;
    if (s.kind == ScheduleKind::CudaReduction) {
      const auto &reduce = stage.compute;
      if (!layout || !reduce || reduce->op != Op::REDUCE || stage.value != reduce)
        throw std::invalid_argument("CUDA: unsupported reduction schedule");
      grid = layout->blocks(count);
      launch.block_x = layout->threads;
      launch.shared_bytes = layout->shared_bytes;
    } else if (scalar.local) {
      // One block per iteration of the loops over blocks, of one thread per
      // iteration of the Local loops.
      uint64_t threads = 1;
      for (size_t l = scalar.loops.size() - scalar.local; l < scalar.loops.size(); l++)
        threads *= static_cast<uint64_t>(std::get<int>(scalar.loops[l]->src[0]->arg));
      if (scalar.shared_floats > max_shared_floats)
        throw std::invalid_argument("CUDA: a block's shared tiles exceed 48 KiB");
      grid = static_cast<uint64_t>(scalar.iterations) / threads;
      launch.block_x = static_cast<uint32_t>(threads);
      launch.shared_bytes = static_cast<uint32_t>(scalar.shared_floats * sizeof(float));
    } else if (const auto tree = cuda_tree(s)) {
      // A block holds the threads of 8 one-warp outputs, or of one wider one.
      if (stage.value->shape != stage.compute->shape)
        throw std::invalid_argument("CUDA: a grouped reduction's epilogue keeps its shape");
      const uint64_t outputs = static_cast<uint64_t>(tree->outputs_per_block());
      grid = (static_cast<uint64_t>(count) + outputs - 1) / outputs * tree->blocks;
      launch.block_x = static_cast<uint32_t>(outputs * tree->threads);
    } else if (s.kind == ScheduleKind::CudaTreeRow) {
      group = row_group(stage.value, materialized);
      const int t = s.reduction_chunk;
      if (!group || stage.compute || t < 32 || t > 256 || (t & (t - 1)))
        throw std::invalid_argument("CUDA: unsupported row schedule");
      grid = static_cast<uint64_t>(group->rows);
      launch.block_x = static_cast<uint32_t>(t);
    } else if (s.kind == ScheduleKind::CudaScatter) {
      grid = (cuda_scatter_chunks(*stage.compute).warps() + 7) / 8;
    } else if (s.kind != ScheduleKind::Scalar) {
      throw std::invalid_argument("CUDA: unsupported stage schedule");
    }
    if (grid > std::numeric_limits<uint32_t>::max())
      throw std::overflow_error("CUDA stage grid exceeds uint32 range");
    launch.grid_x = static_cast<uint32_t>(grid);
    if (group)
      row_stage(plan, info, stage, *group, materialized, launch, text);
    else if (layout)
      reduction_stage(plan, info, stage, launch, text);
    else if (s.kind == ScheduleKind::CudaScatter)
      scatter_stage(plan, info, stage, launch, text);
    else
      scalar_stage(lin, info, scalar, launch.entry_name, text, s);
    code.launches.push_back(std::move(launch));
  }
  code.source = text.take();
  return code;
}
