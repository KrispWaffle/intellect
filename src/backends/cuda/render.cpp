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
    const bool half_min_normal = magnitude == 0x00400000u;
    const char *intrinsic = "__fdiv_rn";
    if (normal_power || half_min_normal) {
      bits = (bits & 0x80000000u) |
             (half_min_normal ? 0x7f000000u : (254u - exponent) << 23);
      intrinsic = "__fmul_rn";
    }
    return std::string(intrinsic) + "(" + lhs + ", " + float_literal(std::bit_cast<float>(bits)) +
           ")";
  }
};

std::string rand_value(const std::string &h) {
  return "__fmul_rn(__uint2float_rn(" + h + " >> 8), " + float_literal(0x1p-24f) + ")";
}

std::vector<std::string> rand_hash(const std::string &h, const std::string &seed,
                                   const std::string &index, const IOp &node) {
  return c_rand_hash(h, "__float_as_uint(" + seed + ")", index,
                     static_cast<uint32_t>(std::get<int>(node.arg)));
}

std::string keeps_left(Op op, const std::string &a, const std::string &b) {
  return "(" + a + (op == Op::MINIMUM ? " < " : " > ") + b + " || " + a + " != " + a + ")";
}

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
    if (u.src[0]->op != Op::DEFINE_SHARED)
      throw std::logic_error("CUDA: a global LOAD must go through global_read");
    emit("float ", name, " = ", val(u.src[0]), "[", val(u.src[1]), "];");
    break;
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
  for (size_t i = 0; i < info.num_globals; ++i) {
    if (i) out << ", ";
    out << (info.roles[i] != BufferRole::Input ? "float *"
                                               : std::string("const ") + c_load_type(info.storage[i]) +
                                                     " *__restrict__ ")
        << param_name(info, i);
  }
}

// PTX cvt.f32.f16 would widen f16 in one instruction, but it turns every NaN
// into 0x7fffffff, so f16 widens as generated C does; the multiply by 2^112 is
// exact because NVRTC keeps subnormals (--ftz=false).
const struct {
  StorageType storage;
  const char *name, *definition;
} cuda_widenings[] = {
    {StorageType::U8, "(float)", ""},
    {StorageType::U4, "(float)", ""},
    {StorageType::BF16, "intellect_bf16",
     "__device__ __forceinline__ float intellect_bf16(unsigned short h) {\n"
     "  return __uint_as_float((unsigned)h << 16);\n"
     "}\n"},
    {StorageType::F16, "intellect_f16",
     "__device__ __forceinline__ float intellect_f16(unsigned short h) {\n"
     "  unsigned bits = __float_as_uint(__fmul_rn(__uint_as_float((unsigned)(h & 0x7fffu) << 13), "
     "__uint_as_float(0x77800000u)));\n"
     "  if ((h & 0x7c00u) == 0x7c00u) bits |= 0x7f800000u;\n"
     "  return __uint_as_float(bits | (unsigned)(h & 0x8000u) << 16);\n"
     "}\n"},
    {StorageType::E2M1, "intellect_e2m1",
     "__device__ __forceinline__ float intellect_e2m1(unsigned c) {\n"
     "  const unsigned bits = (c & 6u) ? ((c & 7u) << 22) + 0x3f000000u : (c & 1u) * 0x3f000000u;\n"
     "  return __uint_as_float(bits | (c & 8u) << 28);\n"
     "}\n"},
    {StorageType::E4M3, "intellect_e4m3",
     "__device__ __forceinline__ float intellect_e4m3(unsigned c) {\n"
     "  const unsigned n = c & 0x7fu;\n"
     "  const unsigned bits = (c & 0x78u) ? (n == 0x7fu ? 0x7ff00000u : (n << 20) + 0x3c000000u)\n"
     "                                    : __float_as_uint(__fmul_rn((float)n, __uint_as_float(0x3b000000u)));\n"
     "  return __uint_as_float(bits | (c & 0x80u) << 24);\n"
     "}\n"},
    {StorageType::E8M0, "intellect_e8m0",
     "__device__ __forceinline__ float intellect_e8m0(unsigned c) {\n"
     "  return __uint_as_float(c << 23 | (c == 0u || c == 255u ? 0x400000u : 0u));\n"
     "}\n"}};

std::string global_read(const KernelInfo &info, size_t buffer, const std::string &index) {
  std::string read = c_element_code(param_name(info, buffer), index, info.storage[buffer]);
  for (const auto &w : cuda_widenings)
    if (w.storage == info.storage[buffer])
      read = std::string(w.name) + "(" + read + ")";
  return read;
}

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

const char *cuda_cp_async_helpers =
    "__device__ __forceinline__ void intellect_cp_async_f32(float *dst, const float *src) {\n"
    "  unsigned smem_addr;\n"
    "  asm volatile(\"{\\n\"\n"
    "               \"  .reg .u64 smem64;\\n\"\n"
    "               \"  cvta.to.shared.u64 smem64, %1;\\n\"\n"
    "               \"  cvt.u32.u64 %0, smem64;\\n\"\n"
    "               \"}\\n\"\n"
    "               : \"=r\"(smem_addr) : \"l\"(dst));\n"
    "  asm volatile(\"cp.async.ca.shared.global [%0], [%1], 4;\\n\"\n"
    "               :: \"r\"(smem_addr), \"l\"(src) : \"memory\");\n"
    "}\n"
    "__device__ __forceinline__ void intellect_cp_async_commit() {\n"
    "  asm volatile(\"cp.async.commit_group;\\n\" ::: \"memory\");\n"
    "}\n"
    "__device__ __forceinline__ void intellect_cp_async_wait() {\n"
    "  asm volatile(\"cp.async.wait_group 0;\\n\" ::: \"memory\");\n"
    "}\n";

const char *cuda_mma_tf32_helpers =
    "__device__ __forceinline__ unsigned intellect_to_tf32(float x) {\n"
    "  unsigned r;\n"
    "  asm(\"cvt.rna.tf32.f32 %0, %1;\" : \"=r\"(r) : \"f\"(x));\n"
    "  return r;\n"
    "}\n"
    "__device__ __forceinline__ void intellect_mma_tf32(\n"
    "    float &d0, float &d1, float &d2, float &d3,\n"
    "    unsigned a0, unsigned a1, unsigned a2, unsigned a3,\n"
    "    unsigned b0, unsigned b1) {\n"
    "  asm volatile(\n"
    "      \"mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 \"\n"
    "      \"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\\n\"\n"
    "      : \"=f\"(d0), \"=f\"(d1), \"=f\"(d2), \"=f\"(d3)\n"
    "      : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1),\n"
    "        \"f\"(d0), \"f\"(d1), \"f\"(d2), \"f\"(d3));\n"
    "}\n";

const char *cuda_mma_f16_helpers =
    "__device__ __forceinline__ unsigned intellect_pack_f16x2(float lo, float hi) {\n"
    "  unsigned r;\n"
    "  asm(\"cvt.rn.f16x2.f32 %0, %1, %2;\" : \"=r\"(r) : \"f\"(hi), \"f\"(lo));\n"
    "  return r;\n"
    "}\n"
    "__device__ __forceinline__ void intellect_mma_f16(\n"
    "    float &d0, float &d1, float &d2, float &d3,\n"
    "    unsigned a0, unsigned a1, unsigned a2, unsigned a3,\n"
    "    unsigned b0, unsigned b1) {\n"
    "  asm volatile(\n"
    "      \"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "      \"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\\n\"\n"
    "      : \"=f\"(d0), \"=f\"(d1), \"=f\"(d2), \"=f\"(d3)\n"
    "      : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1),\n"
    "        \"f\"(d0), \"f\"(d1), \"f\"(d2), \"f\"(d3));\n"
    "}\n";

const char *cuda_mma_bf16_helpers =
    "__device__ __forceinline__ unsigned intellect_pack_bf16x2(float lo, float hi) {\n"
    "  unsigned r;\n"
    "  asm(\"cvt.rn.bf16x2.f32 %0, %1, %2;\" : \"=r\"(r) : \"f\"(hi), \"f\"(lo));\n"
    "  return r;\n"
    "}\n"
    "__device__ __forceinline__ void intellect_mma_bf16(\n"
    "    float &d0, float &d1, float &d2, float &d3,\n"
    "    unsigned a0, unsigned a1, unsigned a2, unsigned a3,\n"
    "    unsigned b0, unsigned b1) {\n"
    "  asm volatile(\n"
    "      \"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \"\n"
    "      \"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\\n\"\n"
    "      : \"=f\"(d0), \"=f\"(d1), \"=f\"(d2), \"=f\"(d3)\n"
    "      : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1),\n"
    "        \"f\"(d0), \"f\"(d1), \"f\"(d2), \"f\"(d3));\n"
    "}\n";

struct PtxHelpersUsed {
  bool cp_async = false;
  bool mma_tf32 = false;
  bool mma_f16 = false;
  bool mma_bf16 = false;
};

void scalar_stage_body(const Linearizer &lin, const KernelInfo &info,
                       const StageDescriptor &stage,
                       const std::string &entry_name, CudaText &out,
                       const StageSchedule &schedule,
                       Precision precision, int cuda_arch,
                       PtxHelpersUsed &helpers) {
  size_t indent_level = 1;
  auto emit = [&](const auto &...parts) {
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
  std::string at;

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
  if (!stage.local)
    emit("if (tid >= ", stage.iterations, "ull) return;");
  Names val_map = bind_externals(lin, info, stage);
  auto val = [&](const IOpPtr &u) -> const std::string & { return val_map.at(u->id); };
  const auto arms = arms_inside_selects(lin, stage);

  // Pre-scan stage instructions for FMA contraction (fast-precision only) and
  // overlapped global-to-shared prefetch copies in double-buffered tiles.
  std::unordered_map<const IOp *, size_t> uses;
  for (size_t pos = stage.instruction_begin; pos < stage.instruction_end; pos++)
    for (const auto &s : lin.iops[pos]->src)
      uses[s.get()]++;

  struct FmaPair {
    const IOp *mul;
    const IOp *other;
  };
  std::unordered_map<const IOp *, FmaPair> fma_add;
  std::unordered_set<const IOp *> fma_skipped_mul;
  if (fast_precision(precision)) {
    for (size_t pos = stage.instruction_begin; pos < stage.instruction_end; pos++) {
      const auto &u = lin.iops[pos];
      if (u->op != Op::ADD || arms.count(u.get()))
        continue;
      if (u->src[1]->op == Op::MUL && uses[u->src[1].get()] == 1 && !arms.count(u->src[1].get())) {
        fma_add[u.get()] = {u->src[1].get(), u->src[0].get()};
        fma_skipped_mul.insert(u->src[1].get());
      } else if (u->src[0]->op == Op::MUL && uses[u->src[0].get()] == 1 &&
                 !arms.count(u->src[0].get())) {
        fma_add[u.get()] = {u->src[0].get(), u->src[1].get()};
        fma_skipped_mul.insert(u->src[0].get());
      }
    }
  }

  auto is_shared_step = [&](const IOpPtr &loop) {
    return std::find(stage.shared_steps.begin(), stage.shared_steps.end(), loop) !=
           stage.shared_steps.end();
  };
  auto is_dealt = [&](const IOpPtr &loop) {
    return std::find(stage.dealt.begin(), stage.dealt.end(), loop) != stage.dealt.end();
  };

  std::unordered_map<const IOp *, const IOp *> prefetch_store;
  std::unordered_set<const IOp *> prefetch_load;
  if (stage.shared_floats) {
    size_t dealt_depth = 0;
    for (size_t pos = stage.instruction_begin; pos < stage.instruction_end; pos++) {
      const auto &u = lin.iops[pos];
      if (u->op == Op::LOOP && is_dealt(u)) {
        dealt_depth++;
      } else if (u->op == Op::ENDLOOP && is_dealt(u->src[0])) {
        dealt_depth--;
      } else if (dealt_depth == 0 && u->op == Op::STORE && u->src[0]->op == Op::DEFINE_SHARED &&
                 u->src[2]->op == Op::LOAD && u->src[2]->src[0]->op == Op::DEFINE_GLOBAL &&
                 uses[u->src[2].get()] == 1) {
        // Overlap only copies that precede a shared_steps compute loop before
        // the next BARRIER.
        bool has_compute_before_barrier = false;
        for (size_t j = pos + 1; j < stage.instruction_end; j++) {
          if (lin.iops[j]->op == Op::BARRIER)
            break;
          if (lin.iops[j]->op == Op::LOOP && is_shared_step(lin.iops[j])) {
            has_compute_before_barrier = true;
            break;
          }
        }
        if (has_compute_before_barrier) {
          prefetch_store[u.get()] = u->src[2].get();
          prefetch_load.insert(u->src[2].get());
        }
      }
    }
  }

  const bool sm80_allowed = (cuda_arch == 0 || cuda_arch >= 80);
  const bool sm80_guarded = (cuda_arch == 0);
  struct PendingGlobalRead {
    size_t buffer;
    std::string index;
  };
  std::unordered_map<const IOp *, PendingGlobalRead> pending_reads;
  bool cp_async_in_flight = false;
  std::vector<std::string> deferred_fallback_stores;
  std::vector<std::string> deferred_always_stores;

  for (size_t pos = stage.instruction_begin; pos < stage.instruction_end; pos++) {
    const auto &u = lin.iops[pos];
    if (fma_skipped_mul.count(u.get()))
      continue;
    if (arms.count(u.get())) {
      val_map[u->id] = elementwise_expression(*u, {val(u->src[0]), val(u->src[1])});
      continue;
    }
    std::string id = std::to_string(u->id);
    std::string name = "v" + id;
    switch (u->op) {
    case Op::LOOP: {
      std::string index = "i" + id;
      val_map[u->id] = index;
      if (const auto own = std::find(stage.loops.begin(), stage.loops.end(), u);
          own != stage.loops.end()) {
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
      } else if (is_dealt(u)) {
        emit("#pragma unroll");
        emit("for (int ", index, " = (int)lid; ", index, " < ", val(u->src[0]), "; ", index,
             " += ", block_threads, ") {");
        indent_level++;
      } else if (is_shared_step(u)) {
        if (cp_async_in_flight) {
          if (sm80_guarded)
            out << "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800\n";
          emit("intellect_cp_async_commit();");
          if (sm80_guarded)
            out << "#endif\n";
        }
        emit("#pragma unroll 16");
        emit("for (int ", index, " = ", int_literal(std::get<int>(u->arg)), "; ", index, " < ",
             val(u->src[0]), "; ", index, "++) {");
        indent_level++;
      } else if (tree && u == r.loop) {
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
        emit("if (lane != 0u) return;");
      }
      break;
    case Op::STORE: {
      if (auto pref = prefetch_store.find(u.get()); pref != prefetch_store.end()) {
        const IOp *load = pref->second;
        if (auto pr = pending_reads.find(load); pr != pending_reads.end()) {
          helpers.cp_async = true;
          cp_async_in_flight = true;
          const std::string dst_ptr = val(u->src[0]) + " + " + val(u->src[1]);
          const std::string src_ptr =
              param_name(info, pr->second.buffer) + " + " + pr->second.index;
          if (sm80_guarded) {
            out << "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800\n";
            emit("intellect_cp_async_f32(", dst_ptr, ", ", src_ptr, ");");
            out << "#else\n";
            emit("float v", load->id, " = ",
                 global_read(info, pr->second.buffer, pr->second.index), ";");
            out << "#endif\n";
            deferred_fallback_stores.push_back(val(u->src[0]) + "[" + val(u->src[1]) + "] = v" +
                                               std::to_string(load->id) + ";");
          } else {
            emit("intellect_cp_async_f32(", dst_ptr, ", ", src_ptr, ");");
          }
          pending_reads.erase(pr);
          break;
        }
        deferred_always_stores.push_back(val(u->src[0]) + "[" + val(u->src[1]) + "] = " +
                                         val(u->src[2]) + ";");
        break;
      }
      std::string when = tree ? "lane == 0u" : "";
      for (size_t k = 3; k < u->src.size(); k++)
        when += (when.empty() ? "" : " && ") + val(u->src[k]->src[0]) + " < " +
                std::to_string(std::get<int>(u->src[k]->arg));
      emit(when.empty() ? "" : "if (" + when + ") ", val(u->src[0]), "[", val(u->src[1]),
           "] = ", val(u->src[2]), ";");
      break;
    }
    case Op::LOAD:
      if (u->src[0]->op == Op::DEFINE_GLOBAL) {
        const size_t buf = static_cast<size_t>(std::get<int>(u->src[0]->arg));
        if (prefetch_load.count(u.get()) && sm80_allowed && info.storage[buf] == StorageType::F32) {
          pending_reads[u.get()] = {buf, val(u->src[1])};
          val_map[u->id] = name;
        } else {
          emit("float ", name, " = ", global_read(info, buf, val(u->src[1])), ";");
          val_map[u->id] = name;
        }
      } else {
        emit_instruction(*u, val_map, emit);
      }
      break;
    case Op::DEFINE_SHARED:
      val_map[u->id] = "(shared + " + std::to_string(shared_offset) + ")";
      shared_offset += static_cast<size_t>(std::get<int>(u->arg));
      break;
    case Op::BARRIER:
      if (cp_async_in_flight) {
        if (sm80_guarded) {
          out << "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800\n";
          emit("intellect_cp_async_wait();");
          if (!deferred_fallback_stores.empty()) {
            out << "#else\n";
            for (const auto &stmt : deferred_fallback_stores)
              emit(stmt);
          }
          out << "#endif\n";
        } else {
          emit("intellect_cp_async_wait();");
        }
        cp_async_in_flight = false;
        deferred_fallback_stores.clear();
      }
      if (!deferred_always_stores.empty()) {
        for (const auto &stmt : deferred_always_stores)
          emit(stmt);
        deferred_always_stores.clear();
      }
      emit("__syncthreads();");
      break;
    case Op::DEFINE_ACC:
    case Op::READ_ACC:
      emit_instruction(*u, val_map, emit);
      if (tree && u == r.acc && tree_op != Op::ADD) {
        at = name + "_at";
        emit("int ", at, " = 0;");
      }
      break;
    case Op::ADD:
    case Op::MINIMUM:
    case Op::MAXIMUM:
      if (!at.empty() && u == r.update) {
        const std::string a = val(u->src[0]), b = val(u->src[1]);
        emit("const bool ", name, "_keep = ", keeps_left(u->op, a, b), ";");
        emit("float ", name, " = ", name, "_keep ? ", a, " : ", b, ";");
        emit("if (!", name, "_keep) ", at, " = ", val(r.loop), ";");
        val_map[u->id] = name;
        break;
      }
      if (auto it = fma_add.find(u.get()); it != fma_add.end()) {
        emit("float ", name, " = __fmaf_rn(", val(it->second.mul->src[0]), ", ",
             val(it->second.mul->src[1]), ", ", val_map.at(it->second.other->id), ");");
        val_map[u->id] = name;
        break;
      }
      emit_instruction(*u, val_map, emit);
      break;
    case Op::DEFINE_GLOBAL:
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
}

void scalar_stage(const Linearizer &lin, const KernelInfo &info,
                  const StageDescriptor &stage,
                  const std::string &entry_name, CudaText &out,
                  const StageSchedule &schedule,
                  Precision precision, int cuda_arch,
                  PtxHelpersUsed &helpers) {
  const std::optional<CudaTree> shape = cuda_tree(schedule);
  const bool tree = shape.has_value();
  if (tree && !stage.reduction)
    throw std::invalid_argument(
        "CUDA: a grouped reduction needs one step loop that updates one accumulator");
  const StageReduction r = tree ? *stage.reduction : StageReduction{};
  const Op tree_op = r.update ? r.update->op : Op::ADD;
  const int split = tree ? shape->blocks : 1;

  if (split > 1) {
    uint64_t slots = static_cast<uint64_t>(stage.output_numel) * split;
    out << "__device__ float " << entry_name << "_value[" << slots << "];\n";
    if (tree_op != Op::ADD)
      out << "__device__ int " << entry_name << "_at[" << slots << "];\n";
    out << "__device__ unsigned " << entry_name << "_done[" << stage.output_numel
        << "];\n";
  }
  out << "extern \"C\" __global__ void " << entry_name << "(";
  parameters(info, out);
  out << ") {\n";
  scalar_stage_body(lin, info, stage, entry_name, out, schedule, precision, cuda_arch, helpers);
  out << "}\n";
}

size_t buffer_index(const KernelPlan &plan, const IOpPtr &node) {
  for (size_t i = 0; i < plan.buffer_specs.size(); i++)
    if (plan.buffer_specs[i].source == node)
      return i;
  throw std::invalid_argument("CUDA: stage operand has no buffer");
}

std::string scatter_operand(const KernelPlan &plan, const KernelInfo &info, const IOpPtr &node,
                            const std::string &index) {
  if (node->op == Op::CONST)
    return literal(*node);
  if (broadcast_constant(*node))
    return literal(*node->src[0]);
  return global_read(info, buffer_index(plan, node), index);
}

void scatter_stage(const KernelPlan &plan, const KernelInfo &info, const StagePlan &stage,
                   const KernelLaunch &launch, CudaText &out) {
  const IOp &node = *stage.compute;
  const IOpPtr &ids = node.src[0], &values = node.src[1], &table = node.src[2];
  const auto split = cuda_scatter_chunks(node);
  const uint64_t count = static_cast<uint64_t>(element_count(ids->shape));
  const std::string k = std::to_string(node.shape[node.axis]) + "ull",
                    w = std::to_string(split.width) + "ull", n = std::to_string(count) + "ull",
                    j = std::to_string(split.per_lane);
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

std::string emit_source_once_in_namespace(const std::string &source, std::vector<std::string> &sources,
                                          CudaText &out) {
  const auto known = std::find(sources.begin(), sources.end(), source);
  const std::string space = "intellect_op_" + std::to_string(known - sources.begin());
  if (known == sources.end()) {
    sources.push_back(source);
    out << "namespace " << space << " {\n" << source << "\n}\n";
  }
  return space;
}

void op_stage(const KernelPlan &plan, const KernelInfo &info, const StagePlan &stage,
              const KernelLaunch &launch, std::vector<std::string> &sources, CudaText &out) {
  const CudaOp &op = *stage.compute->cuda_op;
  const std::string space = emit_source_once_in_namespace(op.source, sources, out);
  out << "// " << op.entry << " runs with grid " << op.grid << ", block " << op.block << " and "
      << op.shared_bytes << " bytes of dynamic shared memory.\n"
      << "extern \"C\" __global__ void __launch_bounds__(" << op.block << ") "
      << launch.entry_name << "(";
  parameters(info, out);
  out << ") {\n  static_cast<void (*)(";
  for (size_t i = 0; i < stage.compute->src.size(); ++i)
    out << "const float *, ";
  out << "float *)>(&" << space << "::" << op.entry << ")(";
  for (const auto &input : stage.compute->src)
    out << "(const float *)" << param_name(info, buffer_index(plan, input)) << ", ";
  out << param_name(info, stage.destination_buffer) << ");\n}\n";
}

void row_stage(const KernelPlan &plan, const KernelInfo &info, const StagePlan &stage,
               const RowGroup &group, const std::unordered_set<const IOp *> &materialized,
               const KernelLaunch &launch, CudaText &out) {
  const auto &shape = group.shape;
  const size_t rank = shape.size();
  auto per_row = shape;
  per_row.back() = 1;
  const std::string columns = std::to_string(group.columns);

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
  std::unordered_map<const IOp *, std::string> names[2];
  std::vector<std::string> lines[2];
  size_t next = 0;
  auto terminal = [&](const IOpPtr &node) {
    return node != stage.value &&
           (node->op == Op::ARRAY || node->op == Op::RESHAPE || node->op == Op::PERMUTE ||
            materialized.count(node.get()));
  };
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
        value = global_read(info, buffer_index(plan, source.source),
                            index(node->shape, source.strides, scope));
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
      tree_combine("acc", "at", op, stage.schedule.row_threads, 1, launch.entry_name, emit);
      emit("if (lane == 0u) ", stat, " = acc;");
      out << "  }\n";
    } else {
      const std::string total =
          kind == ReduceKind::Mean
              ? ConstantDivision::expression("acc", static_cast<float>(group.columns))
              : std::string("acc");
      out << "  {\n";
      emit("float acc = __uint_as_float(0u);");
      emit("for (int j = (int)lane; j < ", columns, "; j += (int)blockDim.x)");
      emit("  acc = __fadd_rn(acc, row_terms[j]);");
      tree_combine("acc", "", Op::ADD, stage.schedule.row_threads, 1, launch.entry_name,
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
}

namespace {
std::vector<KernelLaunch> stage_launches(const KernelPlan &plan, const Linearizer &lin,
                                         const std::vector<const StagePlan *> &stages,
                                         const std::string &kernel_name) {
  const auto groups = row_groups(plan);
  std::vector<KernelLaunch> launches;
  for (size_t emitted = 0; emitted < stages.size(); emitted++) {
    const auto &stage = *stages[emitted];
    const auto &scalar = lin.stage_specs[emitted];
    size_t count = scalar.output_numel;
    uint64_t grid = (static_cast<uint64_t>(scalar.iterations) + 255) / 256;
    KernelLaunch launch{stage_name(kernel_name, emitted), 0, 256, count,
                        stage.destination_buffer, stage.read_buffers};
    launch.schedule = stage.schedule;
    const auto &s = stage.schedule;
    if (s.row_threads && s.kind != ScheduleKind::CudaTreeRow)
      throw std::invalid_argument("CUDA: unexpected reduction schedule fields");
    if (scalar.local) {
      uint64_t threads = 1;
      for (size_t l = scalar.loops.size() - scalar.local; l < scalar.loops.size(); l++)
        threads *= static_cast<uint64_t>(std::get<int>(scalar.loops[l]->src[0]->arg));
      if (scalar.shared_floats > max_shared_floats)
        throw std::invalid_argument("CUDA: a block's shared tiles exceed 48 KiB");
      grid = static_cast<uint64_t>(scalar.iterations) / threads;
      launch.block_x = static_cast<uint32_t>(threads);
      launch.shared_bytes = static_cast<uint32_t>(scalar.shared_floats * sizeof(float));
    } else if (const auto tree = cuda_tree(s)) {
      if (stage.value->shape != stage.compute->shape)
        throw std::invalid_argument("CUDA: a grouped reduction's epilogue keeps its shape");
      const uint64_t outputs = static_cast<uint64_t>(tree->outputs_per_block());
      grid = (static_cast<uint64_t>(count) + outputs - 1) / outputs * tree->blocks;
      launch.block_x = static_cast<uint32_t>(outputs * tree->threads);
    } else if (s.kind == ScheduleKind::CudaTreeRow) {
      const auto &group = groups[static_cast<size_t>(&stage - plan.stages.data())];
      const int t = s.row_threads;
      if (!group || stage.compute || t < 32 || t > 256 || (t & (t - 1)))
        throw std::invalid_argument("CUDA: unsupported row schedule");
      grid = static_cast<uint64_t>(group->rows);
      launch.block_x = static_cast<uint32_t>(t);
    } else if (s.kind == ScheduleKind::CudaScatter) {
      grid = (cuda_scatter_chunks(*stage.compute).warps() + 7) / 8;
    } else if (s.kind == ScheduleKind::CudaOp) {
      const CudaOp &op = *stage.compute->cuda_op;
      grid = op.grid;
      launch.block_x = op.block;
      launch.shared_bytes = op.shared_bytes;
    } else if (s.kind != ScheduleKind::Scalar && s.kind != ScheduleKind::CudaWalk &&
               s.kind != ScheduleKind::ScatterInPlace) {
      throw std::invalid_argument("CUDA: unsupported stage schedule");
    }
    if (grid > std::numeric_limits<uint32_t>::max())
      throw std::overflow_error("CUDA stage grid exceeds uint32 range");
    launch.grid_x = static_cast<uint32_t>(grid);
    launches.push_back(std::move(launch));
  }
  return launches;
}
}

bool has_buffer(const KernelPlan &plan, const IOpPtr &node) {
  for (const auto &spec : plan.buffer_specs)
    if (spec.source == node)
      return true;
  return false;
}

bool is_tensor_core_epilogue(const KernelPlan &plan, const StagePlan &stage,
                             const std::unordered_set<const IOp *> &materialized) {
  std::unordered_set<const IOp *> seen;
  std::vector<IOpPtr> pending{stage.value};
  while (!pending.empty()) {
    IOpPtr node = std::move(pending.back());
    pending.pop_back();
    if (!seen.insert(node.get()).second)
      continue;
    if (node == stage.compute || node->op == Op::CONST || node->op == Op::ARRAY ||
        (node != stage.value && materialized.count(node.get())))
      continue;
    if (node->op == Op::RESHAPE || node->op == Op::PERMUTE) {
      const auto view = strided_view(node);
      if (!view || !has_buffer(plan, view->source))
        return false;
      continue;
    }
    if (node->op == Op::EXPAND || node->op == Op::DETACH) {
      pending.push_back(node->src[0]);
      continue;
    }
    switch (node->op) {
    case Op::ADD:
    case Op::SUB:
    case Op::MUL:
    case Op::DIV:
    case Op::MINIMUM:
    case Op::MAXIMUM:
    case Op::CMPLT:
    case Op::CMPEQ:
    case Op::WHERE:
    case Op::EXP:
    case Op::LOG:
    case Op::SQRT:
    case Op::ABS:
    case Op::TANH:
    case Op::ERF:
    case Op::POW:
    case Op::SIN:
    case Op::COS:
    case Op::RAND:
      for (const auto &s : node->src)
        pending.push_back(s);
      break;
    default:
      return false;
    }
  }
  return true;
}

bool can_use_tensor_cores(const KernelPlan &plan, const StagePlan &stage,
                          const KernelLaunch &launch,
                          const std::unordered_set<const IOp *> &materialized,
                          Precision precision, int cuda_arch) {
  if (!tensor_core_precision(precision))
    return false;
  if (cuda_arch > 0 && cuda_arch < 80)
    return false;
  if (!stage.compute || stage.compute->op != Op::MATMUL || launch.block_x != 256)
    return false;
  if (stage.compute->src[0]->shape.size() < 2 || stage.compute->src[1]->shape.size() < 2)
    return false;
  try {
    if (stage.schedule != shared_tile(stage, 4, 16))
      return false;
  } catch (...) {
    return false;
  }
  const auto lhs = strided_view(stage.compute->src[0]);
  const auto rhs = strided_view(stage.compute->src[1]);
  if (!lhs || !rhs || !has_buffer(plan, lhs->source) || !has_buffer(plan, rhs->source))
    return false;
  return is_tensor_core_epilogue(plan, stage, materialized);
}

void tensor_core_stage(const KernelPlan &plan, const Linearizer &lin, const KernelInfo &info,
                       const StagePlan &stage, const StageDescriptor &scalar_spec,
                       const std::unordered_set<const IOp *> &materialized,
                       const KernelLaunch &launch, Precision precision, int cuda_arch,
                       PtxHelpersUsed &helpers, CudaText &out) {
  const bool sm80_guarded = (cuda_arch == 0);
  const auto &sa = stage.compute->src[0]->shape;
  const auto &sb = stage.compute->src[1]->shape;
  const auto &out_shape = stage.compute->shape;
  const int M = sa[sa.size() - 2];
  const int K = sa[sa.size() - 1];
  const int N = sb[sb.size() - 1];
  const auto lhs = *strided_view(stage.compute->src[0]);
  const auto rhs = *strided_view(stage.compute->src[1]);
  const size_t buf_a = buffer_index(plan, lhs.source);
  const size_t buf_b = buffer_index(plan, rhs.source);
  const size_t buf_out = stage.destination_buffer;
  const bool a_f32 = info.storage[buf_a] == StorageType::F32;
  const bool b_f32 = info.storage[buf_b] == StorageType::F32;
  const bool uses_cp_async = a_f32 || b_f32;
  if (uses_cp_async)
    helpers.cp_async = true;
  if (precision == Precision::TF32)
    helpers.mma_tf32 = true;
  else if (precision == Precision::FP16)
    helpers.mma_f16 = true;
  else
    helpers.mma_bf16 = true;

  const size_t rank = out_shape.size();
  const size_t batch_rank = rank - 2;
  const int tiles_m = (M + 63) / 64;
  const int tiles_n = (N + 63) / 64;
  const int chunks = K / 16;
  const int rest = K % 16;
  const int total_chunks = chunks + (rest > 0 ? 1 : 0);
  const bool db = total_chunks >= 2;
  const int64_t a_stride_m = lhs.strides[sa.size() - 2];
  const int64_t a_stride_k = lhs.strides[sa.size() - 1];
  const int64_t b_stride_k = rhs.strides[sb.size() - 2];
  const int64_t b_stride_n = rhs.strides[sb.size() - 1];
  const bool a_coalesce_k = (a_stride_k == 1);
  const bool b_coalesce_n = (b_stride_n == 1);

  out << "extern \"C\" __global__ void " << launch.entry_name << "(";
  parameters(info, out);
  out << ") {\n";
  if (sm80_guarded)
    out << "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800\n";

  out << "  extern __shared__ float shared[];\n"
      << "  const unsigned long long bid = blockIdx.x;\n"
      << "  const unsigned lid = threadIdx.x;\n"
      << "  const int bm = (int)((bid / " << tiles_n << "ull) % " << tiles_m << "ull);\n"
      << "  const int bn = (int)(bid % " << tiles_n << "ull);\n"
      << "  const int row_base = bm * 64;\n"
      << "  const int col_base = bn * 64;\n";
  if (batch_rank > 0) {
    out << "  const unsigned long long batch_idx = bid / "
        << static_cast<uint64_t>(tiles_m) * static_cast<uint64_t>(tiles_n) << "ull;\n";
    for (size_t d = 0; d < batch_rank; d++) {
      uint64_t inner = 1;
      for (size_t j = d + 1; j < batch_rank; j++)
        inner *= static_cast<uint64_t>(out_shape[j]);
      std::string expr = inner == 1 ? "batch_idx" : "(batch_idx / " + std::to_string(inner) + "ull)";
      if (d > 0)
        expr = "(" + expr + " % " + std::to_string(out_shape[d]) + "ull)";
      out << "  const int b" << d << " = (int)" << expr << ";\n";
    }
  }
  auto batch_offset_expr = [&](const std::vector<int> &dims,
                               const std::vector<int64_t> &strides) -> std::string {
    const size_t own_batch = dims.size() - 2;
    const size_t lead = batch_rank - own_batch;
    std::string sum;
    for (size_t j = 0; j < own_batch; j++) {
      if (dims[j] != 1) {
        std::string term = "(long long)b" + std::to_string(lead + j) + " * " +
                           std::to_string(strides[j]) + "ll";
        sum += (sum.empty() ? "" : " + ") + term;
      }
    }
    return sum.empty() ? "0ll" : sum;
  };
  out << "  const long long a_batch_off = " << batch_offset_expr(sa, lhs.strides) << ";\n"
      << "  const long long b_batch_off = " << batch_offset_expr(sb, rhs.strides) << ";\n";
  if (batch_rank > 0)
    out << "  const long long out_batch_off = (long long)batch_idx * "
        << static_cast<int64_t>(M) * static_cast<int64_t>(N) << "ll;\n";
  else
    out << "  const long long out_batch_off = 0ll;\n";

  out << "  float *As0 = shared;\n"
      << "  float *Bs0 = shared + 1024;\n";
  if (db) {
    out << "  float *As1 = shared + 2048;\n"
        << "  float *Bs1 = shared + 3072;\n";
  }
  out << "  const unsigned warp = lid >> 5;\n"
      << "  const unsigned lane = lid & 31u;\n"
      << "  const unsigned gid = lane >> 2;\n"
      << "  const unsigned tid_g = lane & 3u;\n"
      << "  const unsigned wm = (warp >> 1) * 16u;\n"
      << "  const unsigned wn = (warp & 1u) * 32u;\n"
      << "  float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
      << "  float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
      << "  float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
      << "  float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n";

  auto emit_load = [&](const std::string &As, const std::string &Bs,
                       const std::string &k_base, bool check_k, const char *pad) {
    out << pad << "{\n"
        << pad << "  #pragma unroll\n"
        << pad << "  for (int i = 0; i < 4; i++) {\n"
        << pad << "    const int e = (int)lid + i * 256;\n";
    if (a_coalesce_k)
      out << pad << "    const int ar = e >> 4, ak = e & 15;\n";
    else
      out << pad << "    const int ar = e & 63, ak = e >> 6;\n";
    out << pad << "    const int gr = row_base + ar, gk = " << k_base << " + ak;\n";
    std::string a_cond;
    if (M % 64 != 0)
      a_cond += "gr < " + std::to_string(M);
    if (check_k)
      a_cond += (a_cond.empty() ? "" : " && ") + std::string("gk < ") + std::to_string(K);
    const std::string a_idx = "a_batch_off + (long long)gr * " + std::to_string(a_stride_m) +
                              "ll + (long long)gk * " + std::to_string(a_stride_k) + "ll";
    if (a_f32) {
      if (a_cond.empty()) {
        out << pad << "    intellect_cp_async_f32(" << As << " + ar * 16 + ak, "
            << param_name(info, buf_a) << " + (" << a_idx << "));\n";
      } else {
        out << pad << "    if (" << a_cond << ") intellect_cp_async_f32(" << As
            << " + ar * 16 + ak, " << param_name(info, buf_a) << " + (" << a_idx << "));\n"
            << pad << "    else " << As << "[ar * 16 + ak] = 0.0f;\n";
      }
    } else {
      const std::string val_expr = global_read(info, buf_a, "(" + a_idx + ")");
      if (a_cond.empty())
        out << pad << "    " << As << "[ar * 16 + ak] = " << val_expr << ";\n";
      else
        out << pad << "    " << As << "[ar * 16 + ak] = (" << a_cond << ") ? " << val_expr
            << " : 0.0f;\n";
    }
    if (b_coalesce_n)
      out << pad << "    const int bk = e >> 6, bc = e & 63;\n";
    else
      out << pad << "    const int bk = e & 15, bc = e >> 4;\n";
    out << pad << "    const int bkr = " << k_base << " + bk, gc = col_base + bc;\n";
    std::string b_cond;
    if (check_k)
      b_cond += "bkr < " + std::to_string(K);
    if (N % 64 != 0)
      b_cond += (b_cond.empty() ? "" : " && ") + std::string("gc < ") + std::to_string(N);
    const std::string b_idx = "b_batch_off + (long long)bkr * " + std::to_string(b_stride_k) +
                              "ll + (long long)gc * " + std::to_string(b_stride_n) + "ll";
    if (b_f32) {
      if (b_cond.empty()) {
        out << pad << "    intellect_cp_async_f32(" << Bs << " + bk * 64 + bc, "
            << param_name(info, buf_b) << " + (" << b_idx << "));\n";
      } else {
        out << pad << "    if (" << b_cond << ") intellect_cp_async_f32(" << Bs
            << " + bk * 64 + bc, " << param_name(info, buf_b) << " + (" << b_idx << "));\n"
            << pad << "    else " << Bs << "[bk * 64 + bc] = 0.0f;\n";
      }
    } else {
      const std::string val_expr = global_read(info, buf_b, "(" + b_idx + ")");
      if (b_cond.empty())
        out << pad << "    " << Bs << "[bk * 64 + bc] = " << val_expr << ";\n";
      else
        out << pad << "    " << Bs << "[bk * 64 + bc] = (" << b_cond << ") ? " << val_expr
            << " : 0.0f;\n";
    }
    out << pad << "  }\n";
    if (uses_cp_async)
      out << pad << "  intellect_cp_async_commit();\n";
    out << pad << "}\n";
  };

  auto emit_mma = [&](const std::string &As, const std::string &Bs, const char *pad) {
    if (precision == Precision::TF32) {
      for (int k_off : {0, 8}) {
        out << pad << "{\n"
            << pad << "  unsigned a0 = intellect_to_tf32(" << As << "[(wm + gid) * 16u + (" << k_off << "u + tid_g)]);\n"
            << pad << "  unsigned a1 = intellect_to_tf32(" << As << "[(wm + gid + 8u) * 16u + (" << k_off << "u + tid_g)]);\n"
            << pad << "  unsigned a2 = intellect_to_tf32(" << As << "[(wm + gid) * 16u + (" << k_off + 4 << "u + tid_g)]);\n"
            << pad << "  unsigned a3 = intellect_to_tf32(" << As << "[(wm + gid + 8u) * 16u + (" << k_off + 4 << "u + tid_g)]);\n"
            << pad << "  #pragma unroll\n"
            << pad << "  for (int t = 0; t < 4; t++) {\n"
            << pad << "    unsigned nc = wn + (unsigned)(t * 8) + gid;\n"
            << pad << "    unsigned b0 = intellect_to_tf32(" << Bs << "[(" << k_off << "u + tid_g) * 64u + nc]);\n"
            << pad << "    unsigned b1 = intellect_to_tf32(" << Bs << "[(" << k_off + 4 << "u + tid_g) * 64u + nc]);\n"
            << pad << "    intellect_mma_tf32(d0[t], d1[t], d2[t], d3[t], a0, a1, a2, a3, b0, b1);\n"
            << pad << "  }\n"
            << pad << "}\n";
      }
    } else {
      const char *pack = precision == Precision::FP16 ? "intellect_pack_f16x2" : "intellect_pack_bf16x2";
      const char *mma = precision == Precision::FP16 ? "intellect_mma_f16" : "intellect_mma_bf16";
      out << pad << "{\n"
          << pad << "  unsigned a0 = " << pack << "(" << As << "[(wm + gid) * 16u + tid_g * 2u], " << As << "[(wm + gid) * 16u + tid_g * 2u + 1u]);\n"
          << pad << "  unsigned a1 = " << pack << "(" << As << "[(wm + gid + 8u) * 16u + tid_g * 2u], " << As << "[(wm + gid + 8u) * 16u + tid_g * 2u + 1u]);\n"
          << pad << "  unsigned a2 = " << pack << "(" << As << "[(wm + gid) * 16u + tid_g * 2u + 8u], " << As << "[(wm + gid) * 16u + tid_g * 2u + 9u]);\n"
          << pad << "  unsigned a3 = " << pack << "(" << As << "[(wm + gid + 8u) * 16u + tid_g * 2u + 8u], " << As << "[(wm + gid + 8u) * 16u + tid_g * 2u + 9u]);\n"
          << pad << "  #pragma unroll\n"
          << pad << "  for (int t = 0; t < 4; t++) {\n"
          << pad << "    unsigned nc = wn + (unsigned)(t * 8) + gid;\n"
          << pad << "    unsigned b0 = " << pack << "(" << Bs << "[(tid_g * 2u) * 64u + nc], " << Bs << "[(tid_g * 2u + 1u) * 64u + nc]);\n"
          << pad << "    unsigned b1 = " << pack << "(" << Bs << "[(tid_g * 2u + 8u) * 64u + nc], " << Bs << "[(tid_g * 2u + 9u) * 64u + nc]);\n"
          << pad << "    " << mma << "(d0[t], d1[t], d2[t], d3[t], a0, a1, a2, a3, b0, b1);\n"
          << pad << "  }\n"
          << pad << "}\n";
    }
  };

  if (!db) {
    emit_load("As0", "Bs0", "0", rest > 0, "  ");
    if (uses_cp_async)
      out << "  intellect_cp_async_wait();\n";
    out << "  __syncthreads();\n";
    emit_mma("As0", "Bs0", "  ");
  } else {
    emit_load("As0", "Bs0", "0", false, "  ");
    if (uses_cp_async)
      out << "  intellect_cp_async_wait();\n";
    out << "  __syncthreads();\n"
        << "  for (int c = 0; c < " << total_chunks - 1 << "; c++) {\n"
        << "    float *As_cur = (c & 1) ? As1 : As0;\n"
        << "    float *Bs_cur = (c & 1) ? Bs1 : Bs0;\n"
        << "    float *As_nxt = (c & 1) ? As0 : As1;\n"
        << "    float *Bs_nxt = (c & 1) ? Bs0 : Bs1;\n"
        << "    const int next_k = (c + 1) * 16;\n";
    emit_load("As_nxt", "Bs_nxt", "next_k", rest > 0, "    ");
    emit_mma("As_cur", "Bs_cur", "    ");
    if (uses_cp_async)
      out << "    intellect_cp_async_wait();\n";
    out << "    __syncthreads();\n"
        << "  }\n"
        << "  {\n"
        << "    float *As_last = " << (((total_chunks - 1) & 1) ? "As1" : "As0") << ";\n"
        << "    float *Bs_last = " << (((total_chunks - 1) & 1) ? "Bs1" : "Bs0") << ";\n";
    emit_mma("As_last", "Bs_last", "    ");
    out << "  }\n";
  }

  // Emit store / fused epilogue for each of the 16 MMA outputs per thread.
  auto coord_expr = [&](size_t dim, const std::string &r_var, const std::string &c_var) -> std::string {
    if (dim == rank - 2)
      return r_var;
    if (dim == rank - 1)
      return c_var;
    return "b" + std::to_string(dim);
  };
  auto view_index_expr = [&](const std::vector<int> &dims, const std::vector<int64_t> &strides,
                             const std::string &r_var, const std::string &c_var) -> std::string {
    const size_t lead = rank - dims.size();
    std::string sum;
    for (size_t d = 0; d < dims.size(); d++) {
      if (dims[d] == 1)
        continue;
      std::string term = "(long long)" + coord_expr(lead + d, r_var, c_var);
      if (strides[d] != 1)
        term += " * " + std::to_string(strides[d]) + "ll";
      sum += (sum.empty() ? "" : " + ") + term;
    }
    return sum.empty() ? "0ll" : sum;
  };
  auto emit_epilogue_store = [&](const std::string &r_var, const std::string &c_var,
                                 const std::string &acc_expr, const char *pad) {
    const bool need_guard = (M % 64 != 0 || N % 64 != 0);
    if (need_guard)
      out << pad << "if (" << r_var << " < " << M << " && " << c_var << " < " << N << ") {\n";
    std::string inner_pad = std::string(pad) + (need_guard ? "  " : "");
    std::string final_val = acc_expr;
    if (stage.value != stage.compute) {
      std::unordered_map<const IOp *, std::string> names;
      names[stage.compute.get()] = acc_expr;
      size_t tmp_id = 0;
      struct Frame {
        IOpPtr node;
        bool ready;
      };
      std::vector<Frame> pending{{stage.value, false}};
      while (!pending.empty()) {
        auto [node, ready] = std::move(pending.back());
        pending.pop_back();
        if (names.count(node.get()))
          continue;
        if (node->op == Op::CONST) {
          names[node.get()] = float_literal(std::get<float>(node->arg));
          continue;
        }
        const bool is_buf = node != stage.value &&
                            (node->op == Op::ARRAY || node->op == Op::RESHAPE ||
                             node->op == Op::PERMUTE || materialized.count(node.get()));
        if (is_buf) {
          const auto src = (materialized.count(node.get()) || node->op == Op::ARRAY)
                               ? StridedView{node, contiguous_strides(node->shape)}
                               : *strided_view(node);
          const std::string vname = "e" + std::to_string(tmp_id++);
          const std::string idx = view_index_expr(node->shape, src.strides, r_var, c_var);
          out << inner_pad << "const float " << vname << " = "
              << global_read(info, buffer_index(plan, src.source), idx) << ";\n";
          names[node.get()] = vname;
          continue;
        }
        if (node->op == Op::EXPAND || node->op == Op::DETACH) {
          if (!ready) {
            pending.push_back({node, true});
            pending.push_back({node->src[0], false});
            continue;
          }
          names[node.get()] = names.at(node->src[0].get());
          continue;
        }
        if (!ready) {
          pending.push_back({node, true});
          for (auto it = node->src.rbegin(); it != node->src.rend(); ++it)
            pending.push_back({*it, false});
          continue;
        }
        std::vector<std::string> args;
        for (const auto &operand : node->src)
          args.push_back(names.at(operand.get()));
        const std::string vname = "e" + std::to_string(tmp_id++);
        if (node->op == Op::RAND) {
          const std::string idx =
              view_index_expr(node->shape, contiguous_strides(node->shape), r_var, c_var);
          for (const auto &line : rand_hash(vname + "_h", args[0], idx, *node))
            out << inner_pad << line << "\n";
          out << inner_pad << "const float " << vname << " = " << rand_value(vname + "_h") << ";\n";
        } else {
          out << inner_pad << "const float " << vname << " = "
              << elementwise_expression(*node, args) << ";\n";
        }
        names[node.get()] = vname;
      }
      final_val = names.at(stage.value.get());
    }
    out << inner_pad << param_name(info, buf_out) << "[out_batch_off + (long long)" << r_var
        << " * " << N << "ll + " << c_var << "] = " << final_val << ";\n";
    if (need_guard)
      out << pad << "}\n";
  };

  out << "  #pragma unroll\n"
      << "  for (int t = 0; t < 4; t++) {\n"
      << "    const int r0 = row_base + (int)(wm + gid);\n"
      << "    const int r1 = r0 + 8;\n"
      << "    const int c0 = col_base + (int)(wn + (unsigned)(t * 8) + tid_g * 2u);\n"
      << "    const int c1 = c0 + 1;\n";
  emit_epilogue_store("r0", "c0", "d0[t]", "    ");
  emit_epilogue_store("r0", "c1", "d1[t]", "    ");
  emit_epilogue_store("r1", "c0", "d2[t]", "    ");
  emit_epilogue_store("r1", "c1", "d3[t]", "    ");
  out << "  }\n";

  if (sm80_guarded) {
    out << "#else\n";
    PtxHelpersUsed fallback_helpers;
    scalar_stage_body(lin, info, scalar_spec, launch.entry_name, out, stage.schedule,
                      Precision::FMA, 75, fallback_helpers);
    out << "#endif\n";
  }
  out << "}\n";
}

CudaCode generate_cuda(const KernelPlan &plan, const std::string &kernel_name,
                       Precision precision, int cuda_arch) {
  validate_kernel_name(kernel_name);
  Linearizer lin;
  lin.linearize(plan, genType::CUDA);
  auto info = validate_stages(lin, kernel_name);
  auto stages = lowered_stages(plan, lin);
  CudaCode code{{}, stage_launches(plan, lin, stages, kernel_name)};
  const auto groups = row_groups(plan);
  std::unordered_set<const IOp *> materialized;
  for (const auto &stage : plan.stages)
    materialized.insert(stage.value.get());
  CudaText bodies;
  PtxHelpersUsed helpers;
  std::vector<std::string> sources;
  for (size_t emitted = 0; emitted < stages.size(); emitted++) {
    const auto &stage = *stages[emitted];
    const auto &launch = code.launches[emitted];
    if (stage.schedule.kind == ScheduleKind::CudaOp)
      op_stage(plan, info, stage, launch, sources, bodies);
    else if (stage.schedule.kind == ScheduleKind::CudaTreeRow)
      row_stage(plan, info, stage, *groups[static_cast<size_t>(&stage - plan.stages.data())],
                materialized, launch, bodies);
    else if (stage.schedule.kind == ScheduleKind::CudaScatter)
      scatter_stage(plan, info, stage, launch, bodies);
    else if (can_use_tensor_cores(plan, stage, launch, materialized, precision, cuda_arch))
      tensor_core_stage(plan, lin, info, stage, lin.stage_specs[emitted], materialized, launch,
                        precision, cuda_arch, helpers, bodies);
    else
      scalar_stage(lin, info, lin.stage_specs[emitted], launch.entry_name, bodies, stage.schedule,
                   precision, cuda_arch, helpers);
  }
  CudaText text;
  for (const auto &w : cuda_widenings)
    if (std::find(info.storage.begin(), info.storage.end(), w.storage) != info.storage.end())
      text << w.definition;
  if (helpers.cp_async || helpers.mma_tf32 || helpers.mma_f16 || helpers.mma_bf16) {
    if (cuda_arch == 0)
      text << "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800\n";
    if (helpers.cp_async)
      text << cuda_cp_async_helpers;
    if (helpers.mma_tf32)
      text << cuda_mma_tf32_helpers;
    if (helpers.mma_f16)
      text << cuda_mma_f16_helpers;
    if (helpers.mma_bf16)
      text << cuda_mma_bf16_helpers;
    if (cuda_arch == 0)
      text << "#endif\n";
  }
  text << bodies.take();
  code.source = text.take();
  return code;
}

std::vector<KernelLaunch> cuda_launches(const KernelPlan &plan, const std::string &kernel_name) {
  validate_kernel_name(kernel_name);
  Linearizer lin;
  lin.linearize(plan, genType::CUDA);
  return stage_launches(plan, lin, lowered_stages(plan, lin), kernel_name);
}
