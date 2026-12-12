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

// ptxas folds PTX abs.f32 into ordered setp comparisons assuming |x| >= 0
// without accounting for |NaN| = NaN; clear the sign bit via inline PTX so
// neither NVRTC nor ptxas lifts it back to abs.f32.
const char *const cuda_abs_definition =
    "__device__ __forceinline__ float intellect_abs(float x) {\n"
    "  unsigned bits;\n"
    "  asm(\"and.b32 %0, %1, 0x7fffffff;\" : \"=r\"(bits) : \"r\"(__float_as_uint(x)));\n"
    "  return __uint_as_float(bits);\n"
    "}\n";

// NVRTC lowers non-NaN max(x, -0.0f) and where(x < +-0.0f, x, +0.0f) to
// max.f32/min.f32 (picking the wrong signed zero on +-0 ties), and ptxas folds
// selp.f32(+-1.0f, -0.0f) into FSET.BF or SEL+I2FP (dropping the sign of -0.0f);
// selp.b32 preserves exact bits.
const char *const cuda_select_definition =
    "__device__ __forceinline__ float intellect_select(bool take_a, float a, float b) {\n"
    "  unsigned bits;\n"
    "  asm(\"{ .reg .pred p; setp.ne.u32 p, %3, 0; selp.b32 %0, %1, %2, p; }\"\n"
    "      : \"=r\"(bits)\n"
    "      : \"r\"(__float_as_uint(a)), \"r\"(__float_as_uint(b)), \"r\"((unsigned)take_a));\n"
    "  return __uint_as_float(bits);\n"
    "}\n";

struct HelperUsage {
  bool abs = false;
  bool select = false;
};

constexpr uint8_t const_none = 0;
constexpr uint8_t const_pos_zero = 1u << 0;
constexpr uint8_t const_neg_zero = 1u << 1;
constexpr uint8_t const_unit = 1u << 2;
constexpr uint8_t const_zero_cmp = 1u << 3;
constexpr uint8_t const_neg = 1u << 4;
constexpr uint8_t const_non_neg_zero = 1u << 5;
constexpr uint8_t const_narrow_int = 1u << 6;
constexpr uint8_t const_zero = const_pos_zero | const_neg_zero;
constexpr uint8_t const_any = const_zero | const_unit | const_neg;

uint8_t literal_const_bits(const IOp &node) {
  if (node.op != Op::CONST || node.dtype != Dtype::FLOAT)
    return const_none;
  const uint32_t bits = float_bits(std::get<float>(node.arg));
  const uint8_t neg = (bits & 0x80000000u) ? const_neg : const_none;
  if (bits == 0x00000000u)
    return const_pos_zero | const_non_neg_zero;
  if (bits == 0x80000000u)
    return const_neg_zero | const_neg;
  if (bits == 0x3f800000u || bits == 0xbf800000u)
    return const_unit | neg | const_non_neg_zero;
  return neg | const_non_neg_zero;
}

template <class NodeBits, class InWhereArm>
bool needs_bitwise_select(const IOp &node, NodeBits &&bits_of, InWhereArm &&in_arm) {
  auto fset_bf_risk = [&](const IOpPtr &a, const IOpPtr &b) {
    const uint8_t ba = bits_of(a), bb = bits_of(b);
    auto may_be_unit = [&](const IOpPtr &arm, uint8_t b_arm) {
      if ((b_arm & const_unit) != 0 || in_arm(node))
        return true;
      if (arm->op == Op::CONST)
        return false;
      if (arm->op == Op::LOAD || arm->op == Op::ARRAY || arm->op == Op::RESHAPE ||
          arm->op == Op::PERMUTE || arm->op == Op::EXPAND)
        return (b_arm & const_narrow_int) != 0;
      if (arm->op == Op::MAXIMUM && arm->src.size() == 2 && arm->src[1]->op == Op::CONST &&
          (bits_of(arm->src[1]) & const_pos_zero) != 0 && (b_arm & const_narrow_int) == 0)
        return false;
      return true;
    };
    return ((ba & const_neg_zero) && may_be_unit(b, bb)) ||
           ((bb & const_neg_zero) && may_be_unit(a, ba));
  };
  if (node.op == Op::WHERE) {
    const IOpPtr &cond = node.src[0], &a = node.src[1], &b = node.src[2];
    if (fset_bf_risk(a, b))
      return true;
    const uint8_t ba = bits_of(a), bb = bits_of(b);
    if ((ba & const_non_neg_zero) && (bb & const_non_neg_zero) && !in_arm(node))
      return false;
    if (((ba | bb) & const_zero) == 0 && !in_arm(node))
      return false;
    return (bits_of(cond) & const_zero_cmp) != 0;
  }
  if (node.op == Op::MINIMUM || node.op == Op::MAXIMUM) {
    const IOpPtr &a = node.src[0], &b = node.src[1];
    if (fset_bf_risk(a, b))
      return true;
    const uint8_t ba = bits_of(a), bb = bits_of(b);
    const bool b_is_pos_zero = b->op == Op::CONST && (bb & const_pos_zero) != 0;
    const bool b_is_neg_zero = b->op == Op::CONST && (bb & const_neg_zero) != 0;
    if (node.op == Op::MINIMUM)
      return ((ba & const_neg_zero) != 0 && !b_is_neg_zero) || (bb & const_pos_zero) != 0;
    return ((ba & const_pos_zero) != 0 && !b_is_pos_zero) || (bb & const_neg_zero) != 0;
  }
  return false;
}

template <class NodeBits, class IsConst>
bool needs_arithmetic_shield(const IOp &node, NodeBits &&bits_of, IsConst &&arg_const,
                             bool constant, bool in_arm) {
  if (node.op == Op::ADD || node.op == Op::SUB)
    return constant || in_arm;
  if (node.op == Op::MUL || node.op == Op::DIV) {
    const uint8_t both = bits_of(node.src[0]) | bits_of(node.src[1]);
    return (arg_const(0) && arg_const(1) && (both & const_neg) != 0) ||
           (in_arm && (both & const_zero) != 0);
  }
  return false;
}

// ptxas folds add.rn.f32 and sub.rn.f32 of two constants (rounding exact
// subtraction ties toward zero) and compute_86 NVVM distributes mul/div of a
// {0, c} select by a negative constant into selp.f32(+-1, -0) -> SEL+I2FP
// (dropping -0). Flipping an operand's bits by blockIdx.y >= gridDim.y (0 in
// every launched block) prevents constant folding while preserving exact bits.
std::string shield_bits(const std::string &operand) {
  return "__uint_as_float(__float_as_uint(" + operand + ") ^ (unsigned)(blockIdx.y >= gridDim.y))";
}

std::string safe_add_sub(Op op, const std::string &lhs, const std::string &rhs) {
  return std::string(op == Op::ADD ? "__fadd_rn(" : "__fsub_rn(") + shield_bits(lhs) + ", " +
         rhs + ")";
}

template <class IsConst>
bool result_may_be_constant(const IOp &node, IsConst &&arg_const) {
  switch (node.op) {
  case Op::CONST:
  case Op::CMPLT:
  case Op::CMPEQ:
  case Op::ITOF:
    return true;
  case Op::WHERE:
    return arg_const(1) || arg_const(2);
  case Op::MINIMUM:
  case Op::MAXIMUM:
  case Op::POW:
    return arg_const(0) || arg_const(1);
  case Op::DEFINE_ACC:
  case Op::READ_ACC:
  case Op::RAND:
  case Op::EXP:
  case Op::LOG:
  case Op::SQRT:
  case Op::ABS:
  case Op::TANH:
  case Op::ERF:
  case Op::SIN:
  case Op::COS:
    return arg_const(0);
  case Op::ADD:
  case Op::SUB:
  case Op::MUL:
  case Op::DIV:
    return arg_const(0) && arg_const(1);
  default:
    return false;
  }
}

template <class ArgBits, class IsConst>
uint8_t result_const_bits(const IOp &node, ArgBits &&arg_bits, IsConst &&arg_const) {
  uint8_t inherited = 0;
  for (size_t i = 0; i < node.src.size(); ++i)
    inherited |= arg_bits(i) & (const_zero_cmp | const_narrow_int);
  auto with_inherited = [&](uint8_t b) -> uint8_t { return b | inherited; };
  switch (node.op) {
  case Op::CONST:
    return literal_const_bits(node);
  case Op::CMPLT: {
    if (((arg_bits(0) & const_zero) && node.src[0]->op != Op::ITOF) ||
        ((arg_bits(1) & const_zero) && node.src[1]->op != Op::ITOF))
      inherited |= const_zero_cmp;
    return with_inherited(const_pos_zero | const_unit | const_non_neg_zero);
  }
  case Op::CMPEQ:
  case Op::ITOF:
    return with_inherited(const_pos_zero | const_unit | const_non_neg_zero);
  case Op::WHERE: {
    const uint8_t b1 = arg_bits(1), b2 = arg_bits(2);
    const uint8_t nnz = (b1 & b2 & const_non_neg_zero);
    return with_inherited(((b1 | b2) & ~const_non_neg_zero) | nnz);
  }
  case Op::MINIMUM: {
    const uint8_t b0 = arg_bits(0), b1 = arg_bits(1);
    const uint8_t nnz = (b0 & b1 & const_non_neg_zero);
    return with_inherited(((b0 | b1) & ~const_non_neg_zero) | nnz);
  }
  case Op::MAXIMUM: {
    const uint8_t b0 = arg_bits(0), b1 = arg_bits(1);
    // Compare the encodings from +0 through +inf so a signaling NaN cannot raise FE_INVALID.
    const auto &rhs = node.src[1];
    const bool rhs_non_neg = rhs->op == Op::CONST && rhs->dtype == Dtype::FLOAT &&
                             float_bits(std::get<float>(rhs->arg)) <= 0x7f800000u;
    const uint8_t nnz = ((b0 & b1 & const_non_neg_zero) || rhs_non_neg) ? const_non_neg_zero
                                                                        : const_none;
    return with_inherited(((b0 | b1) & ~const_non_neg_zero) | nnz);
  }
  case Op::DEFINE_ACC:
  case Op::READ_ACC:
    return arg_bits(0);
  case Op::RAND:
    return with_inherited((arg_const(0) ? const_pos_zero : const_none) | const_non_neg_zero);
  case Op::ABS:
  case Op::EXP:
    return with_inherited((arg_const(0) ? (const_pos_zero | const_unit) : const_none) |
                          const_non_neg_zero);
  case Op::MUL:
  case Op::DIV: {
    if (!result_may_be_constant(node, arg_const))
      return inherited;
    const uint8_t neg = ((arg_bits(0) | arg_bits(1)) & const_neg) != 0
                            ? (const_neg | const_neg_zero)
                            : const_none;
    // const_neg only tracks constants. A runtime operand such as minimum(x, 1) can still be -0.
    return with_inherited(const_pos_zero | const_unit | neg);
  }
  case Op::POW:
  case Op::LOG:
  case Op::SQRT:
  case Op::TANH:
  case Op::ERF:
  case Op::SIN:
  case Op::COS:
  case Op::ADD:
  case Op::SUB:
    return with_inherited(result_may_be_constant(node, arg_const) ? const_any : const_none);
  default:
    return inherited;
  }
}

bool propagates_where_arm(Op op) {
  switch (op) {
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
  case Op::ITOF:
    return true;
  default:
    return false;
  }
}

std::string elementwise_expression(const IOp &node, const std::vector<std::string> &args,
                                   HelperUsage &used, bool shield_arithmetic = false,
                                   bool bitwise_select = false) {
  auto call = [&](const char *function) {
    std::string text = std::string(function) + "(" + args[0];
    for (size_t i = 1; i < args.size(); i++)
      text += ", " + args[i];
    return text + ")";
  };
  switch (node.op) {
  case Op::ADD:
  case Op::SUB:
    if (shield_arithmetic)
      return safe_add_sub(node.op, args[0], args[1]);
    return call(node.op == Op::ADD ? "__fadd_rn" : "__fsub_rn");
  case Op::MUL:
    if (shield_arithmetic)
      return "__fmul_rn(" + shield_bits(args[0]) + ", " + args[1] + ")";
    return call("__fmul_rn");
  case Op::DIV: {
    const std::string lhs = shield_arithmetic ? shield_bits(args[0]) : args[0];
    if (node.src[1]->op == Op::CONST)
      return ConstantDivision::expression(lhs, std::get<float>(node.src[1]->arg));
    return "__fdiv_rn(" + lhs + ", " + args[1] + ")";
  }
  case Op::MINIMUM:
  case Op::MAXIMUM:
    if (bitwise_select) {
      used.select = true;
      return "intellect_select(" + keeps_left(node.op, args[0], args[1]) + ", " + args[0] + ", " +
             args[1] + ")";
    }
    return keeps_left(node.op, args[0], args[1]) + " ? " + args[0] + " : " + args[1];
  case Op::CMPLT:
  case Op::CMPEQ:
    return "(" + args[0] + (node.op == Op::CMPLT ? " < " : " == ") + args[1] +
           ") ? __uint_as_float(0x3f800000u) : __uint_as_float(0u)";
  case Op::WHERE:
    if (bitwise_select) {
      used.select = true;
      return "intellect_select(" + args[0] + " != 0.0f, " + args[1] + ", " + args[2] + ")";
    }
    return "(" + args[0] + " != 0.0f) ? " + args[1] + " : " + args[2];
  case Op::EXP:
    return call("expf");
  case Op::LOG:
    return call("logf");
  case Op::SQRT:
    return call("__fsqrt_rn");
  case Op::ABS:
    used.abs = true;
    return call("intellect_abs");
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

using MaybeConst = std::unordered_set<int>;
using KnownBits = std::unordered_map<int, uint8_t>;

bool maybe_const(const MaybeConst &known, const IOpPtr &node) {
  return node->op == Op::CONST || known.count(node->id);
}

uint8_t known_bits(const KnownBits &bits, const IOpPtr &node) {
  if (node->op == Op::CONST)
    return literal_const_bits(*node);
  if (auto found = bits.find(node->id); found != bits.end())
    return found->second;
  return const_none;
}

template <class Emit>
void emit_instruction(const IOp &u, Names &names, MaybeConst &known, KnownBits &bits,
                      const MaybeConst &in_where_arm, HelperUsage &used, Emit &emit,
                      bool force_shield = false) {
  auto val = [&](const IOpPtr &s) -> const std::string & { return names.at(s->id); };
  auto arg_const = [&](size_t i) { return maybe_const(known, u.src[i]); };
  auto bits_of = [&](const IOpPtr &s) { return known_bits(bits, s); };
  auto arg_bits = [&](size_t i) { return bits_of(u.src[i]); };
  auto in_arm = [&](const IOp &n) { return in_where_arm.count(n.id) != 0; };
  const bool constant = result_may_be_constant(u, arg_const);
  const uint8_t out_bits = result_const_bits(u, arg_bits, arg_const);
  const bool bitwise = needs_bitwise_select(u, bits_of, in_arm);
  const bool shield = needs_arithmetic_shield(u, bits_of, arg_const, constant, force_shield);
  if (constant)
    known.insert(u.id);
  if (out_bits)
    bits[u.id] = out_bits;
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
    if (arg_const(1))
      known.insert(u.src[0]->id);
    else
      known.erase(u.src[0]->id);
    if (const uint8_t written = arg_bits(1))
      bits[u.src[0]->id] = written;
    else
      bits.erase(u.src[0]->id);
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
    emit("float ", name, " = ",
         elementwise_expression(u, args, used, shield, bitwise), ";");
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
                  int split, const std::string &entry, Emit &emit, bool shield = false) {
  const bool select = op != Op::ADD;
  auto shuffle = [&](const std::string &pad, int first) {
    emit(pad, "for (unsigned offset = ", first, "u; offset > 0u; offset >>= 1) {");
    emit(pad, "  const float other = __shfl_down_sync(0xffffffffu, ", acc, ", offset);");
    if (!select) {
      emit(pad, "  ", acc, " = ",
           shield ? safe_add_sub(Op::ADD, acc, "other") : "__fadd_rn(" + acc + ", other)", ";");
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

void scalar_stage(const Linearizer &lin, const KernelInfo &info,
                   const StageDescriptor &stage,
                   const std::string &entry_name, HelperUsage &used, CudaText &out,
                   const StageSchedule &schedule = {}) {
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

  if (split > 1) {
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
  MaybeConst known, const_buffers, in_where_arm;
  KnownBits bits, buffer_bits;
  for (size_t pos = stage.instruction_end; pos-- > stage.instruction_begin;) {
    const IOp &u = *lin.iops[pos];
    if (u.op == Op::WHERE) {
      in_where_arm.insert(u.src[1]->id);
      in_where_arm.insert(u.src[2]->id);
    }
    if (in_where_arm.count(u.id) && propagates_where_arm(u.op))
      for (const auto &s : u.src)
        in_where_arm.insert(s->id);
  }

  for (size_t pos = stage.instruction_begin; pos < stage.instruction_end; pos++) {
    const auto &u = lin.iops[pos];
    if (arms.count(u.get())) {
      auto arg_const = [&](size_t i) { return maybe_const(known, u->src[i]); };
      auto bits_of = [&](const IOpPtr &s) { return known_bits(bits, s); };
      auto arg_bits = [&](size_t i) { return bits_of(u->src[i]); };
      const bool in_arm = in_where_arm.count(u->id) != 0;
      const bool constant = result_may_be_constant(*u, arg_const);
      if (constant)
        known.insert(u->id);
      if (const uint8_t out_bits = result_const_bits(*u, arg_bits, arg_const))
        bits[u->id] = out_bits;
      val_map[u->id] = elementwise_expression(
          *u, {val(u->src[0]), val(u->src[1])}, used,
          needs_arithmetic_shield(*u, bits_of, arg_const, constant, in_arm));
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
      } else if (std::find(stage.dealt.begin(), stage.dealt.end(), u) != stage.dealt.end()) {
        emit("#pragma unroll");
        emit("for (int ", index, " = (int)lid; ", index, " < ", val(u->src[0]), "; ", index,
             " += ", block_threads, ") {");
        indent_level++;
      } else if (std::find(stage.shared_steps.begin(), stage.shared_steps.end(), u) !=
                 stage.shared_steps.end()) {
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
        tree_combine(val(r.acc), at, tree_op, lanes, split, entry_name, emit,
                     maybe_const(known, r.acc));
        emit("if (lane != 0u) return;");
      }
      break;
    case Op::STORE: {
      std::string when = tree ? "lane == 0u" : "";
      for (size_t k = 3; k < u->src.size(); k++)
        when += (when.empty() ? "" : " && ") + val(u->src[k]->src[0]) + " < " +
                std::to_string(std::get<int>(u->src[k]->arg));
      emit(when.empty() ? "" : "if (" + when + ") ", val(u->src[0]), "[", val(u->src[1]),
           "] = ", val(u->src[2]), ";");
      if (maybe_const(known, u->src[2])) {
        const_buffers.insert(u->src[0]->id);
        buffer_bits[u->src[0]->id] |= known_bits(bits, u->src[2]) & ~const_non_neg_zero;
      }
      break;
    }
    case Op::LOAD:
      if (u->src[0]->op == Op::DEFINE_GLOBAL) {
        const size_t buf = static_cast<size_t>(std::get<int>(u->src[0]->arg));
        emit("float ", name, " = ", global_read(info, buf, val(u->src[1])), ";");
        val_map[u->id] = name;
        if (info.storage[buf] == StorageType::U8 || info.storage[buf] == StorageType::U4)
          bits[u->id] = const_narrow_int | const_non_neg_zero;
      } else {
        emit_instruction(*u, val_map, known, bits, in_where_arm, used, emit);
      }
      if (const_buffers.count(u->src[0]->id)) {
        known.insert(u->id);
        bits[u->id] |= buffer_bits[u->src[0]->id];
        bits[u->id] &= ~const_non_neg_zero;
      }
      break;
    case Op::DEFINE_SHARED:
      val_map[u->id] = "(shared + " + std::to_string(shared_offset) + ")";
      shared_offset += static_cast<size_t>(std::get<int>(u->arg));
      break;
    case Op::BARRIER:
      emit("__syncthreads();");
      const_buffers.clear();
      buffer_bits.clear();
      break;
    case Op::DEFINE_ACC:
    case Op::READ_ACC:
      emit_instruction(*u, val_map, known, bits, in_where_arm, used, emit);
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
        auto arg_const = [&](size_t i) { return maybe_const(known, u->src[i]); };
        auto bits_of = [&](const IOpPtr &s) { return known_bits(bits, s); };
        auto in_arm = [&](const IOp &n) { return in_where_arm.count(n.id) != 0; };
        const bool bitwise = needs_bitwise_select(*u, bits_of, in_arm);
        emit("const bool ", name, "_keep = ", keeps_left(u->op, a, b), ";");
        if (bitwise) {
          used.select = true;
          emit("float ", name, " = intellect_select(", name, "_keep, ", a, ", ", b, ");");
        } else {
          emit("float ", name, " = ", name, "_keep ? ", a, " : ", b, ";");
        }
        emit("if (!", name, "_keep) ", at, " = ", val(r.loop), ";");
        if (result_may_be_constant(*u, arg_const))
          known.insert(u->id);
        if (const uint8_t out_bits =
                result_const_bits(*u, [&](size_t i) { return bits_of(u->src[i]); }, arg_const))
          bits[u->id] = out_bits;
        val_map[u->id] = name;
        break;
      }
      emit_instruction(*u, val_map, known, bits, in_where_arm, used, emit,
                       in_where_arm.count(u->id) != 0);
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
      emit_instruction(*u, val_map, known, bits, in_where_arm, used, emit,
                       in_where_arm.count(u->id) != 0);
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

bool constant_operand(const IOpPtr &node) {
  return node->op == Op::CONST || broadcast_constant(*node);
}

std::string scatter_operand(const KernelPlan &plan, const KernelInfo &info, const IOpPtr &node,
                            const std::string &index) {
  if (constant_operand(node))
    return literal(node->op == Op::CONST ? *node : *node->src[0]);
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
  auto scatter_const_bits = [&](const IOpPtr &operand) {
    if (!constant_operand(operand))
      return const_none;
    return literal_const_bits(operand->op == Op::CONST ? *operand : *operand->src[0]);
  };
  const uint8_t tb = scatter_const_bits(table), vb = scatter_const_bits(values);
  const bool shield_scatter =
      node.op != Op::SCATTER_ADD &&
      (((tb & const_neg_zero) && (vb & const_unit)) ||
       ((vb & const_neg_zero) && (tb & const_unit)));
  const std::string init = scatter_operand(plan, info, table, "row * " + w + " + " + at);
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
      << "      acc[j] = " << (shield_scatter && (tb & const_neg_zero) ? shield_bits(init) : init)
      << ";\n";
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
        << (node.op != Op::SCATTER_ADD
                ? (shield_scatter && (vb & const_neg_zero) ? shield_bits(value) : value)
            : constant_operand(table) && constant_operand(values)
                ? safe_add_sub(Op::ADD, "acc[j]", value)
                : "__fadd_rn(acc[j], " + value + ")")
        << ";\n"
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
               const KernelLaunch &launch, HelperUsage &used, CudaText &out) {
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
  std::unordered_set<const IOp *> constant[2];
  std::unordered_map<const IOp *, uint8_t> const_bits[2];
  std::unordered_set<const IOp *> where_arm;
  std::vector<std::string> lines[2];
  size_t next = 0;
  auto terminal = [&](const IOpPtr &node) {
    return node != stage.value &&
           (node->op == Op::ARRAY || node->op == Op::RESHAPE || node->op == Op::PERMUTE ||
            materialized.count(node.get()));
  };
  auto mark_where_arms = [&](const IOpPtr &root) {
    std::unordered_set<const IOp *> seen;
    std::vector<std::pair<IOpPtr, bool>> stack{{root, false}};
    while (!stack.empty()) {
      auto [n, in_arm] = std::move(stack.back());
      stack.pop_back();
      if (n->op == Op::CONST || stats.count(n.get()))
        continue;
      if (in_arm) {
        if (!where_arm.insert(n.get()).second)
          continue;
      } else if (!seen.insert(n.get()).second) {
        continue;
      }
      if (terminal(n))
        continue;
      const bool next_arm = in_arm && propagates_where_arm(n->op);
      for (size_t i = 0; i < n->src.size(); ++i)
        stack.push_back({n->src[i], next_arm || (n->op == Op::WHERE && i > 0)});
    }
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
        const size_t buf = buffer_index(plan, source.source);
        value = global_read(info, buf, index(node->shape, source.strides, scope));
        if (info.storage[buf] == StorageType::U8 || info.storage[buf] == StorageType::U4)
          const_bits[scope][node.get()] = const_narrow_int | const_non_neg_zero;
      } else {
        std::vector<std::string> args;
        for (const auto &operand : node->src)
          args.push_back(*known(operand, scope_of(operand, scope)));
        auto arg_const = [&](size_t i) {
          const IOpPtr &operand = node->src[i];
          return operand->op == Op::CONST ||
                 constant[scope_of(operand, scope)].count(operand.get()) != 0;
        };
        auto bits_of = [&](const IOpPtr &operand) -> uint8_t {
          if (operand->op == Op::CONST)
            return literal_const_bits(*operand);
          const auto &table = const_bits[scope_of(operand, scope)];
          if (auto found = table.find(operand.get()); found != table.end())
            return found->second;
          return const_none;
        };
        auto arg_bits = [&](size_t i) { return bits_of(node->src[i]); };
        auto in_arm = [&](const IOp &n) { return where_arm.count(&n) != 0; };
        const bool maybe_constant = result_may_be_constant(*node, arg_const);
        const bool node_in_arm = in_arm(*node);
        if (maybe_constant)
          constant[scope].insert(node.get());
        if (const uint8_t out_bits = result_const_bits(*node, arg_bits, arg_const))
          const_bits[scope][node.get()] = out_bits;
        if (node->op == Op::RAND) {
          const auto at = index(node->shape, contiguous_strides(node->shape), scope);
          for (auto &line : rand_hash(name + "_h", args[0], at, *node))
            lines[scope].push_back(std::move(line));
          value = rand_value(name + "_h");
        } else {
          value = elementwise_expression(
              *node, args, used,
              needs_arithmetic_shield(*node, bits_of, arg_const, maybe_constant, node_in_arm),
              needs_bitwise_select(*node, bits_of, in_arm));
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
      constant[scope].clear();
      const_bits[scope].clear();
      lines[scope].clear();
    }
    where_arm.clear();
    mark_where_arms(node);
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

CudaCode generate_cuda(const KernelPlan &plan, const std::string &kernel_name) {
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
  CudaText text, body;
  for (const auto &w : cuda_widenings)
    if (std::find(info.storage.begin(), info.storage.end(), w.storage) != info.storage.end())
      text << w.definition;
  HelperUsage used;
  std::vector<std::string> sources;
  for (size_t emitted = 0; emitted < stages.size(); emitted++) {
    const auto &stage = *stages[emitted];
    const auto &launch = code.launches[emitted];
    if (stage.schedule.kind == ScheduleKind::CudaOp)
      op_stage(plan, info, stage, launch, sources, body);
    else if (stage.schedule.kind == ScheduleKind::CudaTreeRow)
      row_stage(plan, info, stage, *groups[static_cast<size_t>(&stage - plan.stages.data())],
                materialized, launch, used, body);
    else if (stage.schedule.kind == ScheduleKind::CudaScatter)
      scatter_stage(plan, info, stage, launch, body);
    else
      scalar_stage(lin, info, lin.stage_specs[emitted], launch.entry_name, used, body,
                   stage.schedule);
  }
  if (used.abs)
    text << cuda_abs_definition;
  if (used.select)
    text << cuda_select_definition;
  text << body.take();
  code.source = text.take();
  return code;
}

std::vector<KernelLaunch> cuda_launches(const KernelPlan &plan, const std::string &kernel_name) {
  validate_kernel_name(kernel_name);
  Linearizer lin;
  lin.linearize(plan, genType::CUDA);
  return stage_launches(plan, lin, lowered_stages(plan, lin), kernel_name);
}
