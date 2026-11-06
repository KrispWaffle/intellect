#include "render/cstyle.hpp"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <stdexcept>

static const struct {
  Op op;
  const char *name;
  size_t arity;
} math_functions[] = {
    {Op::EXP, "expf", 1},  {Op::LOG, "logf", 1},   {Op::SQRT, "sqrtf", 1},
    {Op::ABS, "fabsf", 1}, {Op::TANH, "tanhf", 1}, {Op::ERF, "erff", 1},
    {Op::POW, "powf", 2},  {Op::SIN, "sinf", 1},   {Op::COS, "cosf", 1}};

std::string CodegenC::float_literal(float val) {
  uint32_t bits = float_bits(val);
  std::string sign = (bits >> 31) ? "-" : "";
  uint32_t mag = bits & 0x7fffffffu;
  if (mag == 0)
    return sign + "0.0f";
  if (mag < 0x4b800000u) { // below 2^24 every integer is exact
    float a = std::bit_cast<float>(mag);
    uint32_t whole = static_cast<uint32_t>(a);
    if (static_cast<float>(whole) == a)
      return sign + std::to_string(whole) + ".0f";
  }
  // Hex floats are exact; built from the bits so host printf cannot differ.
  uint32_t exp = mag >> 23;
  uint32_t frac = (mag & 0x7fffffu) << 1;
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%06x", frac);
  std::string digits = buf;
  while (!digits.empty() && digits.back() == '0')
    digits.pop_back();
  int e = exp ? static_cast<int>(exp) - 127 : -126;
  std::snprintf(buf, sizeof(buf), "p%+d", e);
  return sign + (exp ? "0x1" : "0x0") +
         (digits.empty() ? "" : "." + digits) + buf + "f";
}

std::string CodegenC::alloc_tmp() {
  return "tmp" + std::to_string(next_tmp++);
}

void CodegenC::emit_float_const(const std::string &name, float val) {
  uint32_t bits = float_bits(val);
  if ((bits & 0x7f800000u) != 0x7f800000u) {
    emit("float " + name + " = " + float_literal(val) + ";");
    return;
  }
  // C has no literal for infinity or a NaN payload without headers.
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%08xu", bits);
  emit("union { unsigned int u; float f; } " + name + "_bits = {" + buf +
       "};");
  emit("float " + name + " = " + name + "_bits.f;");
}

std::string CodegenC::int_literal(int val) {
  // -2147483648 would be a negated long literal, not an int.
  if (val == INT_MIN)
    return "(-2147483647 - 1)";
  return std::to_string(val);
}

std::string CodegenC::generate(const Linearizer &lin,
                               const std::string &kernel_name) {
  KernelInfo info = validate_kernel(lin, kernel_name);
  return render(lin, info, kernel_name, {});
}

std::string generate_c(const KernelPlan &plan, const std::string &kernel_name) {
  validate_kernel_name(kernel_name);
  validate_plan(plan, genType::C);
  Linearizer lin;
  lin.linearize(plan);
  KernelInfo info = validate_stages(lin, kernel_name);
  CodegenC codegen;
  return codegen.render(lin, info, kernel_name, lowered_stages(plan, lin));
}

std::string CodegenC::render(const Linearizer &lin, const KernelInfo &info,
                             const std::string &kernel_name,
                             const std::vector<const StagePlan *> &stages) {
  reset();
  next_tmp = 0;

  std::vector<bool> used(info.num_globals, false);
  for (auto &u : lin.iops)
    if (u->op == Op::LOAD || u->op == Op::STORE)
      used[std::get<int>(u->src[0]->arg)] = true;
  // Declared, not included, so the source needs no headers.
  for (const auto &f : math_functions)
    if (std::any_of(lin.iops.begin(), lin.iops.end(),
                    [&](const IOpPtr &u) { return u->op == f.op; })) {
      out << "float " << f.name << "(float";
      for (size_t i = 1; i < f.arity; i++)
        out << ", float";
      out << ");\n";
    }

  out << "void " << kernel_name << "(";
  for (size_t i = 0; i < info.num_globals; i++) {
    if (i > 0)
      out << ", ";
    out << "float *" << param_name(info, i);
  }
  out << ") {\n";
  indent_level = 1;
  for (size_t i = 0; i < info.num_globals; i++) {
    if (!used[i])
      emit("(void)" + param_name(info, i) + ";");
  }

  size_t next_stage = 0;
  for (size_t pos = 0; pos < lin.iops.size(); pos++) {
    const IOp &u = *lin.iops[pos];
    int start = u.op == Op::LOOP ? std::get<int>(u.arg) : 0;
    if (next_stage < stages.size() &&
        pos == lin.stage_specs[next_stage].instruction_begin) {
      const auto &spec = lin.stage_specs[next_stage];
      const StagePlan &stage = *stages[next_stage++];
      if (stage.schedule.kind == ScheduleKind::CpuOutputBlock) {
        int numel = static_cast<int>(spec.output_numel);
        int full = numel / stage.schedule.output_block *
                   stage.schedule.output_block;
        if (full)
          emit_blocks(lin, info, stage, full);
        // The scalar lowering of the same stage finishes the tail.
        if (full == numel) {
          pos = spec.instruction_end - 1;
          continue;
        }
        start = full;
      }
    }
    emit_op(info, u, start);
  }

  indent_level = 0;
  emit("}");

  return out.str();
}

// Each lane owns one output and keeps the scalar schedule's ascending
// recurrence, seed and rounding; only independent outputs are interleaved.
void CodegenC::emit_blocks(const Linearizer &lin, const KernelInfo &info,
                           const StagePlan &stage, int full) {
  const IOp &compute = *stage.compute;
  const auto layout = contiguous_layout(compute);
  const bool matmul = compute.op == Op::MATMUL;
  const ReduceKind kind = matmul ? ReduceKind::Sum : compute.reduction.kind;
  const bool seeded = kind == ReduceKind::Min || kind == ReduceKind::Max;
  auto buffer = [&](const IOpPtr &node) {
    for (size_t i = 0; i < lin.buffer_specs.size(); i++)
      if (lin.buffer_specs[i].source == node)
        return param_name(info, i);
    throw std::logic_error("C: compute operand has no buffer");
  };
  auto add = [](const std::string &a, const std::string &b) {
    return a == "0" ? b : b == "0" ? a : a + " + " + b;
  };
  auto mul = [](const std::string &a, int b) {
    return a == "0" || b == 1 ? a : a + " * " + int_literal(b);
  };
  // A matmul operand may be read in place through a reshape or permute.
  std::vector<int> a_strides{layout.extent, 1}, b_strides{layout.inner, 1};
  std::string lhs, rhs;
  if (!matmul) {
    lhs = buffer(compute.src[0]);
  } else {
    auto a_view = matmul_operand(lin.buffer_specs, compute.src[0]);
    auto b_view = matmul_operand(lin.buffer_specs, compute.src[1]);
    lhs = buffer(a_view.source);
    rhs = buffer(b_view.source);
    a_strides = a_view.strides;
    b_strides = b_view.strides;
  }
  const std::string dest = param_name(info, stage.destination_buffer);
  const std::string inner = int_literal(layout.inner);
  const int width = stage.schedule.output_block;

  emit("for (int q = 0; q < " + int_literal(full) + "; q += " +
       std::to_string(width) + ") {");
  indent_level++;
  for (int j = 0; j < width; j++) {
    std::string l = std::to_string(j), o = "o" + l;
    emit("int " + o + " = q" + (j ? " + " + l : "") + ";");
    // Output o is (o / inner, o % inner) of the [outer, inner] result.
    std::string row = layout.outer == 1   ? "0"
                      : layout.inner == 1 ? o
                                          : o + " / " + inner;
    std::string col = layout.inner == 1   ? "0"
                      : layout.outer == 1 ? o
                                          : o + " % " + inner;
    if (matmul) {
      emit("int a" + l + " = " + mul(row, a_strides[0]) + ";");
      emit("int b" + l + " = " + mul(col, b_strides[1]) + ";");
    } else {
      emit("int a" + l + " = " +
           add(mul(row, layout.extent * layout.inner), col) + ";");
    }
    emit("float s" + l + " = " +
         (seeded ? lhs + "[a" + l + "]" : float_literal(0.0f)) + ";");
  }
  if (int start = seeded ? 1 : 0; start < layout.extent) {
    emit("for (int r = " + std::to_string(start) + "; r < " +
         int_literal(layout.extent) + "; r++) {");
    indent_level++;
    std::string step = mul("r", matmul ? b_strides[0] : layout.inner);
    if (step != "r") {
      emit("int d = " + step + ";");
      step = "d";
    }
    std::string a_step = mul("r", a_strides[1]);
    if (matmul && a_step != "r") {
      emit("int e = " + a_step + ";");
      a_step = "e";
    }
    for (int j = 0; j < width; j++) {
      std::string l = std::to_string(j), s = "s" + l, v = "v" + l;
      if (matmul) {
        emit("volatile float " + v + "_r = " + lhs + "[a" + l + " + " + a_step + "] * " +
             rhs + "[b" + l + " + " + step + "];");
        emit("float " + v + " = " + v + "_r;");
      } else {
        emit("float " + v + " = " + lhs + "[a" + l + " + " + step + "];");
      }
      if (seeded)
        emit(s + " = (" + s + (kind == ReduceKind::Min ? " < " : " > ") + v +
             " || " + s + " != " + s + ") ? " + s + " : " + v + ";");
      else
        emit(s + " = " + s + " + " + v + ";");
    }
    indent_level--;
    emit("}");
  }
  for (int j = 0; j < width; j++) {
    std::string l = std::to_string(j);
    emit(dest + "[o" + l + "] = s" + l +
         (kind == ReduceKind::Mean
              ? " / " + float_literal(static_cast<float>(layout.extent))
              : "") +
         ";");
  }
  indent_level--;
  emit("}");
}

void CodegenC::emit_op(const KernelInfo &info, const IOp &u, int loop_start) {
  auto val = [&](const IOpPtr &v) { return val_map.at(v->id); };
  std::string id = std::to_string(u.id);
  switch (u.op) {
  case Op::DEFINE_GLOBAL:
    val_map[u.id] = param_name(info, std::get<int>(u.arg));
    break;

  case Op::CONST:
    if (u.dtype == Dtype::FLOAT) {
      std::string name = alloc_tmp();
      emit_float_const(name, std::get<float>(u.arg));
      val_map[u.id] = name;
    } else {
      val_map[u.id] = int_literal(std::get<int>(u.arg));
    }
    break;

  case Op::LOOP: {
    std::string idx = "i" + id;
    val_map[u.id] = idx;
    emit("for (int " + idx + " = " + std::to_string(loop_start) +
         "; " + idx + " < " + val(u.src[0]) + "; " + idx + "++) {");
    indent_level++;
    break;
  }

  case Op::ENDLOOP:
    indent_level--;
    emit("}");
    break;

  case Op::IADD:
  case Op::IMUL:
  case Op::IDIV:
  case Op::IREM: {
    const char *sym = u.op == Op::IADD   ? " + "
                      : u.op == Op::IMUL ? " * "
                      : u.op == Op::IDIV ? " / "
                                         : " % ";
    std::string name = "idx" + id;
    emit("int " + name + " = " + val(u.src[0]) + sym + val(u.src[1]) +
         ";");
    val_map[u.id] = name;
    break;
  }

  case Op::INDEX: {
    // (int)x is undefined for NaN and out-of-range x, so it stays in the arm
    // the range test selects.
    std::string name = "idx" + id, x = val(u.src[0]);
    emit("int " + name + " = (" + x + " >= 0.0f && " + x + " < " +
         float_literal(static_cast<float>(std::get<int>(u.arg))) + ") ? (int)" + x +
         " : 0;");
    val_map[u.id] = name;
    break;
  }

  case Op::ITOF: {
    std::string name = alloc_tmp();
    emit("float " + name + " = (float)" + val(u.src[0]) + ";");
    val_map[u.id] = name;
    break;
  }

  case Op::LOAD: {
    std::string name = alloc_tmp();
    emit("float " + name + " = " + val(u.src[0]) + "[" + val(u.src[1]) +
         "];");
    val_map[u.id] = name;
    break;
  }

  case Op::STORE:
    emit(val(u.src[0]) + "[" + val(u.src[1]) + "] = " + val(u.src[2]) +
         ";");
    break;

  case Op::DEFINE_ACC: {
    std::string name = "acc" + id;
    emit("float " + name + " = " + val(u.src[0]) + ";");
    val_map[u.id] = name;
    break;
  }

  case Op::READ_ACC: {
    std::string name = alloc_tmp();
    emit("float " + name + " = " + val(u.src[0]) + ";");
    val_map[u.id] = name;
    break;
  }

  case Op::WRITE_ACC:
    emit(val(u.src[0]) + " = " + val(u.src[1]) + ";");
    break;

  case Op::MINIMUM:
  case Op::MAXIMUM: {
    // A NaN lhs wins, a NaN rhs fails the compare and wins, ties pick rhs.
    std::string a = val(u.src[0]), b = val(u.src[1]);
    std::string name = alloc_tmp();
    emit("float " + name + " = (" + a +
         (u.op == Op::MINIMUM ? " < " : " > ") + b + " || " + a +
         " != " + a + ") ? " + a + " : " + b + ";");
    val_map[u.id] = name;
    break;
  }

  case Op::CMPLT:
  case Op::CMPEQ: {
    std::string name = alloc_tmp();
    emit("float " + name + " = (" + val(u.src[0]) +
         (u.op == Op::CMPLT ? " < " : " == ") + val(u.src[1]) +
         ") ? 1.0f : 0.0f;");
    val_map[u.id] = name;
    break;
  }

  case Op::WHERE: {
    std::string name = alloc_tmp();
    emit("float " + name + " = (" + val(u.src[0]) + " != 0.0f) ? " +
         val(u.src[1]) + " : " + val(u.src[2]) + ";");
    val_map[u.id] = name;
    break;
  }

  case Op::EXP:
  case Op::LOG:
  case Op::SQRT:
  case Op::ABS:
  case Op::TANH:
  case Op::ERF:
  case Op::POW:
  case Op::SIN:
  case Op::COS: {
    std::string name = alloc_tmp();
    const char *fn = std::find_if(std::begin(math_functions), std::end(math_functions),
                                  [&](const auto &f) { return f.op == u.op; })
                         ->name;
    std::string args;
    for (const auto &s : u.src)
      args += (args.empty() ? "" : ", ") + val(s);
    emit("float " + name + " = " + fn + "(" + args + ");");
    val_map[u.id] = name;
    break;
  }

  case Op::ADD:
  case Op::SUB:
  case Op::MUL:
  case Op::DIV: {
    const char *sym = u.op == Op::ADD   ? " + "
                      : u.op == Op::SUB ? " - "
                      : u.op == Op::MUL ? " * "
                                        : " / ";
    std::string name = alloc_tmp();
    std::string expr = val(u.src[0]) + sym + val(u.src[1]);
    // Volatile forces float32 rounding even if a later accumulator update
    // lets the compiler see through several IR snapshots and contract FMA.
    if (u.op == Op::MUL) {
      emit("volatile float " + name + "_r = " + expr + ";");
      emit("float " + name + " = " + name + "_r;");
    } else {
      emit("float " + name + " = " + expr + ";");
    }
    val_map[u.id] = name;
    break;
  }

  case Op::RAND: {
    std::string name = alloc_tmp();
    emit("union { float f; unsigned int u; } " + name + "_seed = {" + val(u.src[0]) + "};");
    for (const auto &line : c_rand_hash(name + "_h", name + "_seed.u", val(u.src[1]),
                                        static_cast<uint32_t>(std::get<int>(u.arg))))
      emit(line);
    emit("float " + name + " = (float)(" + name + "_h >> 8) * " + float_literal(0x1p-24f) +
         ";");
    val_map[u.id] = name;
    break;
  }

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
    throw std::logic_error("C: " + op_to_str(u.op) +
                           " is not a kernel instruction");
  }
}
