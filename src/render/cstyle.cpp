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
  KernelInfo info = validate_stages(lin, kernel_name);
  return render(lin, info, kernel_name, {});
}

// Instructions one output executes, each counted once per trip of its
// enclosing inner loops.
static double output_work(const Linearizer &lin, const StageDescriptor &stage) {
  double work = 0;
  std::vector<double> trips{1};
  auto nested = [&](const IOp &loop) {
    return std::any_of(stage.loops.begin(), stage.loops.end(),
                       [&](const IOpPtr &l) { return l.get() == &loop; });
  };
  for (size_t pos = stage.instruction_begin; pos < stage.instruction_end; pos++) {
    const IOp &u = *lin.iops[pos];
    if (u.op == Op::LOOP && !nested(u))
      trips.push_back(trips.back() *
                      std::max(0, std::get<int>(u.src[0]->arg) - std::get<int>(u.arg)));
    work += trips.back();
    if (u.op == Op::ENDLOOP && !nested(*u.src[0]))
      trips.pop_back();
  }
  return work;
}

CCode generate_c(const KernelPlan &plan, const std::string &kernel_name) {
  validate_kernel_name(kernel_name);
  validate_plan(plan, genType::C);
  Linearizer lin;
  lin.linearize(plan, true);
  KernelInfo info = validate_stages(lin, kernel_name);
  CodegenC codegen;
  CCode code{codegen.render(lin, info, kernel_name, lowered_stages(plan, lin)), {}};
  // GeneratedKernel keeps no stage sizes: cpu_stage_outputs finds them in the
  // bindings, so stage k must write the k-th nonempty scratch or output buffer.
  size_t next = 0;
  for (size_t b = 0; b < lin.buffer_specs.size(); b++) {
    const auto numel = static_cast<size_t>(checked_numel(lin.buffer_specs[b].shape));
    if (lin.buffer_specs[b].role == BufferRole::Input || numel == 0)
      continue;
    if (next == lin.stage_specs.size() || lin.stage_specs[next].destination_buffer != b ||
        lin.stage_specs[next].output_numel != numel)
      throw std::logic_error("C: stage " + std::to_string(next) +
                             " does not write the next nonempty scratch or output buffer, " +
                             std::to_string(b));
    next++;
  }
  if (next != lin.stage_specs.size())
    throw std::logic_error("C: a stage writes no nonempty scratch or output buffer");
  for (const auto &stage : lin.stage_specs)
    code.stages.push_back({output_work(lin, stage) * static_cast<double>(stage.output_numel)});
  return code;
}

std::string CodegenC::render(const Linearizer &lin, const KernelInfo &info,
                             const std::string &kernel_name,
                             const std::vector<const StagePlan *> &stages) {
  reset();
  next_tmp = 0;

  // Declared, not included, so the source needs no headers.
  for (const auto &f : math_functions)
    if (std::any_of(lin.iops.begin(), lin.iops.end(),
                    [&](const IOpPtr &u) { return u->op == f.op; })) {
      out << "float " << f.name << "(float";
      for (size_t i = 1; i < f.arity; i++)
        out << ", float";
      out << ");\n";
    }

  for (size_t k = 0; k < lin.stage_specs.size(); k++)
    emit_stage(lin, info, stage_name(kernel_name, k), lin.stage_specs[k],
               k < stages.size() ? stages[k] : nullptr);

  std::vector<size_t> outputs;
  for (const auto &stage : lin.stage_specs)
    outputs.push_back(stage.output_numel);
  out << c_entry_source(kernel_name, info.roles, outputs);
  return out.str();
}

std::string c_entry_source(const std::string &kernel_name, const std::vector<BufferRole> &roles,
                           const std::vector<size_t> &stage_outputs) {
  std::string parameters, arguments, body;
  for (size_t i = 0; i < roles.size(); i++) {
    const auto name = param_name(roles[i], i);
    parameters += (i ? ", float *" : "float *") + name;
    arguments += name + ", ";
    if (stage_outputs.empty())
      body += "  (void)" + name + ";\n";
  }
  for (size_t k = 0; k < stage_outputs.size(); k++)
    body += "  " + stage_name(kernel_name, k) + "(" + arguments + "0, " +
            std::to_string(stage_outputs[k]) + ");\n";
  return "void " + kernel_name + "(" + parameters + ") {\n" + body + "}\n";
}

void CodegenC::emit_stage(const Linearizer &lin, const KernelInfo &info,
                          const std::string &name, const StageDescriptor &spec,
                          const StagePlan *plan) {
  std::vector<bool> used(info.num_globals, false);
  used[spec.destination_buffer] = true;
  for (size_t b : spec.read_buffers)
    used[b] = true;
  out << "void " << name << "(";
  for (size_t i = 0; i < info.num_globals; i++)
    out << "float *" << param_name(info, i) << ", ";
  out << "int begin, int end) {\n";
  indent_level = 1;
  for (size_t i = 0; i < info.num_globals; i++)
    if (!used[i])
      emit("(void)" + param_name(info, i) + ";");
  for (const auto &u : spec.external_dependencies)
    emit_op(info, *u);

  std::string start = "begin";
  // A range shorter than one block is all tail, so such stages stay scalar.
  if (plan && plan->schedule.kind == ScheduleKind::CpuOutputBlock &&
      spec.output_numel >= static_cast<size_t>(plan->schedule.output_block)) {
    const std::string width = std::to_string(plan->schedule.output_block);
    emit("int full = begin + (end - begin) / " + width + " * " + width + ";");
    emit_blocks(lin, info, *plan, spec);
    // The scalar lowering of the same stage finishes the tail.
    start = "full";
  }
  if (spec.loops.size() > 1)
    emit("if (begin >= end) return;");
  // Each nest loop runs the blocks of its parent's block that meet
  // [start, end); start<id> is the flat index where its current block begins.
  int block = static_cast<int>(spec.output_numel);
  std::string parent;
  for (size_t pos = spec.instruction_begin; pos < spec.instruction_end; pos++) {
    const IOp &u = *lin.iops[pos];
    auto k = std::find_if(spec.loops.begin(), spec.loops.end(),
                          [&](const IOpPtr &l) { return l.get() == &u; });
    if (k == spec.loops.end()) {
      emit_op(info, u);
      continue;
    }
    const std::string id = std::to_string(u.id), index = "i" + id;
    val_map[u.id] = index;
    if (spec.loops.size() == 1) {
      emit("for (int " + index + " = " + start + "; " + index + " < end; " + index + "++) {");
      indent_level++;
      continue;
    }
    const int bound = std::get<int>(u.src[0]->arg), stride = block / bound;
    const std::string t = int_literal(stride);
    if (parent.empty()) {
      emit("for (int " + index + " = " + start + " / " + t + "; " + index + " <= (end - 1) / " +
           t + "; " + index + "++) {");
    } else {
      const std::string skipped = start + " - " + parent;
      emit("int lo" + id + " = " + start + " > " + parent + " ? " +
           (stride == 1 ? skipped : "(" + skipped + ") / " + t) + " : 0;");
      emit("int hi" + id + " = end - " + parent + " < " + int_literal(block) + " ? " +
           (stride == 1 ? "end - " + parent
                        : "(end - " + parent + " - 1) / " + t + " + 1") +
           " : " + int_literal(bound) + ";");
      emit("for (int " + index + " = lo" + id + "; " + index + " < hi" + id + "; " + index +
           "++) {");
    }
    indent_level++;
    if (k + 1 != spec.loops.end()) {
      const std::string offset = index + " * " + t;
      emit("int start" + id + " = " + (parent.empty() ? offset : parent + " + " + offset) + ";");
      parent = "start" + id;
    }
    block = stride;
  }
  indent_level = 0;
  emit("}");
}

// Each lane owns one output and keeps the scalar schedule's ascending
// recurrence, seed and rounding; only independent outputs are interleaved.
// Lanes cover [begin, full) of the stage function's range.
void CodegenC::emit_blocks(const Linearizer &lin, const KernelInfo &info,
                           const StagePlan &stage, const StageDescriptor &spec) {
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
  const std::string inner = int_literal(layout.inner);
  const int width = stage.schedule.output_block;

  emit("for (int q = begin; q < full; q += " + std::to_string(width) + ") {");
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
        emit("float " + v + " = " + lhs + "[a" + l + " + " + a_step + "] * " + rhs + "[b" + l +
             " + " + step + "];");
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
  // Each lane finishes as the scalar lowering does after its reduction loop,
  // in braces because index names repeat across lanes.
  const auto store = store_steps(lin, spec);
  for (int j = 0; j < width; j++) {
    std::string l = std::to_string(j);
    val_map[store.loop->id] = "o" + l;
    val_map[store.acc->id] = "s" + l;
    emit("{");
    indent_level++;
    for (const auto &u : store.steps)
      emit_op(info, *u);
    indent_level--;
    emit("}");
  }
  indent_level--;
  emit("}");
}

void CodegenC::emit_op(const KernelInfo &info, const IOp &u) {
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
    emit("for (int " + idx + " = " + int_literal(std::get<int>(u.arg)) +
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
    std::string name = "idx" + id, x = val(u.src[0]);
    const int bound = std::get<int>(u.arg);
    if (u.src.size() == 2) {
      std::string d = "(" + x + " - " + val(u.src[1]) + ")";
      emit("int " + name + " = (unsigned)" + d + " < " + std::to_string(bound) + "u ? " + d +
           " : 0;");
    } else {
      // (int)x is undefined for NaN and out-of-range x, so it stays in the arm
      // the range test selects.
      emit("int " + name + " = (" + x + " >= 0.0f && " + x + " < " +
           float_literal(static_cast<float>(bound)) + ") ? (int)" + x + " : 0;");
    }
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
    emit("float " + name + " = " + val(u.src[0]) + sym + val(u.src[1]) + ";");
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
