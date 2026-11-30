#include "render/cstyle.hpp"
#include "render/math.hpp"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <map>
#include <optional>
#include <stdexcept>
#include <unordered_set>

static const struct {
  Op op;
  const char *name;
  const char *parameters;
} builtin_functions[] = {{Op::SQRT, "sqrtf", "float"}, {Op::ABS, "fabsf", "float"}, {Op::POW, "powf", "float, float"}};

// Built from two halves rather than shifted, bf16 kept SmolLM2-1.7B's CPU
// decode kernels at 224 ms per token under GCC 15 -O2, against 284 ms. For an
// f16 subnormal the f16 multiply reads a float32 subnormal, so it is exact
// only without denormals-are-zero. An e2m1 or e4m3 subnormal is a normal
// float32, so its conversion and scale touch no subnormal.
// e4m3 picks between its normal and subnormal values without a branch: an
// `if`, inlined once per partial sum of a split sum, cut the loop body into
// blocks clang's vectorizer does not cross (benchmarks/studies/2026-11-25-split-sum-width.md).
static const struct {
  StorageType storage;
  const char *name, *definition;
} c_widenings[] = {
    {StorageType::U8, "(float)", ""},
    {StorageType::U4, "(float)", ""},
    {StorageType::BF16, "intellect_bf16",
     "#ifndef intellect_bf16\n"
     "#define intellect_bf16 intellect_bf16\n"
     "static inline float intellect_bf16(unsigned short h) {\n"
     "  union { unsigned short s[2]; float f; } o;\n"
     "#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__\n"
     "  o.s[0] = h;\n"
     "  o.s[1] = 0;\n"
     "#else\n"
     "  o.s[0] = 0;\n"
     "  o.s[1] = h;\n"
     "#endif\n"
     "  return o.f;\n"
     "}\n"
     "#endif\n"},
    {StorageType::F16, "intellect_f16",
     "#ifndef intellect_f16\n"
     "#define intellect_f16 intellect_f16\n"
     "static inline float intellect_f16(unsigned short h) {\n"
     "  union { unsigned int u; float f; } o;\n"
     "  o.u = (unsigned int)(h & 0x7fffu) << 13;\n"
     "  o.f *= 0x1p112f;\n"
     "  if ((h & 0x7c00u) == 0x7c00u)\n"
     "    o.u |= 0x7f800000u;\n"
     "  o.u |= (unsigned int)(h & 0x8000u) << 16;\n"
     "  return o.f;\n"
     "}\n"
     "#endif\n"},
    {StorageType::E2M1, "intellect_e2m1",
     "#ifndef intellect_e2m1\n"
     "#define intellect_e2m1 intellect_e2m1\n"
     "static inline float intellect_e2m1(unsigned int c) {\n"
     "  union { unsigned int u; float f; } o;\n"
     "  o.u = (c & 6u) ? ((c & 7u) << 22) + 0x3f000000u : (c & 1u) * 0x3f000000u;\n"
     "  o.u |= (c & 8u) << 28;\n"
     "  return o.f;\n"
     "}\n"
     "#endif\n"},
    {StorageType::E4M3, "intellect_e4m3",
     "#ifndef intellect_e4m3\n"
     "#define intellect_e4m3 intellect_e4m3\n"
     "static inline float intellect_e4m3(unsigned int c) {\n"
     "  union { unsigned int u; float f; } o, subnormal;\n"
     "  const unsigned int n = c & 0x7fu;\n"
     "  subnormal.f = (float)n * 0x1p-9f;\n"
     "  o.u = n == 0x7fu ? 0x7ff00000u : (n << 20) + 0x3c000000u;\n"
     "  o.u = (c & 0x78u) ? o.u : subnormal.u;\n"
     "  o.u |= (c & 0x80u) << 24;\n"
     "  return o.f;\n"
     "}\n"
     "#endif\n"},
    {StorageType::E8M0, "intellect_e8m0",
     "#ifndef intellect_e8m0\n"
     "#define intellect_e8m0 intellect_e8m0\n"
     "static inline float intellect_e8m0(unsigned int c) {\n"
     "  union { unsigned int u; float f; } o;\n"
     "  o.u = c << 23 | (c == 0u || c == 255u ? 0x400000u : 0u);\n"
     "  return o.f;\n"
     "}\n"
     "#endif\n"}};

static std::optional<float> exact_exponent(const IOp &pow) {
  if (pow.src[1]->op != Op::CONST)
    return std::nullopt;
  const float e = std::get<float>(pow.src[1]->arg);
  if (e == 1.0f || e == 2.0f || e == -1.0f || e == 0.5f)
    return e;
  return std::nullopt;
}

bool is_widening_function_name(const std::string &name) {
  return std::any_of(std::begin(c_widenings), std::end(c_widenings), [&](const auto &w) { return name == w.name; });
}

std::string c_pointer_type(StorageType storage) {
  return storage == StorageType::F32 ? "float *" : std::string("const ") + c_load_type(storage) + " *";
}

std::string CodegenC::float_literal(float val) {
  uint32_t bits = float_bits(val);
  std::string sign = (bits >> 31) ? "-" : "";
  uint32_t mag = bits & 0x7fffffffu;
  if (mag == 0)
    return sign + "0.0f";
  if (mag < 0x4b800000u) {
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
  require_ir_stages(lin, "C");
  return render(lin, info, kernel_name).source;
}

static bool spelled_by_load(const IOp &index) {
  return index.op == Op::IADD && index.src[1]->op == Op::CONST;
}

static bool declares_int(const IOp &u) {
  return u.op == Op::IADD || u.op == Op::IMUL || u.op == Op::IDIV || u.op == Op::IREM ||
         u.op == Op::INDEX;
}

static size_t nest_iterations(const std::vector<IOpPtr> &nest) {
  size_t count = nest.empty() ? 0 : 1;
  for (const IOpPtr &loop : nest)
    count *= static_cast<size_t>(std::get<int>(loop->src[0]->arg));
  return count;
}

// Where every lane of a reduction reads one value, such as a matmul row's left
// operand, the loop vectorizer of GCC 13 and 14 at -O2 cannot vectorize the
// lanes together and may vectorize each lane's sum alone instead, shuffling and
// spilling, up to 8 times slower (#108). Their basic-block vectorizer keeps a
// vector accumulator per four lanes, as GCC 15's loop vectorizer does. Lanes
// that share no value, as in a split sum, do as well or better with the loop
// vectorizer.
static bool lanes_share_a_load(const Linearizer &lin, const StageDescriptor &stage) {
  struct Loop {
    const IOp *loop;
    int updates = 0;
    std::map<std::pair<const IOp *, const IOp *>, int> loads;
  };
  std::vector<Loop> open;
  for (size_t pos = stage.instruction_begin; pos < stage.instruction_end; pos++) {
    const IOp &u = *lin.iops[pos];
    auto in = [&](const std::vector<IOpPtr> &nest) {
      return std::any_of(nest.begin(), nest.end(), [&](const IOpPtr &l) { return l.get() == &u; });
    };
    if (u.op == Op::LOOP && !in(stage.loops) && !in(stage.tail)) {
      open.push_back({&u});
    } else if (open.empty()) {
      continue;
    } else if (u.op == Op::WRITE_ACC) {
      open.back().updates++;
    } else if (u.op == Op::LOAD) {
      open.back().loads[{u.src[0].get(), u.src[1].get()}]++;
    } else if (u.op == Op::ENDLOOP && u.src[0].get() == open.back().loop) {
      const Loop &loop = open.back();
      auto read_by_every_update = [&](const auto &load) { return load.second == loop.updates; };
      if (loop.updates > 1 && std::any_of(loop.loads.begin(), loop.loads.end(), read_by_every_update))
        return true;
      open.pop_back();
    }
  }
  return false;
}

static double stage_work(const Linearizer &lin, const StageDescriptor &stage) {
  double work = 0, iterations = 0;
  std::vector<double> trips{1};
  auto nested = [&](const IOp &loop) {
    auto in = [&](const std::vector<IOpPtr> &nest) {
      return std::any_of(nest.begin(), nest.end(),
                         [&](const IOpPtr &l) { return l.get() == &loop; });
    };
    return in(stage.loops) || in(stage.tail);
  };
  for (size_t pos = stage.instruction_begin; pos < stage.instruction_end; pos++) {
    const IOp &u = *lin.iops[pos];
    if (&u == stage.loops.front().get())
      iterations = static_cast<double>(nest_iterations(stage.loops));
    else if (!stage.tail.empty() && &u == stage.tail.front().get())
      iterations = static_cast<double>(nest_iterations(stage.tail));
    if (u.op == Op::LOOP && !nested(u))
      trips.push_back(trips.back() *
                      std::max(0, std::get<int>(u.src[0]->arg) - std::get<int>(u.arg)));
    work += trips.back() * iterations;
    if (u.op == Op::ENDLOOP && !nested(*u.src[0]))
      trips.pop_back();
  }
  return work;
}

CCode generate_c(const KernelPlan &plan, const std::string &kernel_name) {
  validate_kernel_name(kernel_name);
  Linearizer lin;
  lin.linearize(plan, genType::C, true);
  KernelInfo info = validate_stages(lin, kernel_name);
  CodegenC codegen;
  CCode code = codegen.render(lin, info, kernel_name);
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
  return code;
}

CCode CodegenC::render(const Linearizer &lin, const KernelInfo &info,
                       const std::string &kernel_name) {
  reset();
  next_tmp = 0;

  for (const auto &w : c_widenings)
    if (std::find(info.storage.begin(), info.storage.end(), w.storage) != info.storage.end())
      out << w.definition;
  std::vector<Op> ops;
  for (const auto &u : lin.iops)
    if (const auto e = u->op == Op::POW ? exact_exponent(*u) : std::nullopt; !e)
      ops.push_back(u->op);
    else if (*e == 0.5f)
      ops.insert(ops.end(), {Op::SQRT, Op::ABS});
  for (const auto &f : builtin_functions)
    if (std::find(ops.begin(), ops.end(), f.op) != ops.end())
      out << "float " << f.name << "(" << f.parameters << ");\n";
  out << c_math_source(ops);

  std::vector<CpuStage> stages;
  for (size_t k = 0; k < lin.stage_specs.size(); k++) {
    const auto &spec = lin.stage_specs[k];
    auto buffers = spec.read_buffers;
    buffers.push_back(spec.destination_buffer);
    stages.push_back({stage_work(lin, spec), spec.iterations, std::move(buffers)});
    emit_stage(lin, info, stage_name(kernel_name, k), spec, stages.back().buffers);
  }
  out << c_entry_source(kernel_name, info.roles, info.storage, stages);
  return {out.str(), std::move(stages)};
}

std::string c_entry_source(const std::string &kernel_name, const std::vector<BufferRole> &roles,
                           const std::vector<StorageType> &storage,
                           const std::vector<CpuStage> &stages) {
  std::vector<bool> passed(roles.size(), false);
  std::string body;
  for (size_t k = 0; k < stages.size(); k++) {
    body += "  " + stage_name(kernel_name, k) + "(";
    for (size_t b : stages[k].buffers) {
      body += param_name(roles[b], b) + ", ";
      passed[b] = true;
    }
    body += "0, " + std::to_string(stages[k].iterations) + ");\n";
  }
  std::string parameters, unused;
  for (size_t i = 0; i < roles.size(); i++) {
    const auto name = param_name(roles[i], i);
    parameters += (i ? ", " : "") + c_pointer_type(storage[i]) + name;
    if (!passed[i])
      unused += "  (void)" + name + ";\n";
  }
  return "void " + kernel_name + "(" + parameters + ") {\n" + unused + body + "}\n";
}

void CodegenC::emit_stage(const Linearizer &lin, const KernelInfo &info,
                          const std::string &name, const StageDescriptor &spec,
                          const std::vector<size_t> &buffers) {
  const auto stage_has = [&](auto is_op) {
    return std::any_of(lin.iops.begin() + static_cast<std::ptrdiff_t>(spec.instruction_begin),
                       lin.iops.begin() + static_cast<std::ptrdiff_t>(spec.instruction_end),
                       [&](const IOpPtr &u) { return is_op(u->op); });
  };
  // GCC 15 at -O2 vectorizes powf(x, 0.5f) in a restrict loop as a vector
  // sqrt, even without -funsafe-math-optimizations: -inf gives NaN instead of
  // +inf, and the result can round differently from the scalar remainder's
  // powf. Any other powf stays a scalar call that keeps the loop scalar, so a
  // stage that calls powf loses nothing without restrict.
  const bool calls_pow = std::any_of(
      lin.iops.begin() + static_cast<std::ptrdiff_t>(spec.instruction_begin),
      lin.iops.begin() + static_cast<std::ptrdiff_t>(spec.instruction_end),
      [](const IOpPtr &u) { return u->op == Op::POW && !exact_exponent(*u); });
  const bool shares_load = lanes_share_a_load(lin, spec);
  // GCC 13 at -O2 can run out of memory in VRP on a loop that takes a maximum
  // or minimum, such as relu followed by maximum (#148). GCC applies only the
  // last optimize attribute of a function, so GCC 13 gets one that names both.
  const char *gcc = "defined(__GNUC__) && !defined(__clang__) && __GNUC__";
  const char *no_vectorize = "__attribute__((optimize(\"no-tree-loop-vectorize\")))\n";
  if (stage_has([](Op op) { return op == Op::MAXIMUM || op == Op::MINIMUM; })) {
    out << "#if " << gcc << " == 13\n__attribute__((optimize("
        << (shares_load ? "\"no-tree-loop-vectorize\", " : "") << "\"no-tree-vrp\")))\n";
    if (shares_load)
      out << "#elif " << gcc << " < 15\n" << no_vectorize;
    out << "#endif\n";
  } else if (shares_load) {
    out << "#if " << gcc << " < 15\n" << no_vectorize << "#endif\n";
  }
  out << "void " << name << "(";
  for (size_t b : buffers)
    out << c_pointer_type(info.storage[b]) << (calls_pow ? "" : "restrict ") << param_name(info, b)
        << ", ";
  out << "int begin, int end) {\n";
  indent_level = 1;
  read_by_name.clear();
  arms = arms_inside_selects(lin, spec);
  for (size_t pos = spec.instruction_end; pos-- > spec.instruction_begin;) {
    const IOp &u = *lin.iops[pos];
    if (declares_int(u) && !read_by_name.count(&u))
      continue;
    for (size_t k = 0; k < u.src.size(); k++) {
      if (u.op == Op::POW && k == 1 && exact_exponent(u))
        continue;
      if (u.op == Op::LOAD && k == 1 && spelled_by_load(*u.src[k]))
        read_by_name.insert({u.src[k]->src[0].get(), u.src[k]->src[1].get()});
      else
        read_by_name.insert(u.src[k].get());
    }
  }
  for (const auto &u : spec.external_dependencies)
    emit_op(info, *u);

  struct Nest {
    const std::vector<IOpPtr> *loops;
    std::string start, end;
  };
  std::vector<Nest> nests{{&spec.loops, "begin", "end"}};
  if (!spec.tail.empty()) {
    const std::string whole = std::to_string(nest_iterations(spec.loops));
    emit("int main_end = end < " + whole + " ? end : " + whole + ";");
    emit("int tail_begin = begin > " + whole + " ? begin - " + whole + " : 0;");
    emit("int tail_end = end - " + whole + ";");
    nests[0].end = "main_end";
    nests.push_back({&spec.tail, "tail_begin", "tail_end"});
  } else if (spec.loops.size() > 1) {
    emit("if (begin >= end) return;");
  }
  const Nest *nest = nullptr;
  bool guarded = false;
  int block = 0;
  std::string parent;
  for (size_t pos = spec.instruction_begin; pos < spec.instruction_end; pos++) {
    const IOp &u = *lin.iops[pos];
    const Nest *owner = nullptr;
    for (const Nest &n : nests)
      if (std::any_of(n.loops->begin(), n.loops->end(),
                      [&](const IOpPtr &l) { return l.get() == &u; }))
        owner = &n;
    if (!owner) {
      emit_op(info, u);
      if (guarded && u.op == Op::ENDLOOP && u.src[0] == nest->loops->front()) {
        indent_level--;
        emit("}");
        guarded = false;
      }
      continue;
    }
    if (&u == owner->loops->front().get()) {
      nest = owner;
      block = static_cast<int>(nest_iterations(*nest->loops));
      parent.clear();
      if (nests.size() > 1 && nest->loops->size() > 1) {
        emit("if (" + nest->start + " < " + nest->end + ") {");
        indent_level++;
        guarded = true;
      }
    }
    const std::string &start = nest->start, &end = nest->end;
    const std::string id = std::to_string(u.id), index = "i" + id;
    val_map[u.id] = index;
    if (nest->loops->size() == 1) {
      emit("for (int " + index + " = " + start + "; " + index + " < " + end + "; " + index +
           "++) {");
      indent_level++;
      continue;
    }
    const int bound = std::get<int>(u.src[0]->arg), stride = block / bound;
    const std::string t = int_literal(stride);
    if (parent.empty()) {
      emit("for (int " + index + " = " + start + " / " + t + "; " + index + " <= (" + end +
           " - 1) / " + t + "; " + index + "++) {");
    } else {
      const std::string skipped = start + " - " + parent;
      emit("int lo" + id + " = " + start + " > " + parent + " ? " +
           (stride == 1 ? skipped : "(" + skipped + ") / " + t) + " : 0;");
      emit("int hi" + id + " = " + end + " - " + parent + " < " + int_literal(block) + " ? " +
           (stride == 1 ? end + " - " + parent
                        : "(" + end + " - " + parent + " - 1) / " + t + " + 1") +
           " : " + int_literal(bound) + ";");
      emit("for (int " + index + " = lo" + id + "; " + index + " < hi" + id + "; " + index +
           "++) {");
    }
    indent_level++;
    if (&u != nest->loops->back().get()) {
      const std::string offset = index + " * " + t;
      emit("int start" + id + " = " + (parent.empty() ? offset : parent + " + " + offset) + ";");
      parent = "start" + id;
    }
    block = stride;
  }
  indent_level = 0;
  emit("}");
}

// powf(-0, 0.5) is +0 and powf(-inf, 0.5) is +inf.
std::string CodegenC::exact_power(const IOp &u) {
  const auto e = exact_exponent(u);
  if (!e)
    return "";
  const std::string x = val_map.at(u.src[0]->id);
  return *e == 1.0f    ? x
         : *e == 2.0f  ? x + " * " + x
         : *e == -1.0f ? "1.0f / " + x
                       : x + " < -0x1.fffffep127f ? -" + x + " : fabsf(sqrtf(" + x + "))";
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
      if (!read_by_name.count(&u))
        break;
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
    if (!read_by_name.count(&u))
      break;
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
    if (!read_by_name.count(&u))
      break;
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
    const IOp &index = *u.src[1];
    const std::string at = spelled_by_load(index)
                               ? "(long long)" + val(index.src[0]) + " + " + val(index.src[1])
                               : val(u.src[1]);
    const StorageType storage = info.storage[std::get<int>(u.src[0]->arg)];
    std::string read = c_element_code(val(u.src[0]), at, storage);
    for (const auto &w : c_widenings)
      if (w.storage == storage)
        read = std::string(w.name) + "(" + read + ")";
    emit("float " + name + " = " + read + ";");
    val_map[u.id] = name;
    break;
  }

  case Op::STORE:
    if (u.src.size() != 3)
      throw std::invalid_argument("C: a masked STORE belongs to a CUDA stage with padded axes");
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

  case Op::POW:
    if (const std::string value = exact_power(u); !value.empty()) {
      std::string name = alloc_tmp();
      emit("float " + name + " = " + value + ";");
      val_map[u.id] = name;
      break;
    }
    [[fallthrough]];
  case Op::EXP:
  case Op::LOG:
  case Op::SQRT:
  case Op::ABS:
  case Op::TANH:
  case Op::ERF:
  case Op::SIN:
  case Op::COS: {
    std::string name = alloc_tmp();
    const char *fn = math_function_name(u.op);
    if (!fn)
      fn = std::find_if(std::begin(builtin_functions), std::end(builtin_functions),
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
    const std::string value = val(u.src[0]) + sym + val(u.src[1]);
    if (arms.count(&u)) {
      val_map[u.id] = "(" + value + ")";
      break;
    }
    std::string name = alloc_tmp();
    emit("float " + name + " = " + value + ";");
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

  case Op::DEFINE_SHARED:
  case Op::BARRIER:
    throw std::invalid_argument("C: " + op_to_str(u.op) + " belongs to a stage of GPU blocks");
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
  case Op::CUDA_OP:
  case Op::PAD:
    throw std::logic_error("C: " + op_to_str(u.op) +
                           " is not a kernel instruction");
  }
}
