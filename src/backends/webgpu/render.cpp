#include "backends/webgpu/render.hpp"
#include "render/codegen.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace {

// Helper functions a stage may call. WGSL bounds the error of sin and cos only
// absolutely and on [-pi, pi], has no erf, and leaves pow undefined for
// negative bases, so these replace the builtins.
enum Helper { Bits, IsNan, Erf, Pow, Trig, HelperCount };

constexpr const char *helper_source[HelperCount] = {
    // A bit pattern as a runtime value: a constant expression may not be an
    // infinity or NaN.
    "fn f32_bits(bits: u32) -> f32 { return bitcast<f32>(bits); }\n",
    "fn is_nan(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }\n",
    // Within one float32 ulp; github.com/njuffa's erff.
    "fn erf_f32(a: f32) -> f32 {\n"
    "  let t = abs(a);\n"
    "  let s = a * a;\n"
    "  if (t > 0.927734375) {\n"
    "    var r = fma(-1.72853470e-5, t, 3.83197126e-4);\n"
    "    let u = fma(-3.88396438e-3, t, 2.42546219e-2);\n"
    "    r = fma(r, s, u);\n"
    "    r = fma(r, t, -1.06777877e-1);\n"
    "    r = fma(r, t, -6.34846687e-1);\n"
    "    r = fma(r, t, -1.28717512e-1);\n"
    "    r = fma(r, t, -t);\n"
    "    r = 1.0 - exp(r);\n"
    "    return select(r, -r, a < 0.0);\n"
    "  }\n"
    "  var r = -5.96761703e-4;\n"
    "  r = fma(r, s, 4.99119423e-3);\n"
    "  r = fma(r, s, -2.67681349e-2);\n"
    "  r = fma(r, s, 1.12819925e-1);\n"
    "  r = fma(r, s, -3.76125336e-1);\n"
    "  r = fma(r, s, 1.28379166e-1);\n"
    "  return fma(r, a, a);\n"
    "}\n",
    // C's powf where WGSL's exp2(y * log2(x)) is undefined or loses the sign:
    // a negative or negative-zero base, and the bases and exponents C fixes at 1.
    "fn pow_f32(x: f32, y: f32) -> f32 {\n"
    "  let ax = abs(x);\n"
    "  if (y == 0.0 || x == 1.0 || (ax == 1.0 && abs(y) == f32_bits(0x7f800000u))) { return 1.0; }\n"
    "  let r = pow(ax, y);\n"
    "  if ((bitcast<u32>(x) & 0x80000000u) == 0u || is_nan(x)) { return r; }\n"
    "  if (y != round(y)) {\n"
    "    return select(f32_bits(0x7fc00000u), r, ax == 0.0 || ax == f32_bits(0x7f800000u));\n"
    "  }\n"
    "  return select(r, -r, abs(y) < 16777216.0 && fract(y * 0.5) != 0.0);\n"
    "}\n",
    // sin(x + shift * pi / 2): reduces by pi / 2 = A + B + C (Cody-Waite) and
    // evaluates Cephes' minimax polynomials on [-pi/4, pi/4]. Within 2 ulp
    // for |x| up to 1e5; beyond that the builtins return some value in [-1, 1].
    "fn trig_f32(x: f32, shift: i32) -> f32 {\n"
    "  if (abs(x) > 1e5) { return select(sin(x), cos(x), shift == 1); }\n"
    "  if (x == 0.0 && shift == 0) { return x; }\n"
    "  let q = round(x * 0.636619772);\n"
    "  var r = fma(-q, 1.57079637, x);\n"
    "  r = fma(-q, -4.37113883e-8, r);\n"
    "  r = fma(-q, -1.77635684e-15, r);\n"
    "  let z = r * r;\n"
    "  let s = fma(r * z, fma(fma(-1.9515295891e-4, z, 8.3321608736e-3), z, -1.6666654611e-1), r);\n"
    "  let c = fma(z * z, fma(fma(2.443315711809948e-5, z, -1.388731625493765e-3), z, 4.166664568298827e-2),\n"
    "              fma(-0.5, z, 1.0));\n"
    "  let quadrant = (i32(q) + shift) & 3;\n"
    "  let v = select(s, c, (quadrant & 1) == 1);\n"
    "  return select(v, -v, quadrant >= 2);\n"
    "}\n",
};

std::string hex(uint32_t bits) {
  char text[16];
  std::snprintf(text, sizeof(text), "0x%08xu", bits);
  return text;
}

class Stage {
public:
  Stage(const Linearizer &lin, const KernelInfo &info, const StageDescriptor &spec,
        const KernelLaunch &launch, size_t index, std::ostringstream &out, bool (&used)[HelperCount])
      : lin(lin), info(info), spec(spec), launch(launch), index(index), out(out), used(used) {}

  void render() {
    if (launch.schedule.kind == ScheduleKind::WgslTreeReduction)
      find_reduction();
    const auto bindings = wgsl_stage_bindings(launch);
    for (size_t b = 0; b < bindings.size(); b++) {
      const size_t global = bindings[b];
      const std::string name = "s" + std::to_string(index) + "_" + param_name(info, global);
      const bool written = b + 1 == bindings.size();
      out << "@group(0) @binding(" << b << ") var<storage, "
          << (written ? "read_write" : "read") << "> " << name << ": array<f32>;\n";
      globals[global] = name;
    }
    if (tree_loop)
      out << "var<workgroup> " << partial() << ": array<f32, " << launch.block_x << ">;\n";
    out << "@compute @workgroup_size(" << launch.block_x << ")\n"
        << "fn " << launch.entry_name
        << "(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n"
        << "    @builtin(local_invocation_index) lid: u32) {\n";
    if (tree_loop) {
      // One workgroup per output; the bound is uniform, so returning keeps
      // the barriers below in uniform control flow.
      emit("let tid = wid.y * nwg.x + wid.x;");
    } else {
      emit("let tid = (wid.y * nwg.x + wid.x) * ", launch.block_x, "u + lid;");
    }
    emit("if (tid >= ", spec.iterations, "u) { return; }");
    for (const auto &u : lin.iops)
      if (u->op == Op::DEFINE_GLOBAL) {
        const auto global = static_cast<size_t>(std::get<int>(u->arg));
        if (auto it = globals.find(global); it != globals.end())
          val_map[u->id] = it->second;
      }
    for (const auto &u : spec.external_dependencies)
      if (u->op == Op::CONST)
        constant(u);
    for (size_t pos = spec.instruction_begin; pos < spec.instruction_end; pos++)
      instruction(pos);
    indent = 0;
    emit("}");
  }

private:
  const Linearizer &lin;
  const KernelInfo &info;
  const StageDescriptor &spec;
  const KernelLaunch &launch;
  size_t index;
  std::ostringstream &out;
  bool (&used)[HelperCount];
  std::unordered_map<size_t, std::string> globals;
  // A tree reduction's loop, its accumulator, and the operation folding a term in.
  IOpPtr tree_loop, tree_acc;
  Op tree_op = Op::ADD;

  std::string partial() const { return "s" + std::to_string(index) + "_partial"; }
  static int bound(const IOpPtr &loop) { return std::get<int>(loop->src[0]->arg); }

  void find_reduction() {
    for (size_t pos = spec.instruction_begin; pos < spec.instruction_end; pos++) {
      const auto &u = lin.iops[pos];
      if (u->op == Op::LOOP && u != spec.loops.front()) {
        if (tree_loop) throw std::invalid_argument("WGSL: a tree reduction needs one inner loop");
        tree_loop = u;
      } else if (u->op == Op::DEFINE_ACC) {
        if (tree_acc) throw std::invalid_argument("WGSL: a tree reduction needs one accumulator");
        tree_acc = u;
      } else if (u->op == Op::WRITE_ACC) {
        const auto &update = u->src[1];
        if ((update->op != Op::ADD && update->op != Op::MINIMUM && update->op != Op::MAXIMUM) ||
            update->src[0]->op != Op::READ_ACC || update->src[0]->src[0] != u->src[0])
          throw std::invalid_argument("WGSL: a tree reduction needs a sum, min or max accumulator");
        tree_op = update->op;
      }
    }
    if (!tree_loop || !tree_acc)
      throw std::invalid_argument("WGSL: a tree reduction needs a loop and an accumulator");
  }

  // Each invocation stored its partial; halve the live partials until slot 0
  // holds the whole reduction, which every invocation then reads.
  void tree_combine(const std::string &acc) {
    const std::string slot = partial() + "[lid]", other = partial() + "[lid + offset]";
    emit(slot, " = ", acc, ";");
    emit("workgroupBarrier();");
    emit("for (var offset = ", launch.block_x / 2, "u; offset > 0u; offset >>= 1u) {");
    emit("  if (lid < offset) {");
    if (tree_op == Op::ADD)
      emit("    ", slot, " = ", slot, " + ", other, ";");
    else
      emit("    ", slot, " = select(", other, ", ", slot, ", ", slot, tree_op == Op::MINIMUM ? " < " : " > ",
           other, " || ", helper(IsNan, slot), ");");
    emit("  }");
    emit("  workgroupBarrier();");
    emit("}");
    emit(acc, " = ", partial(), "[0];");
  }
  std::unordered_map<int, std::string> val_map;
  size_t indent = 1;

  template <class... Parts> void emit(const Parts &...parts) {
    out << std::string(indent * 2, ' ');
    (out << ... << parts);
    out << "\n";
  }

  const std::string &val(const IOpPtr &u) const {
    auto it = val_map.find(u->id);
    if (it == val_map.end())
      throw std::logic_error("WGSL: stage " + std::to_string(index) + " uses " + op_to_str(u->op) +
                             " %" + std::to_string(u->id) + " outside its bindings or scope");
    return it->second;
  }

  std::string helper(Helper h, const std::string &args) {
    used[h] = true;
    static constexpr const char *names[HelperCount] = {"f32_bits", "is_nan", "erf_f32", "pow_f32",
                                                       "trig_f32"};
    if (h == Pow) used[Bits] = used[IsNan] = true;
    return std::string(names[h]) + "(" + args + ")";
  }

  // A runtime value, never a constant expression: WGSL evaluates those when
  // it creates the shader and rejects one that is or computes an infinity or
  // NaN, such as sqrt(-1.0) or exp(100.0).
  std::string float_literal(float value) { return helper(Bits, hex(float_bits(value))); }

  static std::string int_literal(int value) {
    return value == INT_MIN ? std::string("bitcast<i32>(0x80000000u)") : std::to_string(value);
  }

  void constant(const IOpPtr &u) {
    val_map[u->id] = u->dtype == Dtype::FLOAT ? float_literal(std::get<float>(u->arg))
                                              : int_literal(std::get<int>(u->arg));
  }

  std::string elementwise(const IOp &node, const std::vector<std::string> &a) {
    switch (node.op) {
    case Op::ADD:
      return a[0] + " + " + a[1];
    case Op::SUB:
      return a[0] + " - " + a[1];
    case Op::MUL:
      return a[0] + " * " + a[1];
    case Op::DIV:
      return a[0] + " / " + a[1];
    case Op::MINIMUM:
    case Op::MAXIMUM:
      return "select(" + a[1] + ", " + a[0] + ", " + a[0] + (node.op == Op::MINIMUM ? " < " : " > ") +
             a[1] + " || " + helper(IsNan, a[0]) + ")";
    case Op::CMPLT:
      return "select(0.0, 1.0, " + a[0] + " < " + a[1] + ")";
    case Op::CMPEQ:
      return "select(0.0, 1.0, " + a[0] + " == " + a[1] + ")";
    case Op::WHERE:
      return "select(" + a[2] + ", " + a[1] + ", " + a[0] + " != 0.0 || " + helper(IsNan, a[0]) + ")";
    case Op::EXP:
      return "exp(" + a[0] + ")";
    case Op::LOG:
      return "log(" + a[0] + ")";
    case Op::SQRT:
      return "sqrt(" + a[0] + ")";
    case Op::ABS:
      return "abs(" + a[0] + ")";
    case Op::TANH:
      return "tanh(" + a[0] + ")";
    case Op::ERF:
      return helper(Erf, a[0]);
    case Op::POW:
      return helper(Pow, a[0] + ", " + a[1]);
    case Op::SIN:
      return helper(Trig, a[0] + ", 0");
    case Op::COS:
      return helper(Trig, a[0] + ", 1");
    default:
      throw std::logic_error("WGSL: no elementwise spelling for " + op_to_str(node.op));
    }
  }

  void rand(const IOp &u, const std::string &name) {
    auto mix = [&](const std::string &x) {
      for (int k = 0; k < 3; k++) {
        emit(x, " ^= ", x, " >> ", rand_mix_shifts[k], "u;");
        if (k < 2)
          emit(x, " *= ", hex(rand_mix_multipliers[k]), ";");
      }
    };
    const std::string key = name + "_key", h = name + "_h";
    emit("var ", key, ": u32 = bitcast<u32>(", val(u.src[0]), ");");
    mix(key);
    emit(key, " ^= ", hex(static_cast<uint32_t>(std::get<int>(u.arg))), ";");
    mix(key);
    emit("var ", h, ": u32 = bitcast<u32>(", val(u.src[1]), ");");
    mix(h);
    emit(h, " ^= ", key, ";");
    mix(h);
    emit("let ", name, " = f32(", h, " >> 8u) * ", float_literal(0x1p-24f), ";");
  }

  void instruction(size_t pos) {
    const auto &u = lin.iops[pos];
    const std::string name = "v" + std::to_string(u->id);
    switch (u->op) {
    case Op::CONST:
      constant(u);
      break;
    case Op::LOOP: {
      const std::string i = "idx" + std::to_string(u->id);
      val_map[u->id] = i;
      if (const auto own = std::find(spec.loops.begin(), spec.loops.end(), u);
          own != spec.loops.end()) {
        // An invocation runs one iteration of the stage's loop nest: the
        // digits of its index, the outermost loop's first.
        size_t inner = 1;
        for (auto loop = own + 1; loop != spec.loops.end(); ++loop)
          inner *= static_cast<size_t>(bound(*loop));
        std::string digit = inner == 1 ? "tid" : "tid / " + std::to_string(inner) + "u";
        if (own != spec.loops.begin())
          digit = (inner == 1 ? digit : "(" + digit + ")") + " % " + std::to_string(bound(u)) + "u";
        emit("let ", i, " = i32(", digit, ");");
      } else if (u == tree_loop) {
        emit("for (var ", i, ": i32 = ", int_literal(std::get<int>(u->arg)), " + i32(lid); ", i, " < ",
             val(u->src[0]), "; ", i, " += ", launch.block_x, ") {");
        indent++;
      } else {
        emit("for (var ", i, ": i32 = ", int_literal(std::get<int>(u->arg)), "; ", i, " < ",
             val(u->src[0]), "; ", i, "++) {");
        indent++;
      }
      break;
    }
    case Op::ENDLOOP:
      if (std::find(spec.loops.begin(), spec.loops.end(), u->src[0]) == spec.loops.end()) {
        indent--;
        emit("}");
      }
      if (tree_loop && u->src[0] == tree_loop)
        tree_combine(val(tree_acc));
      break;
    case Op::IADD:
    case Op::IMUL:
    case Op::IDIV:
    case Op::IREM: {
      const char *symbol = u->op == Op::IADD   ? " + "
                           : u->op == Op::IMUL ? " * "
                           : u->op == Op::IDIV ? " / "
                                               : " % ";
      emit("let ", name, ": i32 = ", val(u->src[0]), symbol, val(u->src[1]), ";");
      val_map[u->id] = name;
      break;
    }
    case Op::INDEX: {
      const std::string &x = val(u->src[0]);
      const int bound = std::get<int>(u->arg);
      if (u->src.size() == 2) {
        // Typed: two constant operands would make an abstract integer, and WGSL
        // rejects a bitcast of a negative one.
        const std::string d = name + "_d";
        emit("let ", d, ": i32 = ", x, " - ", val(u->src[1]), ";");
        emit("let ", name, " = select(0, ", d, ", bitcast<u32>(", d, ") < ", bound, "u);");
      } else {
        emit("let ", name, " = select(0, i32(", x, "), ", x, " >= 0.0 && ", x, " < ",
             float_literal(static_cast<float>(bound)), ");");
      }
      val_map[u->id] = name;
      break;
    }
    case Op::ITOF:
      emit("let ", name, " = f32(", val(u->src[0]), ");");
      val_map[u->id] = name;
      break;
    case Op::LOAD:
      emit("let ", name, " = ", val(u->src[0]), "[", val(u->src[1]), "];");
      val_map[u->id] = name;
      break;
    case Op::STORE:
      emit(tree_loop ? "if (lid == 0u) { " : "", val(u->src[0]), "[", val(u->src[1]), "] = ", val(u->src[2]),
           tree_loop ? "; }" : ";");
      break;
    case Op::DEFINE_ACC:
      emit("var ", name, ": f32 = ", val(u->src[0]), ";");
      val_map[u->id] = name;
      break;
    case Op::READ_ACC:
      emit("let ", name, " = ", val(u->src[0]), ";");
      val_map[u->id] = name;
      break;
    case Op::WRITE_ACC:
      emit(val(u->src[0]), " = ", val(u->src[1]), ";");
      break;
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
    case Op::COS: {
      std::vector<std::string> args;
      for (const auto &operand : u->src)
        args.push_back(val(operand));
      emit("let ", name, " = ", elementwise(*u, args), ";");
      val_map[u->id] = name;
      break;
    }
    case Op::RAND:
      rand(*u, name);
      val_map[u->id] = name;
      break;
    default:
      throw std::runtime_error("WGSL: unsupported stage instruction " + op_to_str(u->op));
    }
  }
};

} // namespace

std::vector<size_t> wgsl_stage_bindings(const KernelLaunch &launch) {
  std::vector<size_t> bindings = launch.read_buffers;
  bindings.push_back(launch.destination_buffer);
  return bindings;
}

WgslCode generate_wgsl(const KernelPlan &plan, const std::string &kernel_name) {
  validate_kernel_name(kernel_name);
  // Entry points append "_stage_N"; "_" would start them with a reserved "__".
  if (kernel_name == "_")
    throw std::runtime_error("codegen: kernel name '_' cannot name a WGSL entry point");
  validate_plan(plan, genType::WGSL);
  Linearizer lin;
  lin.linearize(plan, true);
  const auto info = validate_stages(lin, kernel_name);
  const auto stages = lowered_stages(plan, lin);
  WgslCode code;
  std::string body;
  bool used[HelperCount] = {};
  auto prelude = [](const bool (&helpers)[HelperCount]) {
    std::string text;
    for (int h = 0; h < HelperCount; h++)
      if (helpers[h])
        text += helper_source[h];
    return text + (text.empty() ? "" : "\n");
  };
  for (size_t k = 0; k < stages.size(); k++) {
    const StagePlan &stage = *stages[k];
    const StageDescriptor &spec = lin.stage_specs[k];
    const bool tree = stage.schedule.kind == ScheduleKind::WgslTreeReduction;
    if (!tree && stage.schedule.kind != ScheduleKind::Scalar &&
        stage.schedule.kind != ScheduleKind::WgslOutputBlock)
      throw std::invalid_argument("WGSL: unsupported stage schedule " +
                                  schedule_name(stage.schedule.kind));
    const std::uint32_t size = tree ? static_cast<std::uint32_t>(stage.schedule.reduction_chunk)
                                    : wgsl_workgroup_size;
    const uint64_t groups = tree ? spec.iterations : (static_cast<uint64_t>(spec.iterations) + size - 1) / size;
    if (groups > std::numeric_limits<uint32_t>::max())
      throw std::overflow_error("WGSL stage workgroup count exceeds uint32 range");
    KernelLaunch launch{stage_name(kernel_name, k), static_cast<uint32_t>(groups), size,
                        spec.output_numel, stage.destination_buffer, stage.read_buffers};
    launch.schedule = stage.schedule;
    std::ostringstream text;
    bool stage_used[HelperCount] = {};
    Stage(lin, info, spec, launch, k, text, stage_used).render();
    for (int h = 0; h < HelperCount; h++)
      used[h] = used[h] || stage_used[h];
    body += (k ? "\n" : "") + text.str();
    launch.source = prelude(stage_used) + text.str();
    code.launches.push_back(std::move(launch));
  }
  code.source = prelude(used) + body;
  return code;
}
