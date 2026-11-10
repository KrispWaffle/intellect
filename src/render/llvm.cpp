#include "render/llvm.hpp"
#include <algorithm>
#include <cstdio>
#include <stdexcept>

// LLVM before 19 has no llvm.tanh intrinsic and no version has llvm.erf, so
// TANH and ERF call the C library.
static const struct {
  Op op;
  const char *name;
  size_t arity;
} math_functions[] = {
    {Op::EXP, "llvm.exp.f32", 1},   {Op::LOG, "llvm.log.f32", 1},
    {Op::SQRT, "llvm.sqrt.f32", 1}, {Op::ABS, "llvm.fabs.f32", 1},
    {Op::TANH, "tanhf", 1},         {Op::ERF, "erff", 1},
    {Op::POW, "llvm.pow.f32", 2},   {Op::SIN, "llvm.sin.f32", 1},
    {Op::COS, "llvm.cos.f32", 1}};

std::string CodegenLLVM::float_constant(float f) {
  // LLVM spells float constants as the hex bits of the equal double. Widen
  // from the bits: a hardware conversion would quiet a signaling NaN.
  uint32_t bits = float_bits(f);
  uint64_t sign = bits >> 31;
  uint64_t exp = (bits >> 23) & 0xff;
  uint64_t man = bits & 0x7fffff;
  if (exp == 0xff) {
    exp = 0x7ff;
  } else if (exp != 0) {
    exp += 1023 - 127;
  } else if (man != 0) {
    int shift = 0;
    while (!(man & 0x800000)) {
      man <<= 1;
      shift++;
    }
    man &= 0x7fffff;
    exp = 1023 - 126 - shift;
  }
  char buf[24];
  std::snprintf(buf, sizeof(buf), "0x%016llX",
                static_cast<unsigned long long>(sign << 63 | exp << 52 |
                                                man << 29));
  return buf;
}

std::string CodegenLLVM::get_val(const IOp &u) {
  if (u.op == Op::CONST)
    return u.dtype == Dtype::INT ? std::to_string(std::get<int>(u.arg))
                                 : float_constant(std::get<float>(u.arg));
  return val_map.at(u.id);
}

void CodegenLLVM::emit_label(const std::string &label) {
  out << label << ":\n";
}

// Each LOOP n becomes loop<n> (header with the index phi), body<n>, latch<n>
// (the only back edge, so the phi has exactly two predecessors however the
// body branches) and exit<n>. Accumulators are entry-block allocas that
// mem2reg can promote.
std::string CodegenLLVM::generate(const Linearizer &lin, const std::string &kernel_name) {
  KernelInfo info = validate_kernel(lin, kernel_name);
  return render(lin, info, kernel_name, {});
}

std::string generate_llvm(const KernelPlan &plan, const std::string &kernel_name) {
  validate_kernel_name(kernel_name);
  validate_plan(plan, genType::LLVM);
  Linearizer lin;
  lin.linearize(plan, true);
  KernelInfo info = validate_stages(lin, kernel_name);
  CodegenLLVM codegen;
  return codegen.render(lin, info, kernel_name, lowered_stages(plan, lin));
}

std::string CodegenLLVM::render(const Linearizer &lin, const KernelInfo &info,
                                const std::string &kernel_name,
                                const std::vector<const StagePlan *> &stages) {
  reset();

  out << "define void @" << kernel_name << "(";
  for (size_t i = 0; i < info.num_globals; i++) {
    if (i > 0) out << ", ";
    out << "ptr %" << param_name(info, i);
  }
  out << ") {\n";
  emit_label("entry");
  indent_level = 1;
  for (auto &u : lin.iops)
    if (u->op == Op::DEFINE_ACC)
      emit("%acc" + std::to_string(u->id) + " = alloca float, align 4");

  block = "entry";
  loops.clear();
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
          emit_blocks(lin, info, stage, spec, full);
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

  emit("ret void");
  out << "}\n";
  for (const auto &f : math_functions)
    if (std::any_of(lin.iops.begin(), lin.iops.end(),
                    [&](const IOpPtr &u) { return u->op == f.op; })) {
      out << "declare float @" << f.name << "(float";
      for (size_t i = 1; i < f.arity; i++)
        out << ", float";
      out << ")\n";
    }

  return out.str();
}

void CodegenLLVM::emit_op(const KernelInfo &info, const IOp &u, int loop_start) {
  std::string id = std::to_string(u.id);
  std::string res = "%v" + id + lane_suffix;

  switch (u.op) {
    case Op::DEFINE_GLOBAL:
      val_map[u.id] = "%" + param_name(info, std::get<int>(u.arg));
      break;

    case Op::CONST:
      break;

    case Op::LOOP: {
      std::string i = "%i" + id;
      emit("br label %loop" + id);
      emit_label("loop" + id);
      emit(i + " = phi i64 [ " + std::to_string(loop_start) +
           ", %" + block + " ], [ " + i + ".next, %latch" + id + " ]");
      emit("%c" + id + " = icmp slt i64 " + i + ", " + get_val(*u.src[0]));
      emit("br i1 %c" + id + ", label %body" + id + ", label %exit" + id);
      emit_label("body" + id);
      block = "body" + id;
      loops.push_back(id);
      val_map[u.id] = i;
      break;
    }

    case Op::ENDLOOP: {
      std::string loop = loops.back();
      loops.pop_back();
      emit("br label %latch" + loop);
      emit_label("latch" + loop);
      emit("%i" + loop + ".next = add nuw nsw i64 %i" + loop + ", 1");
      emit("br label %loop" + loop);
      emit_label("exit" + loop);
      block = "exit" + loop;
      break;
    }

    case Op::IADD:
    case Op::IMUL:
    case Op::IDIV:
    case Op::IREM: {
      // The verifier proved every index nonnegative and within int range.
      const char *inst = u.op == Op::IADD   ? "add nuw nsw"
                         : u.op == Op::IMUL ? "mul nuw nsw"
                         : u.op == Op::IDIV ? "udiv"
                                            : "urem";
      emit(res + " = " + inst + " i64 " + get_val(*u.src[0]) + ", " +
           get_val(*u.src[1]));
      val_map[u.id] = res;
      break;
    }

    case Op::INDEX: {
      std::string x = get_val(*u.src[0]);
      if (u.src.size() == 2) {
        emit(res + ".d = sub nsw i64 " + x + ", " + get_val(*u.src[1]));
        emit(res + ".in = icmp ult i64 " + res + ".d, " + std::to_string(std::get<int>(u.arg)));
        emit(res + " = select i1 " + res + ".in, i64 " + res + ".d, i64 0");
        val_map[u.id] = res;
        break;
      }
      emit(res + ".lo = fcmp oge float " + x + ", " + float_constant(0.0f));
      emit(res + ".hi = fcmp olt float " + x + ", " +
           float_constant(static_cast<float>(std::get<int>(u.arg))));
      emit(res + ".in = and i1 " + res + ".lo, " + res + ".hi");
      emit(res + ".x = select i1 " + res + ".in, float " + x + ", float " +
           float_constant(0.0f));
      emit(res + " = fptosi float " + res + ".x to i64");
      val_map[u.id] = res;
      break;
    }

    case Op::ITOF:
      emit(res + " = sitofp i64 " + get_val(*u.src[0]) + " to float");
      val_map[u.id] = res;
      break;

    case Op::LOAD:
    case Op::STORE: {
      std::string ptr = "%p" + id + lane_suffix;
      emit(ptr + " = getelementptr inbounds float, ptr " + val_map.at(u.src[0]->id) +
           ", i64 " + get_val(*u.src[1]));
      if (u.op == Op::LOAD) {
        emit(res + " = load float, ptr " + ptr + ", align 4");
        val_map[u.id] = res;
      } else {
        emit("store float " + get_val(*u.src[2]) + ", ptr " + ptr + ", align 4");
      }
      break;
    }

    case Op::DEFINE_ACC:
      val_map[u.id] = "%acc" + id;
      emit("store float " + get_val(*u.src[0]) + ", ptr %acc" + id + ", align 4");
      break;

    case Op::READ_ACC:
      emit(res + " = load float, ptr " + val_map.at(u.src[0]->id) + ", align 4");
      val_map[u.id] = res;
      break;

    case Op::WRITE_ACC:
      emit("store float " + get_val(*u.src[1]) + ", ptr " +
           val_map.at(u.src[0]->id) + ", align 4");
      break;

    case Op::MINIMUM:
    case Op::MAXIMUM: {
      // A NaN lhs wins, a NaN rhs fails the compare and wins, ties pick rhs.
      std::string a = get_val(*u.src[0]), b = get_val(*u.src[1]);
      emit(res + ".lt = fcmp " + (u.op == Op::MINIMUM ? "olt" : "ogt") +
           " float " + a + ", " + b);
      emit(res + ".nan = fcmp uno float " + a + ", " + a);
      emit(res + ".pick = or i1 " + res + ".lt, " + res + ".nan");
      emit(res + " = select i1 " + res + ".pick, float " + a + ", float " + b);
      val_map[u.id] = res;
      break;
    }

    case Op::CMPLT:
    case Op::CMPEQ: {
      const char *compare = u.src[0]->dtype == Dtype::INT ? "icmp eq i64 "
                            : u.op == Op::CMPLT           ? "fcmp olt float "
                                                          : "fcmp oeq float ";
      emit(res + ".c = " + compare + get_val(*u.src[0]) + ", " + get_val(*u.src[1]));
      emit(res + " = select i1 " + res + ".c, float " + float_constant(1.0f) +
           ", float " + float_constant(0.0f));
      val_map[u.id] = res;
      break;
    }

    case Op::WHERE:
      emit(res + ".c = fcmp une float " + get_val(*u.src[0]) + ", " +
           float_constant(0.0f));
      emit(res + " = select i1 " + res + ".c, float " + get_val(*u.src[1]) +
           ", float " + get_val(*u.src[2]));
      val_map[u.id] = res;
      break;

    case Op::EXP:
    case Op::LOG:
    case Op::SQRT:
    case Op::ABS:
    case Op::TANH:
    case Op::ERF:
    case Op::POW:
    case Op::SIN:
    case Op::COS: {
      const char *name =
          std::find_if(std::begin(math_functions), std::end(math_functions),
                       [&](const auto &f) { return f.op == u.op; })
              ->name;
      std::string args;
      for (const auto &s : u.src)
        args += (args.empty() ? "float " : ", float ") + get_val(*s);
      emit(res + " = call float @" + name + "(" + args + ")");
      val_map[u.id] = res;
      break;
    }

    case Op::ADD:
    case Op::SUB:
    case Op::MUL:
    case Op::DIV: {
      const char *inst = u.op == Op::ADD   ? "fadd"
                         : u.op == Op::SUB ? "fsub"
                         : u.op == Op::MUL ? "fmul"
                                           : "fdiv";
      emit(res + " = " + inst + " float " + get_val(*u.src[0]) + ", " +
           get_val(*u.src[1]));
      val_map[u.id] = res;
      break;
    }

    case Op::RAND: {
      int step = 0;
      auto mix = [&](std::string x) {
        for (int k = 0; k < 3; k++, step++) {
          const std::string shifted = res + ".s" + std::to_string(step);
          emit(shifted + " = lshr i32 " + x + ", " + std::to_string(rand_mix_shifts[k]));
          emit(res + ".x" + std::to_string(step) + " = xor i32 " + x + ", " + shifted);
          x = res + ".x" + std::to_string(step);
          if (k < 2) {
            emit(res + ".m" + std::to_string(step) + " = mul i32 " + x + ", " +
                 std::to_string(std::bit_cast<int32_t>(rand_mix_multipliers[k])));
            x = res + ".m" + std::to_string(step);
          }
        }
        return x;
      };
      emit(res + ".seed = bitcast float " + get_val(*u.src[0]) + " to i32");
      emit(res + ".stream = xor i32 " + mix(res + ".seed") + ", " +
           std::to_string(std::get<int>(u.arg)));
      const std::string key = mix(res + ".stream");
      emit(res + ".index = trunc i64 " + get_val(*u.src[1]) + " to i32");
      emit(res + ".keyed = xor i32 " + mix(res + ".index") + ", " + key);
      emit(res + ".top = lshr i32 " + mix(res + ".keyed") + ", 8");
      emit(res + ".f = uitofp i32 " + res + ".top to float");
      emit(res + " = fmul float " + res + ".f, " + float_constant(0x1p-24f));
      val_map[u.id] = res;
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
      throw std::logic_error("LLVM: " + op_to_str(u.op) +
                             " is not a kernel instruction");
  }
}

// Each lane owns one output and keeps the scalar schedule's ascending
// recurrence, seed and unflagged arithmetic; only independent outputs are
// interleaved. Lane accumulators are phis of the recurrence loop.
void CodegenLLVM::emit_blocks(const Linearizer &lin, const KernelInfo &info,
                              const StagePlan &stage,
                              const StageDescriptor &spec, int full) {
  const IOp &compute = *stage.compute;
  const auto layout = contiguous_layout(compute);
  const bool matmul = compute.op == Op::MATMUL;
  const ReduceKind kind = matmul ? ReduceKind::Sum : compute.reduction.kind;
  const bool seeded = kind == ReduceKind::Min || kind == ReduceKind::Max;
  const int width = stage.schedule.output_block;
  const int start = seeded ? 1 : 0;
  const bool recurrence = start < layout.extent;
  // Names derive from the stage's unique outer LOOP id.
  const std::string tag = "o" + std::to_string(spec.loops.front()->id);
  const std::string p = "%" + tag + ".";
  auto buffer = [&](const IOpPtr &node) {
    for (size_t i = 0; i < lin.buffer_specs.size(); i++)
      if (lin.buffer_specs[i].source == node)
        return "%" + param_name(info, i);
    throw std::logic_error("LLVM: compute operand has no buffer");
  };
  auto index = [&](const std::string &name, const std::string &inst,
                   const std::string &a, const std::string &b) {
    emit(name + " = " + inst + " i64 " + a + ", " + b);
    return name;
  };
  auto add = [&](const std::string &name, const std::string &a,
                 const std::string &b) {
    return a == "0" ? b : b == "0" ? a : index(name, "add nuw nsw", a, b);
  };
  auto mul = [&](const std::string &name, const std::string &a, int b) {
    return a == "0" || b == 1 ? a
                              : index(name, "mul nuw nsw", a, std::to_string(b));
  };
  auto load = [&](const std::string &name, const std::string &ptr,
                  const std::string &at) {
    emit(name + ".p = getelementptr inbounds float, ptr " + ptr + ", i64 " + at);
    emit(name + " = load float, ptr " + name + ".p, align 4");
    return name;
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
  const std::string inner = std::to_string(layout.inner);

  emit("br label %" + tag + ".outer");
  emit_label(tag + ".outer");
  emit(p + "q = phi i64 [ 0, %" + block + " ], [ " + p + "q.next, %" + tag +
       ".done ]");
  emit(p + "qc = icmp slt i64 " + p + "q, " + std::to_string(full));
  emit("br i1 " + p + "qc, label %" + tag + ".lanes, label %" + tag + ".exit");
  emit_label(tag + ".lanes");
  std::vector<std::string> outs, a, b, seeds;
  // q is a multiple of width, so when width divides inner a block's lanes
  // share lane 0's row and take consecutive columns. Stating that lets clang
  // vectorize the lanes' loads whatever the store steps read after the loop:
  // without it, a fused bias's per-lane index made block8 1.6x slower.
  const bool one_row = layout.outer != 1 && layout.inner != 1 && layout.inner % width == 0;
  std::string row0, col0;
  for (int j = 0; j < width; j++) {
    std::string l = std::to_string(j);
    std::string o = j ? index(p + "t" + l, "add nuw nsw", p + "q", l) : p + "q";
    // Output o is (o / inner, o % inner) of the [outer, inner] result.
    std::string row = layout.outer == 1   ? "0"
                      : layout.inner == 1 ? o
                      : one_row && j      ? row0
                                          : index(p + "row" + l, "udiv", o, inner);
    std::string col = layout.inner == 1   ? "0"
                      : layout.outer == 1 ? o
                      : one_row && j      ? index(p + "col" + l, "add nuw nsw", col0, l)
                                          : index(p + "col" + l, "urem", o, inner);
    if (!j) {
      row0 = row;
      col0 = col;
    }
    outs.push_back(o);
    if (matmul) {
      a.push_back(mul(p + "a" + l, row, a_strides[0]));
      b.push_back(mul(p + "b" + l, col, b_strides[1]));
    } else {
      a.push_back(add(p + "a" + l, mul(p + "ra" + l, row,
                                       layout.extent * layout.inner),
                      col));
    }
    seeds.push_back(seeded ? load(p + "seed" + l, lhs, a.back())
                           : float_constant(0.0f));
  }
  std::vector<std::string> results = seeds;
  if (recurrence) {
    emit("br label %" + tag + ".loop");
    emit_label(tag + ".loop");
    emit(p + "r = phi i64 [ " + std::to_string(start) + ", %" + tag +
         ".lanes ], [ " + p + "r.next, %" + tag + ".body ]");
    for (int j = 0; j < width; j++) {
      std::string l = std::to_string(j);
      results[j] = p + "s" + l;
      emit(results[j] + " = phi float [ " + seeds[j] + ", %" + tag +
           ".lanes ], [ " + p + "n" + l + ", %" + tag + ".body ]");
    }
    emit(p + "rc = icmp slt i64 " + p + "r, " + std::to_string(layout.extent));
    emit("br i1 " + p + "rc, label %" + tag + ".body, label %" + tag + ".done");
    emit_label(tag + ".body");
    std::string step = mul(p + "d", p + "r", matmul ? b_strides[0] : layout.inner);
    std::string a_step = matmul ? mul(p + "e", p + "r", a_strides[1]) : p + "r";
    for (int j = 0; j < width; j++) {
      std::string l = std::to_string(j), s = results[j], n = p + "n" + l;
      std::string v;
      if (matmul) {
        std::string x = load(p + "x" + l, lhs, add(p + "xi" + l, a[j], a_step));
        std::string y = load(p + "y" + l, rhs, add(p + "yi" + l, b[j], step));
        v = p + "v" + l;
        emit(v + " = fmul float " + x + ", " + y);
      } else {
        v = load(p + "v" + l, lhs, add(p + "vi" + l, a[j], step));
      }
      if (seeded) {
        // A NaN lhs wins, a NaN rhs fails the compare and wins, ties pick rhs.
        emit(n + ".lt = fcmp " + (kind == ReduceKind::Min ? "olt" : "ogt") +
             " float " + s + ", " + v);
        emit(n + ".nan = fcmp uno float " + s + ", " + s);
        emit(n + ".pick = or i1 " + n + ".lt, " + n + ".nan");
        emit(n + " = select i1 " + n + ".pick, float " + s + ", float " + v);
      } else {
        emit(n + " = fadd float " + s + ", " + v);
      }
    }
    emit(p + "r.next = add nuw nsw i64 " + p + "r, 1");
    emit("br label %" + tag + ".loop");
  } else {
    emit("br label %" + tag + ".done");
  }
  emit_label(tag + ".done");
  // Each lane finishes as the scalar lowering does after its reduction loop,
  // under its own value names.
  const auto store = store_steps(lin, spec);
  for (int j = 0; j < width; j++) {
    lane_suffix = ".l" + std::to_string(j);
    val_map[store.loop->id] = outs[j];
    val_map[store.acc->id] = results[j];
    for (const auto &u : store.steps)
      emit_op(info, *u, 0);
  }
  lane_suffix.clear();
  emit(p + "q.next = add nuw nsw i64 " + p + "q, " + std::to_string(width));
  emit("br label %" + tag + ".outer");
  emit_label(tag + ".exit");
  block = tag + ".exit";
}
