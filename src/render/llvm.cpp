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

std::string CodegenLLVM::generate(const Linearizer &lin, const std::string &kernel_name) {
  KernelInfo info = validate_kernel(lin, kernel_name);
  require_ir_stages(lin, "LLVM");
  return render(lin, info, kernel_name);
}

std::string generate_llvm(const KernelPlan &plan, const std::string &kernel_name) {
  validate_kernel_name(kernel_name);
  Linearizer lin;
  lin.linearize(plan, genType::LLVM, true);
  KernelInfo info = validate_stages(lin, kernel_name);
  CodegenLLVM codegen;
  return codegen.render(lin, info, kernel_name);
}

std::string CodegenLLVM::render(const Linearizer &lin, const KernelInfo &info,
                                const std::string &kernel_name) {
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
  for (const auto &u : lin.iops)
    emit_op(info, *u);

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

// f16 widens with integer steps and one exact multiply, as in C: fpext from
// half could quiet a signaling NaN and becomes a library call on targets
// without F16C.
void CodegenLLVM::emit_narrow_load(const std::string &res, const std::string &ptr,
                                   const std::string &buffer, const std::string &index,
                                   StorageType storage) {
  const int bits = storage_bits(storage);
  if (bits >= 8) {
    const std::string type = "i" + std::to_string(bits);
    emit(ptr + " = getelementptr inbounds " + type + ", ptr " + buffer + ", i64 " + index);
    emit(res + ".h = load " + type + ", ptr " + ptr + ", align " + std::to_string(bits / 8));
    emit(res + ".w = zext " + type + " " + res + ".h to i32");
  } else {
    const int per_byte = 8 / bits;
    emit(res + ".at = lshr i64 " + index + ", " + std::to_string(std::countr_zero(unsigned(per_byte))));
    emit(ptr + " = getelementptr inbounds i8, ptr " + buffer + ", i64 " + res + ".at");
    emit(res + ".h = load i8, ptr " + ptr + ", align 1");
    emit(res + ".byte = zext i8 " + res + ".h to i32");
    emit(res + ".i = trunc i64 " + index + " to i32");
    emit(res + ".k = and i32 " + res + ".i, " + std::to_string(per_byte - 1));
    emit(res + ".sh = mul i32 " + res + ".k, " + std::to_string(bits));
    emit(res + ".v = lshr i32 " + res + ".byte, " + res + ".sh");
    emit(res + ".w = and i32 " + res + ".v, " + std::to_string((1 << bits) - 1));
  }
  auto with_sign = [&](int sign) {
    emit(res + ".g = and i32 " + res + ".w, " + std::to_string(sign));
    emit(res + ".gs = shl i32 " + res + ".g, " + std::to_string(31 - std::countr_zero(unsigned(sign))));
    emit(res + ".z = or i32 " + res + ".y, " + res + ".gs");
    emit(res + " = bitcast i32 " + res + ".z to float");
  };
  switch (storage) {
  case StorageType::F32:
    break;
  case StorageType::BF16:
    emit(res + ".b = shl i32 " + res + ".w, 16");
    emit(res + " = bitcast i32 " + res + ".b to float");
    return;
  case StorageType::U8:
  case StorageType::U4:
    emit(res + " = uitofp i32 " + res + ".w to float");
    return;
  case StorageType::F16:
    emit(res + ".m = and i32 " + res + ".w, 32767");
    emit(res + ".s = shl i32 " + res + ".m, 13");
    emit(res + ".f = bitcast i32 " + res + ".s to float");
    emit(res + ".x = fmul float " + res + ".f, " + float_constant(0x1p112f));
    emit(res + ".xb = bitcast float " + res + ".x to i32");
    emit(res + ".e = and i32 " + res + ".w, 31744");
    emit(res + ".special = icmp eq i32 " + res + ".e, 31744");
    emit(res + ".o = or i32 " + res + ".xb, 2139095040");
    emit(res + ".y = select i1 " + res + ".special, i32 " + res + ".o, i32 " + res + ".xb");
    with_sign(0x8000);
    return;
  case StorageType::E2M1:
    emit(res + ".n = and i32 " + res + ".w, 7");
    emit(res + ".s = shl i32 " + res + ".n, 22");
    emit(res + ".x = add i32 " + res + ".s, 1056964608");
    emit(res + ".t = mul i32 " + res + ".n, 1056964608");
    emit(res + ".e = and i32 " + res + ".w, 6");
    emit(res + ".tiny = icmp eq i32 " + res + ".e, 0");
    emit(res + ".y = select i1 " + res + ".tiny, i32 " + res + ".t, i32 " + res + ".x");
    with_sign(0x8);
    return;
  case StorageType::E4M3:
    emit(res + ".n = and i32 " + res + ".w, 127");
    emit(res + ".s = shl i32 " + res + ".n, 20");
    emit(res + ".x = add i32 " + res + ".s, 1006632960");
    emit(res + ".nan = icmp eq i32 " + res + ".n, 127");
    emit(res + ".o = select i1 " + res + ".nan, i32 2146435072, i32 " + res + ".x");
    emit(res + ".f = uitofp i32 " + res + ".n to float");
    emit(res + ".tf = fmul float " + res + ".f, " + float_constant(0x1p-9f));
    emit(res + ".t = bitcast float " + res + ".tf to i32");
    emit(res + ".e = and i32 " + res + ".w, 120");
    emit(res + ".tiny = icmp eq i32 " + res + ".e, 0");
    emit(res + ".y = select i1 " + res + ".tiny, i32 " + res + ".t, i32 " + res + ".o");
    with_sign(0x80);
    return;
  case StorageType::E8M0:
    emit(res + ".x = shl i32 " + res + ".w, 23");
    emit(res + ".lo = icmp eq i32 " + res + ".w, 0");
    emit(res + ".hi = icmp eq i32 " + res + ".w, 255");
    emit(res + ".edge = or i1 " + res + ".lo, " + res + ".hi");
    emit(res + ".q = select i1 " + res + ".edge, i32 4194304, i32 0");
    emit(res + ".z = or i32 " + res + ".x, " + res + ".q");
    emit(res + " = bitcast i32 " + res + ".z to float");
    return;
  }
  throw std::logic_error(std::string("LLVM: no widening of ") + storage_name(storage));
}

void CodegenLLVM::emit_op(const KernelInfo &info, const IOp &u) {
  std::string id = std::to_string(u.id);
  std::string res = "%v" + id;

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
      emit(i + " = phi i64 [ " + std::to_string(std::get<int>(u.arg)) +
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
      if (u.op == Op::STORE && u.src.size() != 3)
        throw std::invalid_argument("LLVM: a masked STORE belongs to a CUDA stage with padded axes");
      std::string ptr = "%p" + id;
      const StorageType storage =
          u.op == Op::LOAD ? info.storage[std::get<int>(u.src[0]->arg)] : StorageType::F32;
      if (storage != StorageType::F32) {
        emit_narrow_load(res, ptr, val_map.at(u.src[0]->id), get_val(*u.src[1]), storage);
        val_map[u.id] = res;
        break;
      }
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

    case Op::DEFINE_SHARED:
    case Op::BARRIER:
      throw std::invalid_argument("LLVM: " + op_to_str(u.op) + " belongs to a stage of GPU blocks");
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
      throw std::logic_error("LLVM: " + op_to_str(u.op) +
                             " is not a kernel instruction");
  }
}
