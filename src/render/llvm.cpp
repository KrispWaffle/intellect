#include "llvm.hpp"
#include <cstdio>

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

  std::string block = "entry"; // the block being emitted into
  std::vector<std::string> loops; // ids of the open LOOPs

  for (auto &u : lin.iops) {
    std::string id = std::to_string(u->id);
    std::string res = "%v" + id;

    switch (u->op) {
      case Op::DEFINE_GLOBAL:
        val_map[u->id] = "%" + param_name(info, std::get<int>(u->arg));
        break;

      case Op::CONST:
        break;

      case Op::LOOP: {
        std::string i = "%i" + id;
        emit("br label %loop" + id);
        emit_label("loop" + id);
        emit(i + " = phi i64 [ " + std::to_string(std::get<int>(u->arg)) +
             ", %" + block + " ], [ " + i + ".next, %latch" + id + " ]");
        emit("%c" + id + " = icmp slt i64 " + i + ", " + get_val(*u->src[0]));
        emit("br i1 %c" + id + ", label %body" + id + ", label %exit" + id);
        emit_label("body" + id);
        block = "body" + id;
        loops.push_back(id);
        val_map[u->id] = i;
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
        const char *inst = u->op == Op::IADD   ? "add nuw nsw"
                           : u->op == Op::IMUL ? "mul nuw nsw"
                           : u->op == Op::IDIV ? "udiv"
                                               : "urem";
        emit(res + " = " + inst + " i64 " + get_val(*u->src[0]) + ", " +
             get_val(*u->src[1]));
        val_map[u->id] = res;
        break;
      }

      case Op::LOAD:
      case Op::STORE: {
        std::string ptr = "%p" + id;
        emit(ptr + " = getelementptr inbounds float, ptr " + val_map.at(u->src[0]->id) +
             ", i64 " + get_val(*u->src[1]));
        if (u->op == Op::LOAD) {
          emit(res + " = load float, ptr " + ptr + ", align 4");
          val_map[u->id] = res;
        } else {
          emit("store float " + get_val(*u->src[2]) + ", ptr " + ptr + ", align 4");
        }
        break;
      }

      case Op::DEFINE_ACC:
        val_map[u->id] = "%acc" + id;
        emit("store float " + get_val(*u->src[0]) + ", ptr %acc" + id + ", align 4");
        break;

      case Op::READ_ACC:
        emit(res + " = load float, ptr " + val_map.at(u->src[0]->id) + ", align 4");
        val_map[u->id] = res;
        break;

      case Op::WRITE_ACC:
        emit("store float " + get_val(*u->src[1]) + ", ptr " +
             val_map.at(u->src[0]->id) + ", align 4");
        break;

      case Op::MINIMUM:
      case Op::MAXIMUM: {
        // A NaN lhs wins, a NaN rhs fails the compare and wins, ties pick rhs.
        std::string a = get_val(*u->src[0]), b = get_val(*u->src[1]);
        emit(res + ".lt = fcmp " + (u->op == Op::MINIMUM ? "olt" : "ogt") +
             " float " + a + ", " + b);
        emit(res + ".nan = fcmp uno float " + a + ", " + a);
        emit(res + ".pick = or i1 " + res + ".lt, " + res + ".nan");
        emit(res + " = select i1 " + res + ".pick, float " + a + ", float " + b);
        val_map[u->id] = res;
        break;
      }

      default: {
        const char *inst = u->op == Op::ADD   ? "fadd"
                           : u->op == Op::SUB ? "fsub"
                           : u->op == Op::MUL ? "fmul"
                                              : "fdiv";
        emit(res + " = " + inst + " float " + get_val(*u->src[0]) + ", " +
             get_val(*u->src[1]));
        val_map[u->id] = res;
        break;
      }
    }
  }

  emit("ret void");
  out << "}\n";

  return out.str();
}
