#include "llvm.hpp"
#include <cstdio>

// LLVM IR format helper
// https://llvm.org/docs/LangRef.html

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
    return float_constant(std::get<float>(u.arg));
  return val_map.at(u.id);
}

void CodegenLLVM::emit_label(const std::string &label) {
  out << label << ":\n";
}

std::string CodegenLLVM::generate(const Linearizer &lin, const std::string &kernel_name) {
  KernelInfo info = validate_kernel(lin, kernel_name);
  reset();

  out << "define void @" << kernel_name << "(";
  for (size_t i = 0; i < info.num_globals; i++) {
    if (i > 0) out << ", ";
    out << "ptr %" << param_name(i, info.num_globals);
  }
  out << ") {\n";
  emit_label("entry");
  indent_level = 1;

  std::string loop = info.loop ? std::to_string(info.loop->id) : "";

  for (auto &u : lin.iops) {
    std::string id = std::to_string(u->id);
    std::string res = "%v" + id;

    switch (u->op) {
      case Op::DEFINE_GLOBAL:
        val_map[u->id] = "%" + param_name(std::get<int>(u->arg), info.num_globals);
        break;

      case Op::CONST:
        break;

      case Op::LOOP: {
        std::string i = "%i" + loop;
        emit("br label %loop" + loop);
        emit_label("loop" + loop);
        emit(i + " = phi i64 [ 0, %entry ], [ " + i + ".next, %body" + loop + " ]");
        emit("%c" + loop + " = icmp slt i64 " + i + ", " + std::to_string(info.loop_bound));
        emit("br i1 %c" + loop + ", label %body" + loop + ", label %exit" + loop);
        emit_label("body" + loop);
        val_map[u->id] = i;
        break;
      }

      case Op::ENDLOOP:
        emit("%i" + loop + ".next = add nuw nsw i64 %i" + loop + ", 1");
        emit("br label %loop" + loop);
        emit_label("exit" + loop);
        break;

      case Op::LOAD:
      case Op::STORE: {
        std::string ptr = "%p" + id;
        emit(ptr + " = getelementptr inbounds float, ptr " + val_map.at(u->src[0]->id) +
             ", i64 " + val_map.at(u->src[1]->id));
        if (u->op == Op::LOAD) {
          emit(res + " = load float, ptr " + ptr + ", align 4");
          val_map[u->id] = res;
        } else {
          emit("store float " + get_val(*u->src[2]) + ", ptr " + ptr + ", align 4");
        }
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
