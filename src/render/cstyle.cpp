#include "cstyle.hpp"
#include <climits>
#include <cstdio>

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
  reset();
  next_tmp = 0;

  std::vector<bool> used(info.num_globals, false);
  for (auto &u : lin.iops) {
    if (u->op == Op::LOAD || u->op == Op::STORE)
      used[std::get<int>(u->src[0]->arg)] = true;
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

  auto val = [&](const IOpPtr &u) { return val_map.at(u->id); };
  for (auto &u : lin.iops) {
    std::string id = std::to_string(u->id);
    switch (u->op) {
    case Op::DEFINE_GLOBAL:
      val_map[u->id] = param_name(info, std::get<int>(u->arg));
      break;

    case Op::CONST:
      if (u->dtype == Dtype::FLOAT) {
        std::string name = alloc_tmp();
        emit_float_const(name, std::get<float>(u->arg));
        val_map[u->id] = name;
      } else {
        val_map[u->id] = int_literal(std::get<int>(u->arg));
      }
      break;

    case Op::LOOP: {
      std::string idx = "i" + id;
      val_map[u->id] = idx;
      emit("for (int " + idx + " = " + std::to_string(std::get<int>(u->arg)) +
           "; " + idx + " < " + val(u->src[0]) + "; " + idx + "++) {");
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
      const char *sym = u->op == Op::IADD   ? " + "
                        : u->op == Op::IMUL ? " * "
                        : u->op == Op::IDIV ? " / "
                                            : " % ";
      std::string name = "idx" + id;
      emit("int " + name + " = " + val(u->src[0]) + sym + val(u->src[1]) +
           ";");
      val_map[u->id] = name;
      break;
    }

    case Op::LOAD: {
      std::string name = alloc_tmp();
      emit("float " + name + " = " + val(u->src[0]) + "[" + val(u->src[1]) +
           "];");
      val_map[u->id] = name;
      break;
    }

    case Op::STORE:
      emit(val(u->src[0]) + "[" + val(u->src[1]) + "] = " + val(u->src[2]) +
           ";");
      break;

    case Op::DEFINE_ACC: {
      std::string name = "acc" + id;
      emit("float " + name + " = " + val(u->src[0]) + ";");
      val_map[u->id] = name;
      break;
    }

    case Op::READ_ACC: {
      std::string name = alloc_tmp();
      emit("float " + name + " = " + val(u->src[0]) + ";");
      val_map[u->id] = name;
      break;
    }

    case Op::WRITE_ACC:
      emit(val(u->src[0]) + " = " + val(u->src[1]) + ";");
      break;

    case Op::MINIMUM:
    case Op::MAXIMUM: {
      // A NaN lhs wins, a NaN rhs fails the compare and wins, ties pick rhs.
      std::string a = val(u->src[0]), b = val(u->src[1]);
      std::string name = alloc_tmp();
      emit("float " + name + " = (" + a +
           (u->op == Op::MINIMUM ? " < " : " > ") + b + " || " + a +
           " != " + a + ") ? " + a + " : " + b + ";");
      val_map[u->id] = name;
      break;
    }

    default: {
      const char *sym = u->op == Op::ADD   ? " + "
                        : u->op == Op::SUB ? " - "
                        : u->op == Op::MUL ? " * "
                                           : " / ";
      std::string name = alloc_tmp();
      std::string expr = val(u->src[0]) + sym + val(u->src[1]);
      // Volatile forces float32 rounding even if a later accumulator update
      // lets the compiler see through several IR snapshots and contract FMA.
      if (u->op == Op::MUL) {
        emit("volatile float " + name + "_r = " + expr + ";");
        emit("float " + name + " = " + name + "_r;");
      } else {
        emit("float " + name + " = " + expr + ";");
      }
      val_map[u->id] = name;
      break;
    }
    }
  }

  indent_level = 0;
  emit("}");

  return out.str();
}
