#include "cstyle.hpp"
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
    out << "float *" << param_name(i, info.num_globals);
  }
  out << ") {\n";
  indent_level = 1;
  for (size_t i = 0; i < info.num_globals; i++) {
    if (!used[i])
      emit("(void)" + param_name(i, info.num_globals) + ";");
  }

  for (auto &u : lin.iops) {
    switch (u->op) {
    case Op::DEFINE_GLOBAL:
      val_map[u->id] = param_name(std::get<int>(u->arg), info.num_globals);
      break;

    case Op::CONST:
      // INT constants are only loop bounds and are inlined there.
      if (u->dtype == Dtype::FLOAT) {
        std::string name = alloc_tmp();
        emit_float_const(name, std::get<float>(u->arg));
        val_map[u->id] = name;
      }
      break;

    case Op::LOOP: {
      std::string idx = "i" + std::to_string(u->id);
      val_map[u->id] = idx;
      emit("for (int " + idx + " = 0; " + idx + " < " +
           std::to_string(info.loop_bound) + "; " + idx + "++) {");
      indent_level++;
      break;
    }

    case Op::ENDLOOP:
      indent_level--;
      emit("}");
      break;

    case Op::LOAD: {
      std::string name = alloc_tmp();
      emit("float " + name + " = " + val_map.at(u->src[0]->id) + "[" +
           val_map.at(u->src[1]->id) + "];");
      val_map[u->id] = name;
      break;
    }

    case Op::STORE:
      emit(val_map.at(u->src[0]->id) + "[" + val_map.at(u->src[1]->id) +
           "] = " + val_map.at(u->src[2]->id) + ";");
      break;

    default: {
      const char *sym = u->op == Op::ADD   ? " + "
                        : u->op == Op::SUB ? " - "
                        : u->op == Op::MUL ? " * "
                                           : " / ";
      std::string name = alloc_tmp();
      emit("float " + name + " = " + val_map.at(u->src[0]->id) + sym +
           val_map.at(u->src[1]->id) + ";");
      val_map[u->id] = name;
      break;
    }
    }
  }

  indent_level = 0;
  emit("}");

  return out.str();
}
