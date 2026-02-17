#include "codegen_c.hpp"
#include <cassert>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

std::string CodegenC::dtype_to_c(Dtype dt) {
  switch (dt) {
  case Dtype::FLOAT:
    return "float";
  default:
    return "float";
  }
}

std::string CodegenC::float_literal(float val) {
  std::ostringstream fs;
  if (val == 0.0f) {
    return "0.0f";
  }
  if (val == static_cast<float>(static_cast<int>(val)) &&
      std::abs(val) < 1e7f) {
    fs << static_cast<int>(val) << ".0f";
  } else {
    fs << std::setprecision(8) << val << "f";
  }
  return fs.str();
}

std::string CodegenC::alloc_tmp() {
  return "tmp" + std::to_string(next_tmp++);
}

std::string CodegenC::get_var(int iop_id) {
  auto it = var_map.find(iop_id);
  if (it != var_map.end())
    return it->second;
  return "/* unknown */";
}

void CodegenC::emit_line(const std::string &line) {
  std::string pad(indent_level * 2, ' ');
  out << pad << line << "\n";
}

void CodegenC::emit_blank() { out << "\n"; }

std::string CodegenC::generate(const Linearizer &lin,
                               const std::string &kernel_name) {
  out.str("");
  out.clear();
  var_map.clear();
  next_tmp = 0;
  indent_level = 0;

  // First pass: count how many DEFINE_GLOBAL ops there are to build
  // the function signature
  int num_globals = 0;
  for (auto &u : lin.iops) {
    if (u->op == Op::DEFINE_GLOBAL)
      num_globals++;
  }

  out << "#include <stddef.h>\n";
  out << "\n";

  out << "void " << kernel_name << "(";
  for (int i = 0; i < num_globals; i++) {
    if (i > 0)
      out << ", ";
    out << "float* buf" << i;
  }
  out << ") {\n";
  indent_level = 1;

  for (auto &u : lin.iops) {
    switch (u->op) {

    case Op::DEFINE_GLOBAL: {
      int buf_idx = std::get<int>(u->arg);
      std::string var_name = "buf" + std::to_string(buf_idx);
      var_map[u->id] = var_name;
      emit_line("// " + var_name + " = arg " + std::to_string(buf_idx));
      break;
    }

    case Op::CONST: {
      std::string name = alloc_tmp();
      if (std::holds_alternative<int>(u->arg)) {
        int val = std::get<int>(u->arg);
        emit_line("int " + name + " = " + std::to_string(val) + ";");
      } else {
        float val = std::get<float>(u->arg);
        emit_line("float " + name + " = " + float_literal(val) + ";");
      }
      var_map[u->id] = name;
      break;
    }

    case Op::LOOP: {
      int bound = 1;
      if (!u->src.empty()) {
        if (std::holds_alternative<int>(u->src[0]->arg))
          bound = std::get<int>(u->src[0]->arg);
        else if (std::holds_alternative<float>(u->src[0]->arg))
          bound = (int)std::get<float>(u->src[0]->arg);
      }

      std::string idx = "i" + std::to_string(u->id);
      var_map[u->id] = idx;
      emit_line("for (int " + idx + " = 0; " + idx + " < " +
                std::to_string(bound) + "; " + idx + "++) {");
      indent_level++;
      break;
    }

    case Op::ENDLOOP: {
      indent_level--;
      emit_line("}");
      break;
    }

    case Op::LOAD: {
      assert(u->src.size() >= 2);
      std::string buf = get_var(u->src[0]->id);
      std::string idx = get_var(u->src[1]->id);
      std::string name = alloc_tmp();
      emit_line("float " + name + " = " + buf + "[" + idx + "];");
      var_map[u->id] = name;
      break;
    }

    case Op::STORE: {
      assert(u->src.size() >= 3);
      std::string buf = get_var(u->src[0]->id);
      std::string idx = get_var(u->src[1]->id);
      std::string val = get_var(u->src[2]->id);
      emit_line(buf + "[" + idx + "] = " + val + ";");
      break;
    }

    case Op::ADD: {
      assert(u->src.size() == 2);
      std::string lhs = get_var(u->src[0]->id);
      std::string rhs = get_var(u->src[1]->id);
      std::string name = alloc_tmp();
      emit_line("float " + name + " = " + lhs + " + " + rhs + ";");
      var_map[u->id] = name;
      break;
    }

    case Op::SUB: {
      assert(u->src.size() == 2);
      std::string lhs = get_var(u->src[0]->id);
      std::string rhs = get_var(u->src[1]->id);
      std::string name = alloc_tmp();
      emit_line("float " + name + " = " + lhs + " - " + rhs + ";");
      var_map[u->id] = name;
      break;
    }

    case Op::MUL: {
      assert(u->src.size() == 2);
      std::string lhs = get_var(u->src[0]->id);
      std::string rhs = get_var(u->src[1]->id);
      std::string name = alloc_tmp();
      emit_line("float " + name + " = " + lhs + " * " + rhs + ";");
      var_map[u->id] = name;
      break;
    }

    case Op::DIV: {
      assert(u->src.size() == 2);
      std::string lhs = get_var(u->src[0]->id);
      std::string rhs = get_var(u->src[1]->id);
      std::string name = alloc_tmp();
      emit_line("float " + name + " = " + lhs + " / " + rhs + ";");
      var_map[u->id] = name;
      break;
    }

    default:
      emit_line("// unhandled op " + std::to_string(static_cast<int>(u->op)));
      break;
    }
  }

  indent_level = 0;
  emit_line("}");

  return out.str();
}
