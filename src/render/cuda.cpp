#include "cuda.hpp"
#include <climits>
#include <cstdio>
#include <stdexcept>

std::string CodegenCUDA::generate(const Linearizer &lin,
                                  const std::string &kernel_name) {
  KernelInfo info = validate_stages(lin, kernel_name);
  reset();

  auto int_literal = [](int value) {
    return value == INT_MIN ? std::string("(-2147483647 - 1)")
                            : std::to_string(value);
  };
  auto val = [&](const IOpPtr &u) { return val_map.at(u->id); };
  auto constant = [&](const IOpPtr &u) {
    if (u->dtype == Dtype::FLOAT) {
      char bits[16];
      std::snprintf(bits, sizeof(bits), "0x%08xu", float_bits(std::get<float>(u->arg)));
      std::string name = "v" + std::to_string(u->id);
      emit("float " + name + " = __uint_as_float(" + bits + ");");
      val_map[u->id] = name;
    } else {
      val_map[u->id] = int_literal(std::get<int>(u->arg));
    }
  };

  for (size_t stage_index = 0; stage_index < lin.stage_specs.size(); stage_index++) {
    const auto &stage = lin.stage_specs[stage_index];
    val_map.clear();
    out << "extern \"C\" __global__ void "
        << cuda_stage_name(kernel_name, stage_index) << "(";
    for (size_t i = 0; i < info.num_globals; i++) {
      if (i)
        out << ", ";
      out << "float *" << param_name(info, i);
    }
    out << ") {\n";
    indent_level = 1;
    emit("unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;");
    emit("if (tid >= " + std::to_string(stage.output_numel) + "ull) return;");
    for (auto &u : lin.iops) {
      if (u->op == Op::DEFINE_GLOBAL)
        val_map[u->id] = param_name(info, std::get<int>(u->arg));
    }
    for (auto &u : stage.external_dependencies) {
      if (u->op == Op::CONST)
        constant(u);
    }

    for (size_t pos = stage.instruction_begin; pos < stage.instruction_end; pos++) {
      const auto &u = lin.iops[pos];
      std::string id = std::to_string(u->id);
      std::string name = "v" + id;
      switch (u->op) {
      case Op::CONST:
        constant(u);
        break;
      case Op::LOOP: {
        std::string index = "i" + id;
        val_map[u->id] = index;
        if (u == stage.outer_loop) {
          emit("int " + index + " = (int)tid;");
        } else {
          emit("for (int " + index + " = " + int_literal(std::get<int>(u->arg)) +
               "; " + index + " < " + val(u->src[0]) + "; " + index + "++) {");
          indent_level++;
        }
        break;
      }
      case Op::ENDLOOP:
        if (pos + 1 != stage.instruction_end) {
          indent_level--;
          emit("}");
        }
        break;
      case Op::IADD:
      case Op::IMUL:
      case Op::IDIV:
      case Op::IREM: {
        const char *symbol = u->op == Op::IADD ? " + "
                             : u->op == Op::IMUL ? " * "
                             : u->op == Op::IDIV ? " / " : " % ";
        emit("int " + name + " = " + val(u->src[0]) + symbol + val(u->src[1]) + ";");
        val_map[u->id] = name;
        break;
      }
      case Op::LOAD:
        emit("float " + name + " = " + val(u->src[0]) + "[" + val(u->src[1]) + "];");
        val_map[u->id] = name;
        break;
      case Op::STORE:
        emit(val(u->src[0]) + "[" + val(u->src[1]) + "] = " + val(u->src[2]) + ";");
        break;
      case Op::DEFINE_ACC:
      case Op::READ_ACC:
        emit("float " + name + " = " + val(u->src[0]) + ";");
        val_map[u->id] = name;
        break;
      case Op::WRITE_ACC:
        emit(val(u->src[0]) + " = " + val(u->src[1]) + ";");
        break;
      case Op::MINIMUM:
      case Op::MAXIMUM: {
        std::string a = val(u->src[0]), b = val(u->src[1]);
        emit("float " + name + " = (" + a +
             (u->op == Op::MINIMUM ? " < " : " > ") + b + " || " + a +
             " != " + a + ") ? " + a + " : " + b + ";");
        val_map[u->id] = name;
        break;
      }
      case Op::ADD:
      case Op::SUB:
      case Op::MUL:
      case Op::DIV: {
        const char *intrinsic = u->op == Op::ADD ? "__fadd_rn"
                                : u->op == Op::SUB ? "__fsub_rn"
                                : u->op == Op::MUL ? "__fmul_rn" : "__fdiv_rn";
        emit("float " + name + " = " + intrinsic + "(" + val(u->src[0]) + ", " +
             val(u->src[1]) + ");");
        val_map[u->id] = name;
        break;
      }
      default:
        throw std::runtime_error("CUDA: unsupported stage instruction");
      }
    }
    indent_level = 0;
    emit("}");
  }
  return out.str();
}
