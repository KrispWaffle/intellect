#include "asm.hpp"
#include <cassert>
#include <cstdio>
#include <stdexcept>

// Helper: convert uint32 to hex string
static std::string to_hex(uint32_t val) {
  char buf[16];
  snprintf(buf, sizeof(buf), "%08x", val);
  return std::string(buf);
}

void CodegenX86::emit(const std::string &instr) {
  out << "    " << instr << "\n";
}

void CodegenX86::emit_label(const std::string &label) {
  out << label << ":\n";
}

std::string CodegenX86::alloc_xmm() {
  if (next_xmm > 15) {
    next_xmm = 0;
  }
  return "%xmm" + std::to_string(next_xmm++);
}

std::string CodegenX86::get_reg(int iop_id) {
  auto it = val_map.find(iop_id);
  if (it != val_map.end())
    return it->second;
  return "%xmm0";
}

std::string CodegenX86::generate(const Linearizer &lin, const std::string &kernel_name) {
  out.str("");
  out.clear();
  val_map.clear();
  next_xmm = 0;
  label_counter = 0;
  loop_stack.clear();

  out << "kernel:\n";
  emit("pushq %rbp");
  emit("movq %rsp, %rbp");
  emit("pushq %rbx");
  emit("pushq %r12");
  emit("pushq %r13");
  out << "\n";

  for (auto &u : lin.iops) {
    out << "    # %" << u->id << " = " << static_cast<int>(u->op) << "\n";

    switch (u->op) {

    case Op::DEFINE_GLOBAL: {
      int buf_idx = std::get<int>(u->arg);
      if (buf_idx < (int)param_regs.size()) {
        val_map[u->id] = param_regs[buf_idx];
      } else {
        int stack_off = 16 + (buf_idx - 6) * 8;
        std::string tmp = "%r13";
        emit("movq " + std::to_string(stack_off) + "(%rbp), " + tmp);
        val_map[u->id] = tmp;
      }
      break;
    }

    case Op::CONST: {
      // Check if int or float
      if (std::holds_alternative<int>(u->arg)) {
        val_map[u->id] = "$" + std::to_string(std::get<int>(u->arg));
      } else {
        float val = std::get<float>(u->arg);
        std::string xmm = alloc_xmm();
        if (val == 0.0f) {
          emit("xorps " + xmm + ", " + xmm);
        } else {
          union {
            float f;
            uint32_t i;
          } conv;
          conv.f = val;
          emit("movl $0x" + to_hex(conv.i) + ", %eax");
          emit("movd %eax, " + xmm);
        }
        val_map[u->id] = xmm;
      }
      break;
    }

    case Op::LOOP: {
      LoopInfo info;
      info.start_label = ".L_loop_start_" + std::to_string(label_counter);
      info.end_label = ".L_loop_end_" + std::to_string(label_counter);
      info.counter_reg = "%r12";
      label_counter++;

      int bound = 1;
      if (!u->src.empty()) {
        if (std::holds_alternative<int>(u->src[0]->arg))
          bound = std::get<int>(u->src[0]->arg);
        else if (std::holds_alternative<float>(u->src[0]->arg))
          bound = (int)std::get<float>(u->src[0]->arg);
      }

      emit("xorq " + info.counter_reg + ", " + info.counter_reg);
      emit_label(info.start_label);
      emit("cmpq $" + std::to_string(bound) + ", " + info.counter_reg);
      emit("jge " + info.end_label);

      loop_stack.push_back(info);
      val_map[u->id] = info.counter_reg;
      break;
    }

    case Op::ENDLOOP: {
      if (loop_stack.empty())
        break;
      auto &info = loop_stack.back();
      emit("incq " + info.counter_reg);
      emit("jmp " + info.start_label);
      emit_label(info.end_label);
      loop_stack.pop_back();
      break;
    }

    case Op::LOAD: {
      assert(u->src.size() >= 2);
      std::string buf_reg = get_reg(u->src[0]->id);
      std::string idx_reg = get_reg(u->src[1]->id);
      std::string xmm = alloc_xmm();
      emit("movss (" + buf_reg + ", " + idx_reg + ", 4), " + xmm);
      val_map[u->id] = xmm;
      break;
    }

    case Op::STORE: {
      assert(u->src.size() >= 3);
      std::string buf_reg = get_reg(u->src[0]->id);
      std::string idx_reg = get_reg(u->src[1]->id);
      std::string val_reg = get_reg(u->src[2]->id);
      emit("movss " + val_reg + ", (" + buf_reg + ", " + idx_reg + ", 4)");
      break;
    }

    case Op::ADD: {
      assert(u->src.size() == 2);
      std::string lhs = get_reg(u->src[0]->id);
      std::string rhs = get_reg(u->src[1]->id);
      std::string dst = alloc_xmm();
      emit("movss " + lhs + ", " + dst);
      emit("addss " + rhs + ", " + dst);
      val_map[u->id] = dst;
      break;
    }

    case Op::SUB: {
      assert(u->src.size() == 2);
      std::string lhs = get_reg(u->src[0]->id);
      std::string rhs = get_reg(u->src[1]->id);
      std::string dst = alloc_xmm();
      emit("movss " + lhs + ", " + dst);
      emit("subss " + rhs + ", " + dst);
      val_map[u->id] = dst;
      break;
    }

    case Op::MUL: {
      assert(u->src.size() == 2);
      std::string lhs = get_reg(u->src[0]->id);
      std::string rhs = get_reg(u->src[1]->id);
      std::string dst = alloc_xmm();
      emit("movss " + lhs + ", " + dst);
      emit("mulss " + rhs + ", " + dst);
      val_map[u->id] = dst;
      break;
    }

    case Op::DIV: {
      assert(u->src.size() == 2);
      std::string lhs = get_reg(u->src[0]->id);
      std::string rhs = get_reg(u->src[1]->id);
      std::string dst = alloc_xmm();
      emit("movss " + lhs + ", " + dst);
      emit("divss " + rhs + ", " + dst);
      val_map[u->id] = dst;
      break;
    }

    default:
      break;
    }
  }

  out << "\n";
  emit("popq %r13");
  emit("popq %r12");
  emit("popq %rbx");
  emit("popq %rbp");
  emit("ret");

  return out.str();
}
