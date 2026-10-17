#include "asm.hpp"
#include <cstdio>
#include <stdexcept>

// Keeps every rbp displacement and frame size inside a signed 32-bit field.
static constexpr long long max_frame = 0x7fff0000;
static constexpr long long page_size = 4096;

static std::string hex32(uint32_t val) {
  char buf[16];
  snprintf(buf, sizeof(buf), "0x%08x", val);
  return std::string(buf);
}

static std::string slot(long long off) {
  return std::to_string(off) + "(%rbp)";
}

static bool known_abi(X86ABI abi) {
  return abi == X86ABI::SystemV || abi == X86ABI::Windows;
}

CodegenX86::CodegenX86(X86ABI abi) : abi(abi) {
  if (!known_abi(abi))
    throw std::runtime_error("codegen: unsupported x86 ABI value " +
                             std::to_string(static_cast<int>(abi)));
}

void CodegenX86::emit(const std::string &instr) {
  out << "    " << instr << "\n";
}

void CodegenX86::emit_label(const std::string &label) {
  out << label << ":\n";
}

// Loads the buffer pointer and loop index; returns the element operand.
std::string CodegenX86::element(const IOp &buffer) {
  emit("movq " + slot(buffer_slots[std::get<int>(buffer.arg)]) + ", %rax");
  emit("movq " + slot(counter_slot) + ", %rcx");
  return "(%rax,%rcx,4)";
}

std::string CodegenX86::generate(const Linearizer &lin, const std::string &kernel_name) {
  KernelInfo info = validate_kernel(lin, kernel_name);
  if (!known_abi(abi))
    throw std::runtime_error("codegen: unsupported x86 ABI value " +
                             std::to_string(static_cast<int>(abi)));
  reset();
  slots.clear();
  buffer_slots.clear();
  counter_slot = 0;

  const bool win = abi == X86ABI::Windows;
  static const std::vector<std::string> sysv_regs = {"%rdi", "%rsi", "%rdx",
                                                     "%rcx", "%r8",  "%r9"};
  static const std::vector<std::string> win_regs = {"%rcx", "%rdx", "%r8",
                                                    "%r9"};
  const auto &arg_regs = win ? win_regs : sysv_regs;

  if (info.num_globals > static_cast<size_t>((max_frame - 16) / 8))
    throw std::runtime_error("codegen: " + std::to_string(info.num_globals) +
                             " buffers exceed the x86 stack frame limit");

  // Frame layout below rbp. Windows register arguments go to the caller's
  // home space, so there every pointer sits at 16+8*i(%rbp).
  long long frame = 0;
  for (size_t i = 0; i < info.num_globals; i++) {
    long long arg = static_cast<long long>(i);
    if (win) {
      buffer_slots.push_back(16 + 8 * arg);
    } else if (i < sysv_regs.size()) {
      frame += 8;
      buffer_slots.push_back(-frame);
    } else {
      // Above the saved rbp and the return address.
      buffer_slots.push_back(16 + 8 * (arg - 6));
    }
  }
  if (info.loop) {
    frame += 8;
    counter_slot = -frame;
  }
  for (auto &u : lin.iops) {
    if (u->op == Op::LOAD || u->op == Op::ADD || u->op == Op::SUB ||
        u->op == Op::MUL || u->op == Op::DIV ||
        (u->op == Op::CONST && u->dtype == Dtype::FLOAT)) {
      frame += 4;
      if (frame > max_frame)
        throw std::runtime_error(
            "codegen: kernel needs more than " + std::to_string(max_frame) +
            " bytes of x86 stack slots");
      slots[u->id] = -frame;
    }
  }
  frame = (frame + 15) & ~15LL;

  emit(".text");
  emit(".globl " + kernel_name);
  if (win)
    emit(".def " + kernel_name + "; .scl 2; .type 32; .endef");
  emit(".p2align 4");
  emit_label(kernel_name);
  if (win)
    emit(".seh_proc " + kernel_name);
  emit("pushq %rbp");
  if (win)
    emit(".seh_pushreg %rbp");
  emit("movq %rsp, %rbp");
  if (win)
    emit(".seh_setframe %rbp, 0");
  // Touch each new stack page in order so guard-page stack growth works.
  for (long long p = page_size; p < frame; p += page_size)
    emit("testq %rax, -" + std::to_string(p) + "(%rsp)");
  if (frame > 0) {
    emit("subq $" + std::to_string(frame) + ", %rsp");
    if (win)
      emit(".seh_stackalloc " + std::to_string(frame));
  }
  if (win)
    emit(".seh_endprologue");
  for (size_t i = 0; i < info.num_globals && i < arg_regs.size(); i++)
    emit("movq " + arg_regs[i] + ", " + slot(buffer_slots[i]));

  std::string start = ".L" + kernel_name + "_loop";
  std::string end = ".L" + kernel_name + "_done";

  for (auto &u : lin.iops) {
    switch (u->op) {
    case Op::DEFINE_GLOBAL:
      break;

    case Op::CONST:
      if (u->dtype == Dtype::FLOAT)
        emit("movl $" + hex32(float_bits(std::get<float>(u->arg))) + ", " +
             slot(slots.at(u->id)));
      break;

    case Op::LOOP:
      emit("movq $0, " + slot(counter_slot));
      emit_label(start);
      emit("cmpq $" + std::to_string(info.loop_bound) + ", " +
           slot(counter_slot));
      emit("jge " + end);
      break;

    case Op::ENDLOOP:
      emit("addq $1, " + slot(counter_slot));
      emit("jmp " + start);
      emit_label(end);
      break;

    case Op::LOAD: {
      std::string elem = element(*u->src[0]);
      emit("movl " + elem + ", %edx");
      emit("movl %edx, " + slot(slots.at(u->id)));
      break;
    }

    case Op::STORE: {
      std::string elem = element(*u->src[0]);
      emit("movl " + slot(slots.at(u->src[2]->id)) + ", %edx");
      emit("movl %edx, " + elem);
      break;
    }

    default: {
      const char *inst = u->op == Op::ADD   ? "addss "
                         : u->op == Op::SUB ? "subss "
                         : u->op == Op::MUL ? "mulss "
                                            : "divss ";
      emit("movss " + slot(slots.at(u->src[0]->id)) + ", %xmm0");
      emit(inst + slot(slots.at(u->src[1]->id)) + ", %xmm0");
      emit("movss %xmm0, " + slot(slots.at(u->id)));
      break;
    }
    }
  }

  if (frame > 0)
    emit("addq $" + std::to_string(frame) + ", %rsp");
  emit("popq %rbp");
  emit("ret");
  if (win)
    emit(".seh_endproc");

  return out.str();
}
