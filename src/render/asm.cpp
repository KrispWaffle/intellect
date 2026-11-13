#include "render/asm.hpp"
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

// Immediate for an INT CONST, otherwise the value's 8-byte slot.
std::string CodegenX86::int_operand(const IOp &u) {
  if (u.op == Op::CONST)
    return "$" + std::to_string(std::get<int>(u.arg));
  return slot(slots.at(u.id));
}

// Loads the buffer pointer and index; returns the element operand.
std::string CodegenX86::element(const IOp &buffer, const IOp &index) {
  emit("movq " + slot(buffer_slots[std::get<int>(buffer.arg)]) + ", %rax");
  emit("movq " + int_operand(index) + ", %rcx");
  return "(%rax,%rcx,4)";
}

static bool is_int_slot(const IOp &u) {
  return u.op == Op::LOOP || u.op == Op::IADD || u.op == Op::IMUL ||
         u.op == Op::IDIV || u.op == Op::IREM || u.op == Op::INDEX;
}

static bool is_float_slot(const IOp &u) {
  switch (u.op) {
  case Op::CONST:
    return u.dtype == Dtype::FLOAT;
  case Op::LOAD:
  case Op::ADD:
  case Op::SUB:
  case Op::MUL:
  case Op::DIV:
  case Op::MINIMUM:
  case Op::MAXIMUM:
  case Op::CMPLT:
  case Op::CMPEQ:
  case Op::WHERE:
  case Op::SQRT:
  case Op::ABS:
  case Op::DEFINE_ACC:
  case Op::READ_ACC:
  case Op::ITOF:
  case Op::RAND:
    return true;
  default:
    return false;
  }
}

std::string CodegenX86::generate(const Linearizer &lin, const std::string &kernel_name) {
  KernelInfo info = validate_kernel(lin, kernel_name);
  if (!known_abi(abi))
    throw std::runtime_error("codegen: unsupported x86 ABI value " +
                             std::to_string(static_cast<int>(abi)));
  reset();
  slots.clear();
  buffer_slots.clear();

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
  // 8-byte integer slots first so they stay aligned, then 4-byte floats.
  auto add_slot = [&](const IOp &u, long long size) {
    frame += size;
    if (frame > max_frame)
      throw std::runtime_error("codegen: kernel needs more than " +
                               std::to_string(max_frame) +
                               " bytes of x86 stack slots");
    slots[u.id] = -frame;
  };
  for (auto &u : lin.iops)
    if (is_int_slot(*u))
      add_slot(*u, 8);
  for (auto &u : lin.iops)
    if (is_float_slot(*u))
      add_slot(*u, 4);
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
  // Home arguments before using rcx to probe. A loop keeps Windows' unwind
  // prologue offsets within their 8-bit encoding even for very large frames.
  for (size_t i = 0; i < info.num_globals && i < arg_regs.size(); i++)
    emit("movq " + arg_regs[i] + ", " + slot(buffer_slots[i]));
  if (frame > page_size) {
    emit("movq %rsp, %rax");
    emit("movq $" + std::to_string((frame - 1) / page_size) + ", %rcx");
    emit_label(".L" + kernel_name + "_probe");
    emit("subq $4096, %rax");
    emit("testq %rax, (%rax)");
    emit("decq %rcx");
    emit("jne .L" + kernel_name + "_probe");
  }
  if (frame > 0) {
    emit("subq $" + std::to_string(frame) + ", %rsp");
    if (win)
      emit(".seh_stackalloc " + std::to_string(frame));
  }
  if (win)
    emit(".seh_endprologue");

  // Labels carry the kernel name and the IOp id, so they are unique within
  // and across kernels assembled together.
  auto label = [&](const char *what, int id) {
    return ".L" + kernel_name + "_" + what + std::to_string(id);
  };
  auto copy = [&](const std::string &from, const std::string &to) {
    emit("movl " + from + ", %edx");
    emit("movl %edx, " + to);
  };
  std::vector<int> loops; // ids of the open LOOPs

  for (auto &u : lin.iops) {
    switch (u->op) {
    case Op::DEFINE_GLOBAL:
      break;

    case Op::CONST:
      if (u->dtype == Dtype::FLOAT)
        emit("movl $" + hex32(float_bits(std::get<float>(u->arg))) + ", " +
             slot(slots.at(u->id)));
      break;

    case Op::LOOP: {
      std::string counter = slot(slots.at(u->id));
      emit("movq $" + std::to_string(std::get<int>(u->arg)) + ", " + counter);
      emit_label(label("loop", u->id));
      emit("cmpq " + int_operand(*u->src[0]) + ", " + counter);
      emit("jge " + label("done", u->id));
      loops.push_back(u->id);
      break;
    }

    case Op::ENDLOOP: {
      int loop = loops.back();
      loops.pop_back();
      emit("addq $1, " + slot(slots.at(loop)));
      emit("jmp " + label("loop", loop));
      emit_label(label("done", loop));
      break;
    }

    case Op::IADD:
    case Op::IMUL:
      emit("movq " + int_operand(*u->src[0]) + ", %rax");
      emit((u->op == Op::IADD ? "addq " : "imulq ") + int_operand(*u->src[1]) +
           ", %rax");
      emit("movq %rax, " + slot(slots.at(u->id)));
      break;

    case Op::IDIV:
    case Op::IREM:
      // Operands are nonnegative, so the unsigned divide matches C.
      emit("movq " + int_operand(*u->src[0]) + ", %rax");
      emit("movq " + int_operand(*u->src[1]) + ", %rcx");
      emit("xorl %edx, %edx");
      emit("divq %rcx");
      emit(std::string("movq ") + (u->op == Op::IDIV ? "%rax" : "%rdx") + ", " +
           slot(slots.at(u->id)));
      break;

    case Op::INDEX: {
      if (u->src.size() == 2) {
        emit("movq " + int_operand(*u->src[0]) + ", %rax");
        emit("subq " + int_operand(*u->src[1]) + ", %rax");
        emit("xorl %edx, %edx");
        emit("cmpq $" + std::to_string(std::get<int>(u->arg)) + ", %rax");
        emit("cmovbq %rax, %rdx");
        emit("movq %rdx, " + slot(slots.at(u->id)));
        break;
      }
      // ucomiss sets CF for less-than and for NaN, so both branches skip the
      // truncation and leave 0 for any value outside [0, bound).
      std::string zero = label("index", u->id);
      emit("movss " + slot(slots.at(u->src[0]->id)) + ", %xmm0");
      emit("xorl %eax, %eax");
      emit("xorps %xmm1, %xmm1");
      emit("ucomiss %xmm1, %xmm0");
      emit("jb " + zero);
      emit("movl $" + hex32(float_bits(static_cast<float>(std::get<int>(u->arg)))) +
           ", %edx");
      emit("movd %edx, %xmm1");
      emit("ucomiss %xmm1, %xmm0");
      emit("jae " + zero);
      emit("cvttss2si %xmm0, %eax");
      emit_label(zero);
      emit("movq %rax, " + slot(slots.at(u->id)));
      break;
    }

    case Op::ITOF:
      emit("movq " + int_operand(*u->src[0]) + ", %rax");
      emit("cvtsi2ssq %rax, %xmm0");
      emit("movss %xmm0, " + slot(slots.at(u->id)));
      break;

    case Op::LOAD: {
      std::string elem = element(*u->src[0], *u->src[1]);
      emit("movl " + elem + ", %edx");
      emit("movl %edx, " + slot(slots.at(u->id)));
      break;
    }

    case Op::STORE: {
      if (u->src.size() != 3)
        throw std::invalid_argument("x86: a masked STORE belongs to a CUDA stage with padded axes");
      std::string elem = element(*u->src[0], *u->src[1]);
      emit("movl " + slot(slots.at(u->src[2]->id)) + ", %edx");
      emit("movl %edx, " + elem);
      break;
    }

    case Op::DEFINE_ACC:
    case Op::WRITE_ACC:
      copy(slot(slots.at(u->src.back()->id)),
           slot(slots.at(u->op == Op::DEFINE_ACC ? u->id : u->src[0]->id)));
      break;

    case Op::READ_ACC:
      copy(slot(slots.at(u->src[0]->id)), slot(slots.at(u->id)));
      break;

    case Op::MINIMUM:
    case Op::MAXIMUM: {
      // minss/maxss return the source operand for a NaN or a tie, which is
      // the rhs rule; only a NaN lhs needs the branch.
      std::string keep = label("nan", u->id);
      emit("movss " + slot(slots.at(u->src[0]->id)) + ", %xmm0");
      emit("ucomiss %xmm0, %xmm0");
      emit("jp " + keep);
      emit((u->op == Op::MINIMUM ? "minss " : "maxss ") +
           slot(slots.at(u->src[1]->id)) + ", %xmm0");
      emit_label(keep);
      emit("movss %xmm0, " + slot(slots.at(u->id)));
      break;
    }

    case Op::WHERE:
      // Only the two signed zeros are false; copy the selected float's bits.
      emit("movl " + slot(slots.at(u->src[0]->id)) + ", %eax");
      emit("andl $0x7fffffff, %eax");
      emit("movl " + slot(slots.at(u->src[2]->id)) + ", %edx");
      emit("cmovne " + slot(slots.at(u->src[1]->id)) + ", %edx");
      emit("movl %edx, " + slot(slots.at(u->id)));
      break;

    case Op::SQRT:
      emit("sqrtss " + slot(slots.at(u->src[0]->id)) + ", %xmm0");
      emit("movss %xmm0, " + slot(slots.at(u->id)));
      break;

    case Op::ABS:
      emit("movl " + slot(slots.at(u->src[0]->id)) + ", %eax");
      emit("andl $0x7fffffff, %eax");
      emit("movl %eax, " + slot(slots.at(u->id)));
      break;

    case Op::CMPLT:
    case Op::CMPEQ:
      // Unordered compares set ZF, PF and CF, so NaN is never less or equal.
      if (u->src[0]->dtype == Dtype::INT) {
        emit("movq " + int_operand(*u->src[0]) + ", %rax");
        emit("cmpq " + int_operand(*u->src[1]) + ", %rax");
        emit("sete %al");
      } else if (u->op == Op::CMPLT) {
        emit("movss " + slot(slots.at(u->src[1]->id)) + ", %xmm0");
        emit("ucomiss " + slot(slots.at(u->src[0]->id)) + ", %xmm0");
        emit("seta %al"); // rhs > lhs
      } else {
        emit("movss " + slot(slots.at(u->src[0]->id)) + ", %xmm0");
        emit("ucomiss " + slot(slots.at(u->src[1]->id)) + ", %xmm0");
        emit("sete %al");
        emit("setnp %cl");
        emit("andb %cl, %al");
      }
      emit("movzbl %al, %eax");
      emit("cvtsi2ssl %eax, %xmm0");
      emit("movss %xmm0, " + slot(slots.at(u->id)));
      break;

    case Op::EXP:
    case Op::LOG:
    case Op::TANH:
    case Op::ERF:
    case Op::POW:
    case Op::SIN:
    case Op::COS:
      throw std::runtime_error("codegen: the x86 assembly backend does not "
                               "support " + op_to_str(u->op) +
                               "; use the C or LLVM backend");

    case Op::ADD:
    case Op::SUB:
    case Op::MUL:
    case Op::DIV: {
      const char *inst = u->op == Op::ADD   ? "addss "
                         : u->op == Op::SUB ? "subss "
                         : u->op == Op::MUL ? "mulss "
                                            : "divss ";
      emit("movss " + slot(slots.at(u->src[0]->id)) + ", %xmm0");
      emit(inst + slot(slots.at(u->src[1]->id)) + ", %xmm0");
      emit("movss %xmm0, " + slot(slots.at(u->id)));
      break;
    }

    case Op::RAND: {
      // mix on eax with edx as scratch. imul's low 32 bits are the same signed
      // or unsigned.
      auto mix = [&] {
        for (int k = 0; k < 3; k++) {
          emit("movl %eax, %edx");
          emit("shrl $" + std::to_string(rand_mix_shifts[k]) + ", %edx");
          emit("xorl %edx, %eax");
          if (k < 2)
            emit("imull $" + hex32(rand_mix_multipliers[k]) + ", %eax, %eax");
        }
      };
      emit("movl " + slot(slots.at(u->src[0]->id)) + ", %eax");
      mix();
      emit("xorl $" + hex32(static_cast<uint32_t>(std::get<int>(u->arg))) + ", %eax");
      mix();
      emit("movl %eax, %ecx");
      emit("movq " + int_operand(*u->src[1]) + ", %rax");
      mix();
      emit("xorl %ecx, %eax");
      mix();
      // Below 2^24, so the signed conversion and the scaling are exact.
      emit("shrl $8, %eax");
      emit("cvtsi2ssl %eax, %xmm0");
      emit("movl $" + hex32(float_bits(0x1p-24f)) + ", %edx");
      emit("movd %edx, %xmm1");
      emit("mulss %xmm1, %xmm0");
      emit("movss %xmm0, " + slot(slots.at(u->id)));
      break;
    }

    case Op::DEFINE_SHARED:
    case Op::BARRIER:
      throw std::invalid_argument("x86: " + op_to_str(u->op) + " belongs to a stage of GPU blocks");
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
      throw std::logic_error("x86: " + op_to_str(u->op) +
                             " is not a kernel instruction");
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
