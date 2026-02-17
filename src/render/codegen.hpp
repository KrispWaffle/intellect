#ifndef CODEGEN_HPP
#define CODEGEN_HPP

#include "../linearize.hpp"
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>




// Generates AT&T syntax x86-64 asm from linearized IOps.


class CodegenX86 {
public:
  std::string generate(const Linearizer &lin);

private:
  std::ostringstream asm_out;
  std::unordered_map<int, std::string> reg_map;
  int next_xmm = 0;
  const std::vector<std::string> param_regs = {"%rdi", "%rsi", "%rdx",
                                               "%rcx", "%r8",  "%r9"};
  int label_counter = 0;
  struct LoopInfo {
    std::string start_label;
    std::string end_label;
    std::string counter_reg;
    int bound;
  };
  std::vector<LoopInfo> loop_stack;

  std::string alloc_xmm();
  std::string get_reg(int iop_id);
  void emit(const std::string &instr);
  void emit_label(const std::string &label);
};

#endif
