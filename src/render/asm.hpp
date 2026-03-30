
#include "../linearize.hpp"
#include "codegen.hpp"
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
class CodegenX86 : public Codegen {
public:
  std::string generate(const Linearizer &lin, const std::string &kernel_name = "kernel") override;

private:
  
  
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