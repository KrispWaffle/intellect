#ifndef CODEGEN_LLVM_HPP
#define CODEGEN_LLVM_HPP

#include "../linearize.hpp"
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>


// Generates textual LLVM IR (.ll) which can be compiled by clang/llvm


class CodegenLLVM {
public:
  std::string generate(const Linearizer &lin, const std::string &kernel_name = "kernel");

private:
  std::ostringstream out;
  int indent_level = 0;
  
  // LLVM variables map: IOp ID -> LLVM register name (e.g., "%1", "%tmp")
  std::unordered_map<int, std::string> val_map;
  
  // For loop handling
  int label_counter = 0;
  struct LoopLabels {
    std::string cond;
    std::string body;
    std::string end;
    std::string index_ptr_reg; 
  };
  std::vector<LoopLabels> loop_stack;

  void emit(const std::string &line);
  std::string get_val(int id);
  std::string alloc_label(const std::string& prefix);
};

#endif
