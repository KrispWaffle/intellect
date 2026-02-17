#ifndef CODEGEN_C_HPP
#define CODEGEN_C_HPP

#include "../linearize.hpp"
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

// Generates readable C source code from linearized IOps.
// The output is a standalone C function that operates on
// float* buffers passed as arguments.


class CodegenC {
public:
  std::string generate(const Linearizer &lin,
                       const std::string &kernel_name = "kernel");

private:
  std::ostringstream out;
  std::unordered_map<int, std::string> var_map; 
  int next_tmp = 0;
  int indent_level = 0;

  std::string alloc_tmp();
  std::string get_var(int iop_id);
  void emit_line(const std::string &line);
  void emit_blank();
  std::string dtype_to_c(Dtype dt);
  std::string float_literal(float val);
};

#endif
