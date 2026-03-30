#ifndef CODEGEN_C_HPP
#define CODEGEN_C_HPP

#include "../linearize.hpp"
#include "codegen.hpp"
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

// Generates readable C source code from linearized IOps.
// The output is a standalone C function that operates on
// float* buffers passed as arguments.


class CodegenC : public Codegen {
public:
  std::string generate(const Linearizer &lin,
                       const std::string &kernel_name = "kernel") override;

private:
  int next_tmp = 0;

  std::string alloc_tmp();
  std::string get_var(int iop_id);
  void emit_line(const std::string &line);
  void emit_blank();
  std::string dtype_to_c(Dtype dt);
  std::string float_literal(float val);
};

#endif
