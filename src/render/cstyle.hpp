#ifndef CODEGEN_C_HPP
#define CODEGEN_C_HPP

#include "../linearize.hpp"
#include "codegen.hpp"
#include <string>

// Generates a standalone C function with no includes:
// void name(float *buf0, ..., float *scratchK, ..., float *output).
class CodegenC : public Codegen {
public:
  std::string generate(const Linearizer &lin,
                       const std::string &kernel_name = "kernel") override;

  // Exact C literal for a finite float.
  static std::string float_literal(float val);

private:
  int next_tmp = 0;

  static std::string int_literal(int val);
  std::string alloc_tmp();
  void emit_float_const(const std::string &name, float val);
};

#endif
