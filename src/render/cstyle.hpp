#ifndef CODEGEN_C_HPP
#define CODEGEN_C_HPP

#include "../linearize.hpp"
#include "codegen.hpp"
#include <string>

// Generates readable C source code from linearized IOps.
// The output is a standalone C99 function
// void name(float *buf0, ..., float *output) with no includes.


class CodegenC : public Codegen {
public:
  std::string generate(const Linearizer &lin,
                       const std::string &kernel_name = "kernel") override;

  // Exact C literal for a finite float.
  static std::string float_literal(float val);

private:
  int next_tmp = 0;

  std::string alloc_tmp();
  void emit_float_const(const std::string &name, float val);
};

#endif
