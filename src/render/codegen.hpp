#ifndef CODEGEN_HPP
#define CODEGEN_HPP

#include "../linearize.hpp"
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>




// Generates AT&T syntax x86-64 asm from linearized IOps.


class Codegen {
public:
  virtual ~Codegen() = default;
  virtual std::string generate(const Linearizer &lin, const std::string &kernel_name = "kernel") = 0;

protected:
  std::ostringstream out;
  std::unordered_map<int, std::string> val_map;
  int indent_level = 0;

  void emit(const std::string &line) {
    out << std::string(indent_level * 2, ' ') << line << "\n";
  }
};

#endif
