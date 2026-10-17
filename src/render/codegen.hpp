#ifndef CODEGEN_HPP
#define CODEGEN_HPP

#include "../linearize.hpp"
#include <bit>
#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

// What validate_kernel learned about an accepted program. Accepted programs
// are DEFINE_GLOBALs (inputs, then the output), optionally followed by one
// non-nested INT loop whose body loads, computes and stores one element.
struct KernelInfo {
  size_t num_globals = 0; // the last global is the output buffer
  const IOp *loop = nullptr; // null for an empty (globals only) kernel
  int loop_bound = 0;
};

// Throws std::runtime_error unless name is a plain C identifier usable as a
// symbol by every backend.
void validate_kernel_name(const std::string &name);
// Throws std::runtime_error describing the first malformed or unsupported IOp.
KernelInfo validate_kernel(const Linearizer &lin,
                           const std::string &kernel_name);

inline uint32_t float_bits(float f) { return std::bit_cast<uint32_t>(f); }

// Parameter name of DEFINE_GLOBAL index i in a kernel with n globals.
inline std::string param_name(size_t i, size_t n) {
  return i + 1 == n ? "output" : "buf" + std::to_string(i);
}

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
  void reset() {
    out.str("");
    out.clear();
    val_map.clear();
    indent_level = 0;
  }
};

#endif
