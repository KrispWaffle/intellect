#ifndef CODEGEN_HPP
#define CODEGEN_HPP

#include "../linearize.hpp"
#include <bit>
#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

// What validate_kernel learned about an accepted program.
//
// Accepted programs start with DEFINE_GLOBALs (inputs, then scratch, then the
// output last) followed by stages. A stage is one top-level LOOP over
// [0, numel) of its destination whose body may hold nested LOOPs and
// accumulators, and exactly one STORE indexed by the stage LOOP itself. A
// scratch buffer is read only by stages after the one that writes it. With
// Linearizer::buffer_specs empty (legacy IR) the program must be a single
// elementwise loop whose accesses all use the loop index; every buffer is then
// assumed to hold the loop bound.
//
// Kernel ABI: one float pointer per global in binding order. Each must address
// capacity[i] floats; scratch and output must not overlap any other buffer,
// while inputs are only read and may alias each other.
struct KernelInfo {
  size_t num_globals = 0;       // the last global is the output buffer
  std::vector<BufferRole> roles; // per global
  std::vector<size_t> capacity; // elements per global
};

// Throws std::runtime_error unless name is a plain C identifier usable as a
// symbol by every backend.
void validate_kernel_name(const std::string &name);
// Throws std::runtime_error describing the first malformed or unsupported IOp.
KernelInfo validate_kernel(const Linearizer &lin,
                           const std::string &kernel_name);

KernelInfo validate_stages(const Linearizer &lin,
                           const std::string &kernel_name);

inline uint32_t float_bits(float f) { return std::bit_cast<uint32_t>(f); }

// Parameter name of DEFINE_GLOBAL index i.
inline std::string param_name(const KernelInfo &info, size_t i) {
  switch (info.roles[i]) {
  case BufferRole::Output:
    return "output";
  case BufferRole::Scratch:
    return "scratch" + std::to_string(i);
  default:
    return "buf" + std::to_string(i);
  }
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
