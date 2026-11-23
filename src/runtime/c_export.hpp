#ifndef C_EXPORT_HPP
#define C_EXPORT_HPP

#include "frontend/tensor.hpp"
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// The folder `intellect export` asked this program to write, from
// INTELLECT_EXPORT_DIR; empty when the program runs any other way.
std::filesystem::path export_directory();

// A program for export_c, each tensor under the C identifier its header
// gives it.
struct CProgram {
  // ARRAY tensors the caller passes on every call, in this order.
  std::vector<std::pair<std::string, std::shared_ptr<const Tensor>>> inputs;
  // Values each call writes, in this order.
  std::vector<std::pair<std::string, std::shared_ptr<Tensor>>> results;
  // float32 ARRAY tensors each call updates in place: next is computed from
  // the old values of every state, as a jit() write_back.
  struct State {
    std::string name;
    std::shared_ptr<Tensor> tensor, next;
  };
  std::vector<State> state;
};

// Writes the program as portable C into dir, creating it if needed:
//   NAME.h    declares void NAME(inputs..., results..., weights, state,
//             workspace) and the sizes and offsets the caller needs
//   NAME.c    the stages, called in order on one thread, and intellect's own
//             math functions they use; it allocates nothing and calls only
//             sqrtf, fabsf and powf from libm
//   NAME.bin  every other ARRAY the program reads, with the values it holds
//             now, then each state's values, little-endian
// The results equal a jit() function's on the CPU bit for bit when NAME.c is
// built without fast-math and, for a power, linked against the same libm;
// docs/c-export.md lists the conditions. Needs no C
// compiler.
void export_c(const std::string &name, const CProgram &program, const std::filesystem::path &dir);

#endif
