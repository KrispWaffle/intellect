// The 1024^3 matmul whose CUDA tile sass_counts.py disassembles and whose C
// block the README counts with gcc -S.
//   intellect emit --emit cuda --output tile.cu tile.cpp
//   intellect emit --emit c --output tile.c tile.cpp
#include "intellect.hpp"
#include "cli/kernel_entry.hpp"

TensorPtr intellect_kernel() {
  return matmul(nn::uniform({1024, 1024}, -1.0f, 1.0f), nn::uniform({1024, 1024}, -1.0f, 1.0f));
}
