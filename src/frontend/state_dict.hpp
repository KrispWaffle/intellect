#ifndef INTELLECT_STATE_DICT_HPP
#define INTELLECT_STATE_DICT_HPP

#include "frontend/tensor.hpp"
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>

namespace nn {
// Name to tensor, as PyTorch's state_dict. Values are ARRAY tensors holding
// float32, f16 or bf16.
using StateDict = std::map<std::string, std::shared_ptr<Tensor>>;

// What load() does with F16 and BF16 tensors: keep their bits in f16 and bf16
// tensors, which take half the memory and which C, LLVM, CUDA, Nerve and WGSL
// kernels widen as they read them, or widen them exactly to float32. Optimizers
// update float32 tensors and assembly cannot read narrow inputs, so training
// from loaded tensors and assembly need Widen.
enum class HalfFloats { Widen, Keep };

// What load() does with F32 tensors: keep them bit for bit, or round each
// element to the nearest bf16, ties to even, into a bf16 tensor of half the
// memory. Integer and BOOL tensors stay float32 either way.
enum class Float32s { Keep, RoundToBF16 };

// The safetensors format. save() writes each tensor in its storage type: F32,
// F16 or BF16. load() reads F32 bit for bit, F16 and BF16 as halves says, and
// widens BOOL and 8- to 64-bit integers to float32, rejecting an integer
// outside +-2^24 or a BOOL byte other than 0 or 1, which float32 or a mask
// cannot hold exactly. It also rejects any other dtype, a malformed header, a
// name repeated in any header object, and data offsets that overlap, leave a
// hole, disagree with the shape or run past the end of the file. It ignores
// __metadata__. Both reject a name that is not valid UTF-8, and save()
// replaces the file only once the new one is complete.
//
// On Linux and macOS load() maps the file: a tensor it returns as stored reads
// the file's own bytes, which the OS pages in on the first read and may take
// back until something writes them. A write changes this process's copy, never
// the file. Each tensor keeps the file mapped while it lives, so the file must
// not be overwritten in place meanwhile, and truncating it kills the process
// with SIGBUS on the next read; save() over it is safe. Tensors load() widens
// or rounds, unaligned ones, all on Windows, and all of a file the OS refuses
// to map are read into memory.
void save(const StateDict &, const std::filesystem::path &);
StateDict load(const std::filesystem::path &, HalfFloats halves = HalfFloats::Keep,
               Float32s floats = Float32s::Keep);

namespace detail {
std::span<const float> checked_entry_values(const std::string &who, const std::string &key,
                                    const std::shared_ptr<Tensor> &value,
                                    const std::vector<int> &shape);
}
}

#endif
