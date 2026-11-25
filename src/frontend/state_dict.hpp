#ifndef INTELLECT_STATE_DICT_HPP
#define INTELLECT_STATE_DICT_HPP

#include "frontend/tensor.hpp"
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>

namespace nn {
// Name to tensor, as PyTorch's state_dict. Values are ARRAY tensors of any
// storage type.
using StateDict = std::map<std::string, std::shared_ptr<Tensor>>;

// What load() does with F16, BF16 and F8_E4M3 tensors: keep their bits in f16,
// bf16 and e4m3 tensors, which take a half or a quarter of the memory and which
// C, LLVM, CUDA, Nerve and WGSL kernels widen as they read them, or widen them
// exactly to float32. Optimizers update float32 tensors and assembly cannot
// read narrow inputs, so training from loaded tensors and assembly need Widen.
enum class HalfFloats { Widen, Keep };

// What load() does with F32 tensors: keep them bit for bit, or round each
// element to the nearest bf16, ties to even, into a bf16 tensor of half the
// memory. Integer and BOOL tensors are unaffected.
enum class Float32s { Keep, RoundToBF16 };

// Given the name of an unsigned-integer tensor (U8, U16, U32 or U64), the
// storage type load() keeps its bytes in: F32 widens its integers, and a type
// of 8 or 4 bits (U8, U4, E2M1, E4M3 or E8M0) keeps the file's bytes as codes,
// which scales its last dimension by the file's bits per element over the
// codes', so U32 [n, k/8] kept as U4 has shape [n, k], and NVFP4's U8
// [n, k/2] kept as E2M1 [n, k]. load() rejects any other type, and a scalar it
// would scale. MLX packs 4-bit codes into its U32 words low bits first, as U4
// does.
using IntegerStorage = std::function<StorageType(const std::string &name)>;

// The safetensors format. save() writes each tensor in its storage type: F32,
// F16, BF16 or F8_E4M3, and U8, U4, E2M1 and E8M0 as U8 bytes, so U4 [n, k] is
// U8 [n, k/2] in the file, which needs an even last dimension. load() reads F32
// bit for bit, F16, BF16 and F8_E4M3 as halves says, unsigned integers as
// integers says, and widens BOOL and other 8- to 64-bit integers to float32,
// rejecting an integer outside +-2^24 or a BOOL byte other than 0 or 1, which
// float32 or a mask cannot hold exactly. load(path, Keep, Keep, integers) with
// the integers that name each U8, U4, E2M1 and E8M0 tensor's type reads
// save()'s file back. load() also rejects any other dtype, a malformed header,
// a name repeated in any header object, and data offsets that overlap, leave a
// hole, disagree with the shape or run past the end of the file. It ignores
// __metadata__. Both reject a name that is not valid UTF-8, and save()
// replaces the file only once the new one is complete.
//
// On Linux and macOS load() maps the file: a tensor it returns as stored, codes
// that integers keeps included, reads the file's own bytes, which the OS pages
// in on the first read and may take back until something writes them. A write
// changes this process's copy, never the file. Each tensor keeps the file mapped
// while it lives, so the file must not be overwritten in place meanwhile, and
// truncating it kills the process with SIGBUS on the next read; save() over it
// is safe. Tensors load() widens or rounds, F32, F16 and BF16 tensors whose
// offset in the file their element size does not divide, all on Windows, and
// all of a file the OS refuses to map are read into memory. Codes of a byte or
// less, e4m3 included, map at any offset.
void save(const StateDict &, const std::filesystem::path &);
StateDict load(const std::filesystem::path &, HalfFloats halves = HalfFloats::Keep,
               Float32s floats = Float32s::Keep, const IntegerStorage &integers = {});

namespace detail {
std::span<const float> checked_entry_values(const std::string &who, const std::string &key,
                                    const std::shared_ptr<Tensor> &value,
                                    const std::vector<int> &shape);
}
}

#endif
