#ifndef INTELLECT_STATE_DICT_HPP
#define INTELLECT_STATE_DICT_HPP

#include "frontend/tensor.hpp"
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>

namespace nn {
// Name to tensor, as PyTorch's state_dict. Values are float32 ARRAY tensors.
using StateDict = std::map<std::string, std::shared_ptr<Tensor>>;

// The safetensors format. save() writes F32. load() reads F32 bit for bit and
// widens F16, BF16, BOOL and 8- to 64-bit integers to float32, rejecting an
// integer outside +-2^24 or a BOOL byte other than 0 or 1, which float32 or a
// mask cannot hold exactly. It also rejects any other dtype, a malformed
// header, a name repeated in any header object, and data offsets that overlap,
// leave a hole, disagree with the shape or run past the end of the file. It
// ignores __metadata__. save() rejects a name that is not valid UTF-8, and
// replaces the file only once the new one is complete.
void save(const StateDict &, const std::filesystem::path &);
StateDict load(const std::filesystem::path &);

namespace detail {
std::span<const float> checked_entry_values(const std::string &who, const std::string &key,
                                    const std::shared_ptr<Tensor> &value,
                                    const std::vector<int> &shape);
} // namespace detail
} // namespace nn

#endif
