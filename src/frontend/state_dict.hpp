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

// The safetensors format with float32 tensors only. load() rejects any other
// dtype, a malformed header, duplicate names, and data offsets that overlap,
// leave a hole, disagree with the shape or run past the end of the file. It
// ignores __metadata__.
void save(const StateDict &, const std::filesystem::path &);
StateDict load(const std::filesystem::path &);

namespace detail {
// The values of state dict entry `key`, which must be an ARRAY tensor of
// `shape`. Throws std::invalid_argument naming the key, prefixed by `who`.
std::span<const float> entry_values(const std::string &who, const std::string &key,
                                    const std::shared_ptr<Tensor> &value,
                                    const std::vector<int> &shape);
} // namespace detail
} // namespace nn

#endif
