#ifndef CUDA_TEXT_HPP
#define CUDA_TEXT_HPP

#include "backends/cuda/render.hpp"
#include <charconv>
#include <string_view>
#include <type_traits>

namespace cuda_detail {
class CudaText {
  std::string text;
public:
  CudaText &operator<<(std::string_view value) {
    text.append(value); return *this;
  }
  template<class T> requires std::is_integral_v<T>
  CudaText &operator<<(T value) {
    char digits[32];
    auto end = std::to_chars(digits, digits + sizeof(digits), value).ptr;
    return *this << std::string_view(digits, end - digits);
  }
  void spaces(size_t count) { text.append(count, ' '); }
  std::string take() { return std::move(text); }
};
}

#endif
