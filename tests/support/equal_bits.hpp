#ifndef INTELLECT_TESTS_EQUAL_BITS_HPP
#define INTELLECT_TESTS_EQUAL_BITS_HPP

#include "support/check.hpp"
#include <bit>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

inline constexpr struct {
  void operator()(std::span<const float> a, std::span<const float> b, const std::string &what) const {
    check(a.size() == b.size(), what + " size");
    for (size_t i = 0; i < a.size(); ++i)
      check((std::isnan(a[i]) && std::isnan(b[i])) ||
                std::bit_cast<std::uint32_t>(a[i]) == std::bit_cast<std::uint32_t>(b[i]),
            what + " element " + std::to_string(i));
  }
  void operator()(const std::vector<float> &a, const std::vector<float> &b, const std::string &what) const {
    (*this)(std::span<const float>(a), std::span<const float>(b), what);
  }
} equal_bits;

#endif
