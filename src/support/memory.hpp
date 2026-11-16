#ifndef INTELLECT_SUPPORT_MEMORY_HPP
#define INTELLECT_SUPPORT_MEMORY_HPP

#include <cstddef>
#include <cstdint>

inline bool bytes_overlap(const void *a, std::size_t a_bytes, const void *b, std::size_t b_bytes) {
  if (!a_bytes || !b_bytes) return false;
  const auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
  return x <= y ? y - x < a_bytes : x - y < b_bytes;
}

#endif
