#ifndef INTELLECT_TESTS_RESIDENT_PAGES_HPP
#define INTELLECT_TESTS_RESIDENT_PAGES_HPP

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

struct Pages {
  size_t whole = 0, resident = 0;
};

inline std::optional<Pages> pages_in_memory(std::span<const std::byte> bytes) {
#ifdef __linux__
  const int map = open("/proc/self/pagemap", O_RDONLY);
  if (map < 0)
    throw std::runtime_error("cannot open /proc/self/pagemap");
  const auto page = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
  const auto first = reinterpret_cast<std::uintptr_t>(bytes.data());
  const std::uintptr_t begin = (first + page - 1) / page, end = (first + bytes.size()) / page;
  Pages pages;
  for (std::uintptr_t at = begin; at < end; ++at) {
    std::uint64_t entry = 0;
    if (pread(map, &entry, sizeof entry, static_cast<off_t>(at * sizeof entry)) != sizeof entry) {
      close(map);
      throw std::runtime_error("cannot read /proc/self/pagemap");
    }
    ++pages.whole;
    pages.resident += entry >> 63;
  }
  close(map);
  return pages;
#else
  (void)bytes;
  return std::nullopt;
#endif
}

#endif
