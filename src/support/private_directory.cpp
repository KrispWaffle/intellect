#include "support/private_directory.hpp"
#include <cerrno>
#include <cstdio>
#include <random>
#include <string>
#include <system_error>

#ifndef _WIN32
#include <sys/stat.h>
#endif

namespace fs = std::filesystem;

fs::path make_private_directory(const fs::path &parent, std::string_view prefix) {
  std::random_device random;
  for (int attempt = 0; attempt < 64; ++attempt) {
    char suffix[17];
    std::snprintf(suffix, sizeof suffix, "%08x%08x", static_cast<unsigned>(random()),
                  static_cast<unsigned>(random()));
    const fs::path candidate = parent / (std::string(prefix) + suffix);
#ifdef _WIN32
    std::error_code error;
    if (fs::create_directory(candidate, error)) return candidate;
    if (error && !fs::exists(candidate)) throw std::system_error(error, "cannot create " + candidate.string());
#else
    if (mkdir(candidate.c_str(), 0700) == 0) return candidate;
    if (errno != EEXIST) throw std::system_error(errno, std::generic_category(), "cannot create " + candidate.string());
#endif
  }
  throw std::system_error(std::make_error_code(std::errc::file_exists),
                          "cannot create a new directory in " + parent.string());
}
