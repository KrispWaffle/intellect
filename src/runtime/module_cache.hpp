#ifndef INTELLECT_MODULE_CACHE_HPP
#define INTELLECT_MODULE_CACHE_HPP

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace module_cache {
std::optional<std::string> load(const std::filesystem::path &directory,
                                std::string_view key) noexcept;

void store(const std::filesystem::path &directory, std::string_view key,
           const std::filesystem::path &module) noexcept;
} // namespace module_cache

#endif
