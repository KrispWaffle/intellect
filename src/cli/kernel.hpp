#ifndef INTELLECT_CLI_KERNEL_HPP
#define INTELLECT_CLI_KERNEL_HPP

#include "intellect.hpp"
#include "cli/kernel_entry.hpp"
#include <cstdint>
#include <optional>
#include <string_view>

int intellect_kernel_command(int argc, char **argv, TensorPtr user_kernel = {});

// --compile-memory-limit's SIZE in bytes: a positive whole number of MiB or
// GiB, such as 512M or 8G. Empty for anything else.
std::optional<std::uint64_t> compile_memory_limit(std::string_view size);
inline constexpr const char *compile_memory_limit_usage =
    "--compile-memory-limit takes a size such as 512M or 8G";

#endif
