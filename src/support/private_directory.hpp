#ifndef INTELLECT_SUPPORT_PRIVATE_DIRECTORY_HPP
#define INTELLECT_SUPPORT_PRIVATE_DIRECTORY_HPP

#include <filesystem>
#include <string_view>

// Makes parent/<prefix><16 hex digits>, a new directory that on POSIX only its
// owner can enter. parent must exist. Throws std::system_error when it cannot.
std::filesystem::path make_private_directory(const std::filesystem::path &parent, std::string_view prefix);

#endif
