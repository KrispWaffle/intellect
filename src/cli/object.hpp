#ifndef INTELLECT_CLI_OBJECT_HPP
#define INTELLECT_CLI_OBJECT_HPP

#include <filesystem>

// Whether a compiled object defines main(), read from its symbol table.
// Supports COFF (including /bigobj), ELF, and 64-bit Mach-O objects.
bool object_defines_main(const std::filesystem::path &object);

#endif
