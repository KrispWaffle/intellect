#ifndef INTELLECT_ELF_LOADER_HPP
#define INTELLECT_ELF_LOADER_HPP

#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

// Loads relocatable x86-64 ELF objects, as `cc -c -fPIC` writes them, into
// this process without a linker or the dynamic loader. The module's own
// global definitions bind first, then the process's symbols, then libm.
namespace elf_loader {
#if defined(__linux__) && defined(__x86_64__)
inline constexpr bool supported = true;
#else
inline constexpr bool supported = false;
#endif

// Something in the objects the loader does not handle, or a damaged object.
struct Rejected : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Object {
  std::string_view name, bytes;
};

class Image {
public:
  // Throws Rejected, and maps nothing, unless every object is understood.
  explicit Image(std::span<const Object> objects);
  Image(const Image &) = delete;
  Image &operator=(const Image &) = delete;

  // A global the objects define, or null.
  void *symbol(const std::string &name) const;

private:
  struct Unmap {
    std::size_t size;
    void operator()(void *base) const noexcept;
  };
  std::unique_ptr<void, Unmap> mapping;
  std::unordered_map<std::string, void *> globals;
};
}

#endif
