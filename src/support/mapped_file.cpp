#include "support/mapped_file.hpp"
#include <cstdint>
#include <utility>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef _WIN32
std::shared_ptr<MappedFile> MappedFile::open(const std::filesystem::path &) { return nullptr; }
MappedFile::~MappedFile() = default;
void MappedFile::drop(std::span<const std::byte>) const {}
#else
std::shared_ptr<MappedFile> MappedFile::open(const std::filesystem::path &path) {
  std::shared_ptr<MappedFile> file(new MappedFile);
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0)
    return nullptr;
  struct stat info;
  void *memory = MAP_FAILED;
  // Without MAP_NORESERVE the OS counts a writable private mapping as memory
  // it may have to supply, and refuses a file larger than RAM and swap.
  if (::fstat(fd, &info) == 0 && info.st_size > 0 && std::cmp_less_equal(info.st_size, SIZE_MAX))
    memory = ::mmap(nullptr, static_cast<size_t>(info.st_size), PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_NORESERVE, fd, 0);
  ::close(fd);
  if (memory == MAP_FAILED)
    return nullptr;
  file->mapped = {static_cast<std::byte *>(memory), static_cast<size_t>(info.st_size)};
  return file;
}

MappedFile::~MappedFile() {
  if (!mapped.empty())
    ::munmap(mapped.data(), mapped.size());
}

void MappedFile::drop(std::span<const std::byte> range) const {
  const auto page = static_cast<std::uintptr_t>(::sysconf(_SC_PAGESIZE));
  const auto first = reinterpret_cast<std::uintptr_t>(range.data());
  const std::uintptr_t begin = (first + page - 1) / page * page, end = (first + range.size()) / page * page;
  if (begin < end)
    ::madvise(reinterpret_cast<void *>(begin), end - begin, MADV_DONTNEED);
}
#endif
