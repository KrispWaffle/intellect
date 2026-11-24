#ifndef INTELLECT_SUPPORT_MAPPED_FILE_HPP
#define INTELLECT_SUPPORT_MAPPED_FILE_HPP

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>

// A file's bytes as this process's own memory. The OS pages them in from the
// file as they are read and may take unwritten pages back at any time. A write
// changes this process's copy only, never the file.
class MappedFile {
public:
  // Null when the file cannot be mapped: on Windows, for an empty file, or
  // when the OS refuses, as Linux does for a file larger than the memory it
  // may commit under strict overcommit. The caller reads the file instead.
  static std::shared_ptr<MappedFile> open(const std::filesystem::path &path);
  ~MappedFile();
  MappedFile(const MappedFile &) = delete;
  MappedFile &operator=(const MappedFile &) = delete;

  std::span<std::byte> bytes() const { return mapped; }
  // Asks the OS to take back the whole pages inside range, which must lie in
  // bytes(). The next read of one it took pages the file's bytes in again, so
  // a write made to it since the mapping is lost.
  void drop(std::span<const std::byte> range) const;

private:
  MappedFile() = default;
  std::span<std::byte> mapped;
};

#endif
