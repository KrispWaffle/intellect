#include "support/cache_directory.hpp"
#include <cstdlib>

namespace fs = std::filesystem;

fs::path user_cache_directory() {
#ifdef _WIN32
  if (const wchar_t *local = _wgetenv(L"LOCALAPPDATA"); local && *local)
    return fs::path(local) / "intellect" / "cache";
#elif defined(__APPLE__)
  if (const char *home = std::getenv("HOME"); home && *home)
    return fs::path(home) / "Library" / "Caches" / "intellect";
#else
  if (const char *xdg = std::getenv("XDG_CACHE_HOME"); xdg && fs::path(xdg).is_absolute())
    return fs::path(xdg) / "intellect";
  if (const char *home = std::getenv("HOME"); home && *home)
    return fs::path(home) / ".cache" / "intellect";
#endif
  return {};
}

fs::path user_data_directory() {
#ifdef _WIN32
  if (const wchar_t *local = _wgetenv(L"LOCALAPPDATA"); local && *local) return fs::path(local) / "intellect";
#elif defined(__APPLE__)
  if (const char *home = std::getenv("HOME"); home && *home)
    return fs::path(home) / "Library" / "Application Support" / "intellect";
#else
  if (const char *xdg = std::getenv("XDG_DATA_HOME"); xdg && fs::path(xdg).is_absolute())
    return fs::path(xdg) / "intellect";
  if (const char *home = std::getenv("HOME"); home && *home)
    return fs::path(home) / ".local" / "share" / "intellect";
#endif
  return {};
}
