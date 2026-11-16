#ifndef VIZ_SERVER_HPP
#define VIZ_SERVER_HPP

#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>

namespace viz {

std::filesystem::path private_temp_directory(std::string_view prefix);

// Opens url in the default browser without waiting for it.
void open_url(const std::string &url);

[[noreturn]] void serve_http(const std::string &page, const std::string &json, int port,
                bool open_browser, const std::string &what);

struct RelayOptions {
  std::string host = "0.0.0.0";
  int port = 8800;
  std::filesystem::path directory;
  std::size_t max_bytes = std::size_t{1024} << 20;
  int keep_days = 30;
  bool listed = true;
  std::string key;
  int stop_after = 30;
  std::string notify;
};

void serve_relay(const RelayOptions &options);

struct RelayRun {
  std::string code, token;
  std::size_t sent = 0;
};

struct RelayRefused : std::runtime_error {
  using std::runtime_error::runtime_error;
};

RelayRun relay_begin(const std::string &url, const std::string &chunk,
                     const std::string &summary, bool live);

void relay_append(const std::string &url, RelayRun &run, const std::string &chunk,
                  const std::string &summary, bool done, bool checkpoint = false);

}

#endif
