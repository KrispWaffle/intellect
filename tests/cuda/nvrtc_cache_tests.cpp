#include "support/check.hpp"
#include "backends/cuda/nvrtc_cache.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <exception>
#include <iostream>
#include <thread>

class CacheTests {
public:
  static void run(const std::filesystem::path &directory) {
    using cuda_detail::NvrtcCache;
    const std::vector<std::string> options{"--gpu-architecture=compute_86", "--fmad=false"};
    const auto key = NvrtcCache::identity("kernel source", options, 12, 8, "build-a");
    const std::array<char, 5> ptx{'p', 't', 'x', '\n', '\0'};
    check(!NvrtcCache::load({}, key), "disabled cache cannot hit");
    NvrtcCache::store({}, key, ptx);
    check(!NvrtcCache::load(directory, key), "empty cache misses");
    NvrtcCache::store(directory, key, ptx);
    const auto loaded = NvrtcCache::load(directory, key);
    check(loaded && std::equal(loaded->begin(), loaded->end(), ptx.begin(), ptx.end()),
          "disk round trip preserves every PTX byte");
    NvrtcCache::store(directory, key, ptx);
    check(NvrtcCache::load(directory, key).has_value(), "repeated publication remains readable");

    std::vector<std::string> changed_options = options;
    changed_options[0] = "--gpu-architecture=compute_90";
    std::vector<std::string> reversed(options.rbegin(), options.rend());
    for (const auto &other : {
        NvrtcCache::identity("different source", options, 12, 8, "build-a"),
        NvrtcCache::identity("kernel source", changed_options, 12, 8, "build-a"),
        NvrtcCache::identity("kernel source", reversed, 12, 8, "build-a"),
        NvrtcCache::identity("kernel source", options, 13, 8, "build-a"),
        NvrtcCache::identity("kernel source", options, 12, 9, "build-a"),
        NvrtcCache::identity("kernel source", options, 12, 8, "build-b")}) {
      check(other != key && !NvrtcCache::load(directory, other), "compile identity change misses");
      // Simulate a filename collision: a complete record for the wrong key
      // must never be returned, regardless of the index hash.
      std::filesystem::copy_file(NvrtcCache::path(directory, key), NvrtcCache::path(directory, other),
                                 std::filesystem::copy_options::overwrite_existing);
      check(!NvrtcCache::load(directory, other), "full identity rejects an index collision");
    }
    check(NvrtcCache::identity("c", std::vector<std::string>{"ab"}, 1, 2, "x") !=
          NvrtcCache::identity("bc", std::vector<std::string>{"a"}, 1, 2, "x"),
          "length framing separates adjacent fields");

    std::array<std::exception_ptr, 4> errors;
    std::vector<std::thread> writers;
    const auto concurrent = directory / "concurrent";
    for (size_t i = 0; i < errors.size(); ++i) writers.emplace_back([&, i] {
      try { NvrtcCache::store(concurrent, key, ptx); } catch (...) { errors[i] = std::current_exception(); }
    });
    for (auto &writer : writers) writer.join();
    for (auto &error : errors) if (error) std::rethrow_exception(error);
    check(NvrtcCache::load(concurrent, key).has_value(), "concurrent publication is atomic");
    check(std::distance(std::filesystem::directory_iterator(concurrent), {}) == 1,
          "temporary records are cleaned up");

    const auto entry = NvrtcCache::path(directory, key);
    {
      std::fstream damaged(entry, std::ios::binary | std::ios::in | std::ios::out);
      damaged.seekp(-2, std::ios::end);
      damaged.put('!');
    }
    rejects([&] { NvrtcCache::load(directory, key); }, "PTX corruption fails closed");
    std::filesystem::remove(entry);
    NvrtcCache::store(directory, key, ptx);
    std::filesystem::resize_file(entry, std::filesystem::file_size(entry) - 1);
    rejects([&] { NvrtcCache::load(directory, key); }, "truncated PTX fails closed");
    std::filesystem::remove(entry);
    {
      std::ofstream malformed(entry, std::ios::binary);
      malformed << "intellect-nvrtc-1\n" << key.size() << "\n18446744073709551615\n0\n";
    }
    rejects([&] { NvrtcCache::load(directory, key); }, "oversized lengths fail before allocation");
    rejects<std::invalid_argument>([&] { NvrtcCache::store(directory, key, std::span(ptx).first(4)); },
                                   "unterminated PTX rejected at publication");
  }
};

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::invalid_argument("expected cache test work directory");
    const auto directory = std::filesystem::path(argv[1]) /
        ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(directory);
    struct Cleanup {
      std::filesystem::path directory;
      ~Cleanup() { std::error_code ignored; std::filesystem::remove_all(directory, ignored); }
    } cleanup{directory};
    CacheTests::run(directory);
    std::cout << "NVRTC disk cache: " << checks << " checks passed without CUDA\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
