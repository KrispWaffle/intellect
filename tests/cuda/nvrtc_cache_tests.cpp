#include "support/check.hpp"
#include "backends/cuda/nvrtc_cache.hpp"
#include <exception>
#include <iostream>
#include <vector>

int main() {
  try {
    using cuda_detail::ptx_cache_key;
    const std::vector<std::string> options{"--gpu-architecture=compute_86", "--fmad=false"};
    const auto key = ptx_cache_key("kernel source", options, 12, 8, "build-a");
    check(key.size() == 64 && key.find_first_not_of("0123456789abcdef") == std::string::npos,
          "the key is a module_cache record name");
    check(key == ptx_cache_key("kernel source", options, 12, 8, "build-a"), "the key is stable");
    std::vector<std::string> changed_options = options;
    changed_options[0] = "--gpu-architecture=compute_90";
    const std::vector<std::string> reversed(options.rbegin(), options.rend());
    for (const auto &other : {
        ptx_cache_key("different source", options, 12, 8, "build-a"),
        ptx_cache_key("kernel source", changed_options, 12, 8, "build-a"),
        ptx_cache_key("kernel source", reversed, 12, 8, "build-a"),
        ptx_cache_key("kernel source", options, 13, 8, "build-a"),
        ptx_cache_key("kernel source", options, 12, 9, "build-a"),
        ptx_cache_key("kernel source", options, 12, 8, "build-b")})
      check(other != key, "every compile input changes the key");
    check(ptx_cache_key("c", std::vector<std::string>{"ab"}, 1, 2, "x") !=
          ptx_cache_key("bc", std::vector<std::string>{"a"}, 1, 2, "x"),
          "length framing separates adjacent fields");
    std::cout << "NVRTC cache key: " << checks << " checks passed without CUDA\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
