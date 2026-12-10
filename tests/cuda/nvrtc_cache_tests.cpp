#include "support/check.hpp"
#include "backends/cuda/nvrtc_cache.hpp"
#include "backends/cuda/runtime_internal.hpp"
#include <algorithm>
#include <exception>
#include <iostream>
#include <vector>

int main() {
  try {
    using cuda_detail::effective_cuda_precision;
    using cuda_detail::nvrtc_options;
    using cuda_detail::ptx_cache_key;
    using cuda_detail::supports_sm80_ptx;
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

    // Verify strict vs fast-precision NVRTC flags and PTX cache key separation.
    const auto strict_opts = nvrtc_options(86, Precision::Strict);
    const auto fma_opts = nvrtc_options(86, Precision::FMA);
    const auto tf32_opts = nvrtc_options(86, Precision::TF32);
    auto has_flag = [](const std::vector<std::string> &opts, const std::string &flag) {
      return std::find(opts.begin(), opts.end(), flag) != opts.end();
    };
    check(has_flag(strict_opts, "--fmad=false") && !has_flag(strict_opts, "--fmad=true"),
          "strict precision passes --fmad=false");
    check(has_flag(fma_opts, "--fmad=true") && !has_flag(fma_opts, "--fmad=false"),
          "FMA precision passes --fmad=true");
    check(has_flag(tf32_opts, "--fmad=true"),
          "Tensor Core precision passes --fmad=true");
    check(ptx_cache_key("same source", strict_opts, 12, 9, "build-a") !=
              ptx_cache_key("same source", fma_opts, 12, 9, "build-a"),
          "strict and fast-precision PTX cache keys differ even for identical source");

    // Verify sm_80+ target gating and pre-Ampere fallback.
    check(!supports_sm80_ptx(75) && !supports_sm80_ptx(70) &&
              supports_sm80_ptx(80) && supports_sm80_ptx(86) && supports_sm80_ptx(90),
          "supports_sm80_ptx gates on sm_80+");
    check(effective_cuda_precision(Precision::Strict, 75) == Precision::Strict &&
              effective_cuda_precision(Precision::FMA, 75) == Precision::FMA &&
              effective_cuda_precision(Precision::TF32, 75) == Precision::FMA &&
              effective_cuda_precision(Precision::FP16, 75) == Precision::FMA &&
              effective_cuda_precision(Precision::BF16, 75) == Precision::FMA &&
              effective_cuda_precision(Precision::TF32, 80) == Precision::TF32 &&
              effective_cuda_precision(Precision::FP16, 86) == Precision::FP16 &&
              effective_cuda_precision(Precision::BF16, 89) == Precision::BF16,
          "pre-Ampere targets cleanly downgrade Tensor Core modes to FMA");

    std::cout << "NVRTC cache key: " << checks << " checks passed without CUDA\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
