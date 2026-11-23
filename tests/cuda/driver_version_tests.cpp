#include "support/check.hpp"
#include "backends/cuda/driver_version.hpp"
#include <exception>
#include <iostream>

int main() {
  try {
    using cuda_detail::driver_predates_nvrtc;
    check(!driver_predates_nvrtc(12090, 12, 9), "a driver of NVRTC's own CUDA version loads its PTX");
    check(!driver_predates_nvrtc(13020, 12, 8), "a newer driver loads older PTX");
    check(!driver_predates_nvrtc(13000, 12, 9), "a newer major version counts as newer");
    check(driver_predates_nvrtc(12080, 12, 9), "a driver one minor version behind needs a load to tell");
    check(driver_predates_nvrtc(12090, 13, 0), "a driver one major version behind needs a load to tell");
    check(driver_predates_nvrtc(11080, 12, 0), "an older major version counts as older");
    check(!driver_predates_nvrtc(0, 12, 9), "an unknown driver version never counts as older");
    check(!driver_predates_nvrtc(12090, 0, 0), "an unknown NVRTC version never counts as newer");
    const auto message = cuda_detail::driver_rejects_ptx(12040, 12, 9);
    check(message.find("CUDA 12.4") != message.npos && message.find("NVRTC 12.9") != message.npos,
          "the message names both versions: " + message);
    check(cuda_detail::cuda_version_text(13010) == "13.1", "versions print as major.minor");
    std::cout << "CUDA driver version: " << checks << " checks passed without CUDA\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
