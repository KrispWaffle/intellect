#ifndef CUDA_DRIVER_VERSION_HPP
#define CUDA_DRIVER_VERSION_HPP

#include <string>

namespace cuda_detail {
// Versions as cuDriverGetVersion reports them, 1000 * major + 10 * minor.
inline std::string cuda_version_text(int version) {
  return std::to_string(version / 1000) + "." + std::to_string(version % 1000 / 10);
}

// An older driver may still load NVRTC's PTX, so only a load can tell: some
// releases keep the PTX ISA of the one before (NVRTC 12.6 writes 12.5's), so a
// 12.5 driver loads 12.6's PTX.
constexpr bool driver_predates_nvrtc(int driver, int nvrtc_major, int nvrtc_minor) {
  return driver > 0 && nvrtc_major > 0 && driver < nvrtc_major * 1000 + nvrtc_minor * 10;
}

inline std::string driver_rejects_ptx(int driver, int nvrtc_major, int nvrtc_minor) {
  return "the CUDA driver implements CUDA " + cuda_version_text(driver) +
         " and rejects the PTX of NVRTC " +
         cuda_version_text(nvrtc_major * 1000 + nvrtc_minor * 10) +
         " (CUDA_ERROR_UNSUPPORTED_PTX_VERSION); upgrade the driver or build with an older toolkit";
}
}

#endif
