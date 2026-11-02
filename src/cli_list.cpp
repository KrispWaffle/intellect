#include "cli_list.hpp"
#include "cli_report.hpp"
#include "jit_internal.hpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if INTELLECT_ENABLE_CUDA
#include "backends/cuda/jit.hpp"
#include <cuda.h>
#include <nvrtc.h>
#endif

namespace {
using Row = std::vector<std::string>;

void report(std::string_view title, const Row &header, const std::vector<Row> &rows,
            std::string_view format) {
  const bool table = cli_report::table_output(format);
  std::vector<size_t> widths(header.size());
  if (table) {
    std::cout << title << "\n\n";
    for (size_t i = 0; i < header.size(); ++i) {
      widths[i] = header[i].size();
      for (const auto &row : rows) widths[i] = std::max(widths[i], row[i].size());
    }
  }
  auto write = [&](const Row &row) {
    for (size_t i = 0; i < row.size(); ++i) {
      if (i) std::cout << (table ? "  " : ",");
      if (table) {
        auto cell = row[i];
        std::replace_if(cell.begin(), cell.end(), [](char c) {
          return c == '\n' || c == '\r' || c == '\t';
        }, ' ');
        std::cout << cell;
        if (i + 1 < row.size()) std::cout << std::string(widths[i] - cell.size(), ' ');
      } else {
        std::cout << '"';
        for (char c : row[i]) {
          if (c == '"') std::cout << '"';
          std::cout << c;
        }
        std::cout << '"';
      }
    }
    std::cout << '\n';
  };
  write(header);
  if (table) {
    Row divider;
    for (auto width : widths) divider.emplace_back(width, '-');
    write(divider);
  }
  for (const auto &row : rows) write(row);
}

void probe_device(Row &row, genType backend, [[maybe_unused]] int ordinal = 0) {
  try {
    const auto expression = tensor({3}, {1.f, 2.f, 3.f}) * tensor(2.f) + tensor(1.f);
    std::array<float, 3> output;
    output.fill(std::numeric_limits<float>::quiet_NaN());
#if INTELLECT_ENABLE_CUDA
    if (backend == genType::CUDA) {
      CudaJitOptions options;
      options.device = ordinal;
      auto kernel = CudaJitKernel::compile(expression, {genType::CUDA}, options);
      kernel.run_into(output);
    } else
#endif
    {
      JitOptions options;
      options.work_root = std::filesystem::temp_directory_path();
      auto kernel = JitKernel::compile(expression, {backend}, options);
      kernel.run_into(output);
    }
    if (output != std::array{3.f, 5.f, 7.f})
      throw std::runtime_error("probe output mismatch (expected 3, 5, 7)");
    row[4] = "probe passed";
    row[5] += "; compile, execution, and output verified";
  } catch (const std::exception &error) {
    row[4] = "probe failed";
    row[5] += "; " + std::string(error.what());
  }
}

std::vector<Row> devices(bool probe) {
  std::vector<Row> rows;
  for (const auto &[backend, name] : {
         std::pair{genType::C, "c"}, {genType::LLVM, "llvm"}, {genType::ASM, "asm"}}) {
    try {
#if !(defined(__x86_64__) || defined(_M_X64)) || defined(__APPLE__)
      if (backend == genType::ASM) {
        rows.push_back({"cpu", name, "Host CPU", "", "unavailable", "native assembly execution requires x86-64 Windows or ELF"});
        continue;
      }
#endif
      rows.push_back({"cpu", name, "Host CPU", "", "compiler found",
                      jit_detail::compiler_path({}, backend).string() + (probe ? "" : "; execution not probed")});
      if (probe) probe_device(rows.back(), backend);
    } catch (const std::runtime_error &error) {
      rows.push_back({"cpu", name, "Host CPU", "", "unavailable", error.what()});
    }
  }
#if INTELLECT_ENABLE_CUDA
  auto check = [](CUresult result, const char *operation) {
    if (result == CUDA_SUCCESS) return;
    const char *reason = nullptr;
    cuGetErrorString(result, &reason);
    throw std::runtime_error(std::string(operation) + ": " + (reason ? reason : "CUDA driver error"));
  };
  try {
    check(cuInit(0), "cuInit");
    int count = 0, driver = 0, nvrtc_major = 0, nvrtc_minor = 0;
    check(cuDeviceGetCount(&count), "cuDeviceGetCount");
    check(cuDriverGetVersion(&driver), "cuDriverGetVersion");
    const auto rtc = nvrtcVersion(&nvrtc_major, &nvrtc_minor);
    if (rtc != NVRTC_SUCCESS) throw std::runtime_error(nvrtcGetErrorString(rtc));
    if (!count) rows.push_back({"cuda", "cuda", "", "", "unavailable", "no CUDA devices"});
    for (int index = 0; index < count; ++index) {
      CUdevice device;
      char name[256]{};
      size_t bytes = 0;
      int major = 0, minor = 0;
      check(cuDeviceGet(&device, index), "cuDeviceGet");
      check(cuDeviceGetName(name, sizeof name, device), "cuDeviceGetName");
      check(cuDeviceTotalMem(&bytes, device), "cuDeviceTotalMem");
      check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "cuDeviceGetAttribute");
      check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "cuDeviceGetAttribute");
      rows.push_back({"cuda:" + std::to_string(index), "cuda", name, std::to_string(bytes), "device found",
                      "compute " + std::to_string(major) + "." + std::to_string(minor) +
                      "; driver " + std::to_string(driver) + "; NVRTC " + std::to_string(nvrtc_major) +
                      "." + std::to_string(nvrtc_minor) + (probe ? "" : "; execution not probed")});
      if (probe) probe_device(rows.back(), genType::CUDA, index);
    }
  } catch (const std::runtime_error &error) {
    rows.push_back({"cuda", "cuda", "", "", "unavailable", error.what()});
  }
#else
  rows.push_back({"cuda", "cuda", "", "", "unavailable", "CUDA runtime disabled in this build; CUDA source generation is available"});
#endif
  return rows;
}

} // namespace

int run_list_devices(std::string_view format, bool probe) {
  const auto rows = devices(probe);
  report(probe ? "Execution devices (compile and execution probes)" :
                 "Execution devices (discovery only; use --probe to verify execution)",
         {"device", "backend", "name", "memory_bytes", "status", "details"}, rows, format);
  const bool passed = std::any_of(rows.begin(), rows.end(), [](const Row &row) { return row[4] == "probe passed"; });
  const bool failed = std::any_of(rows.begin(), rows.end(), [](const Row &row) { return row[4] == "probe failed"; });
  return probe && (!passed || failed) ? 1 : 0;
}
