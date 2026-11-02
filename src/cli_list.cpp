#include "cli_list.hpp"
#include "cli_report.hpp"
#include "jit_internal.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if INTELLECT_ENABLE_CUDA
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

std::vector<Row> devices() {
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
                      jit_detail::compiler_path({}, backend).string() + "; execution not probed"});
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
                      "." + std::to_string(nvrtc_minor) + "; execution not probed"});
    }
  } catch (const std::runtime_error &error) {
    rows.push_back({"cuda", "cuda", "", "", "unavailable", error.what()});
  }
#else
  rows.push_back({"cuda", "cuda", "", "", "unavailable", "CUDA runtime disabled in this build; CUDA source generation is available"});
#endif
  return rows;
}

std::vector<Row> operations() {
  // Tensor operations, including aliases; scalar IR bookkeeping is not a public tensor API.
  return {
    {"ARRAY", "tensor / zeros", "yes", "yes", "yes", "yes", "leaf", "contiguous float32; shapes fixed at graph construction"},
    {"CONST", "tensor(float)", "yes", "yes", "yes", "yes", "leaf", "scalar constant"},
    {"ADD", "add / +", "yes", "yes", "yes", "yes", "yes", "broadcasts operands"},
    {"SUB", "sub / -", "yes", "yes", "yes", "yes", "yes", "broadcasts operands"},
    {"MUL", "mul / * / unary -", "yes", "yes", "yes", "yes", "yes", "broadcasts operands"},
    {"DIV", "div / /", "yes", "yes", "yes", "yes", "yes", "broadcasts operands"},
    {"MATMUL", "matmul", "yes", "yes", "yes", "yes", "yes", "rank >= 1; vector promotion and batch broadcasting"},
    {"REDUCE", "reduce / sum / mean / min / max", "yes", "yes", "yes", "yes", "yes", "axis reductions; min/max gradients split equal extrema"},
    {"MINIMUM", "minimum", "yes", "yes", "yes", "yes", "yes", "ties select rhs, including gradient"},
    {"MAXIMUM", "maximum / relu", "yes", "yes", "yes", "yes", "yes", "ties select rhs, including gradient"},
    {"EXP", "exp", "yes", "yes", "no", "yes", "yes", "target math library; results may differ between backends"},
    {"LOG", "log", "yes", "yes", "no", "yes", "yes", "target math library; results may differ between backends"},
    {"SQRT", "sqrt", "yes", "yes", "yes", "yes", "yes", "correctly rounded float32"},
    {"CMPLT", "less", "yes", "yes", "yes", "yes", "zero", "float32 mask; comparisons do not propagate gradients"},
    {"CMPEQ", "equal", "yes", "yes", "yes", "yes", "zero", "float32 mask; comparisons do not propagate gradients"},
    {"WHERE", "where", "yes", "yes", "yes", "yes", "values only", "condition gradient is zero; both branches may be evaluated"},
    {"RESHAPE", "reshape / flatten", "yes", "yes", "yes", "yes", "yes", "row-major order; reshape may infer one dimension"},
    {"PERMUTE", "permute / transpose", "yes", "yes", "yes", "yes", "yes", "reorders axes; materializes changed layout"},
    {"EXPAND", "expand", "yes", "yes", "yes", "yes", "yes", "broadcasts; backward sums broadcast dimensions"},
    {"DETACH", "detach", "yes", "yes", "yes", "yes", "stops", "forward identity; no gradients through the operand"},
    {"STORE", "Tensor::store", "no", "no", "no", "no", "unsupported", "generated kernels write the caller-supplied output instead"},
  };
}

std::vector<Row> schedules() {
  return {
    {"mode", "Baseline", "c;llvm;asm;cuda", "strict", "default", "scalar stages; no schedule fusion"},
    {"mode", "Default", "c;llvm;asm;cuda", "strict", "opt-in", "eligible bias and reduction fusion; CPU blocks; CUDA tiles and min/max trees"},
    {"mode", "Fast", "c;llvm;asm;cuda", "CUDA sum/mean reassociated", "opt-in", "Default plus CUDA tree sum/mean; other backends equal Default"},
    {"implementation", "scalar", "c;llvm;asm;cuda", "strict", "automatic fallback", "all supported shapes; ascending recurrence order"},
    {"implementation", "cpu_output_block", "c;llvm", "strict", "Default/Fast or explicit", "nonempty ordinary 2D matmul; explicit only for unfused adjacent-axis reductions; width 4 or 8"},
    {"selection", "cpu_block8", "c", "strict", "Default/Fast", "M>=32; K>=256; N>=512; N%8=0; before block4; qualifying bias remains separate"},
    {"selection", "cpu_block4", "c", "strict", "Default/Fast", "M>=8; K>=64; N>=8; after block8"},
    {"selection", "cpu_block8", "llvm", "strict", "Default/Fast", "M>=8; K>=64; N>=8; N%8=0; before block4; qualifying bias remains separate"},
    {"selection", "cpu_block4", "llvm", "strict", "Default/Fast", "M>=8; K>=8; N>=16; after block8"},
    {"implementation", "cuda_matmul", "cuda", "strict", "Default/Fast or explicit", "16x16x16; automatic: 2D, M>=16, N>=16, K>=128, M*N*K>=2^27; explicit: nonempty rank>=2 including batches, K>0, grid fits uint32"},
    {"implementation", "cuda_reduction", "cuda", "strict", "Default or explicit", "32-thread sequential sum/mean; nonempty; terms<64: outputs<=1024; otherwise suffix: outputs<=65536, strided: outputs<=4096"},
    {"selection", "cuda_staged_reduction", "cuda", "strict", "explicit only", "cuda_reduction with output_block=32, reduction_chunk=32; unfused contiguous suffix reduction"},
    {"implementation", "cuda_tree_reduction", "cuda", "min/max strict; sum/mean reassociated", "Default(min/max); Fast(all); explicit", "automatic: terms>=32; nonempty; non-suffix outputs<=1024; power-of-two threads 32..1024 and partial blocks 1..32"},
    {"fusion", "matmul_bias", "c;llvm;asm;cuda", "strict", "Default/Fast", "single-consumer direct add; same output shape; leaf/materialized bias; CPU block-eligible matmuls keep add separate"},
    {"fusion", "reduction_prologue", "c;llvm;asm;cuda", "strict", "Default/Fast", "single-consumer elementwise input; Default CUDA sum/mean keeps suffix inputs materialized when terms>=256 and outputs<=4096"},
    {"fusion", "reduction_epilogue", "c;llvm;asm;cuda", "strict", "Default/Fast", "single-consumer same-shape elementwise chain; scalar/tree schedules; before broadcasting"},
  };
}
} // namespace

int run_list_capabilities(std::string_view subject, std::string_view format) {
  if (subject == "devices") {
    report("Execution devices (discovery only; use doctor for diagnostics)",
           {"device", "backend", "name", "memory_bytes", "status", "details"}, devices(), format);
  } else if (subject == "ops") {
    report("Tensor operations (source generation support; runtime availability: list devices)",
           {"op", "api", "c", "llvm", "asm", "cuda", "gradient", "notes"}, operations(), format);
  } else if (subject == "schedules") {
    report("Scheduling modes and implementations (set GenerateOptions::schedule in C++)",
           {"kind", "name", "backends", "arithmetic", "selection", "eligibility"}, schedules(), format);
  } else {
    throw std::invalid_argument("unknown capability list");
  }
  return 0;
}
