#include "support/numeric_cases.hpp"
#include "support/schedule_cases.hpp"
#include "support/cuda_division_cases.hpp"
#include "backends/cuda/runtime_internal.hpp"
#include <nvrtc.h>
#include <algorithm>
#include <climits>
#include <iostream>
#include <stdexcept>

// The runtime compiles for the newest NVRTC architecture the device supports;
// without a device, compile for the newest NVRTC supports.
static std::vector<std::string> runtime_options() {
  int count = 0;
  if (nvrtcGetNumSupportedArchs(&count) != NVRTC_SUCCESS || count < 1)
    throw std::runtime_error("NVRTC lists no architectures");
  std::vector<int> archs(count);
  if (nvrtcGetSupportedArchs(archs.data()) != NVRTC_SUCCESS)
    throw std::runtime_error("NVRTC architectures unavailable");
  return cuda_detail::nvrtc_options(*std::max_element(archs.begin(), archs.end()));
}

static void compile_source(const GeneratedKernel &g) {
  nvrtcProgram program = nullptr;
  auto result = nvrtcCreateProgram(&program, g.source.c_str(), "numeric.cu", 0, nullptr, nullptr);
  if (result != NVRTC_SUCCESS) throw std::runtime_error(nvrtcGetErrorString(result));
  static const auto strings = runtime_options();
  std::vector<const char *> options;
  for (const auto &option : strings) options.push_back(option.c_str());
  result = nvrtcCompileProgram(program, static_cast<int>(options.size()), options.data());
  size_t size = 0;
  nvrtcGetProgramLogSize(program, &size);
  std::string log(size, '\0');
  if (size) nvrtcGetProgramLog(program, log.data());
  nvrtcDestroyProgram(&program);
  if (result != NVRTC_SUCCESS)
    throw std::runtime_error(g.kernel_name + ": " + nvrtcGetErrorString(result) + "\n" + log);
}
int main(int argc, char **argv) {
  try {
    bool compile_only = false, schedule_only = false;
    for (int i = 1; i < argc; ++i) {
      if (std::string(argv[i]) == "--compile-only") compile_only = true;
      else if (std::string(argv[i]) == "--schedule-only") schedule_only = true;
      else throw std::runtime_error("unknown argument: " + std::string(argv[i]));
    }
    if (!compile_only) throw std::runtime_error("usage: intellect_cuda_compile_tests --compile-only [--schedule-only]");
    size_t count = 0;
    if (!schedule_only) for (const auto &divisor : CudaDivisionCases::divisors())
      for (bool optimize : {false, true})
        for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
          compile_source(CudaDivisionCases::division(divisor, optimize, mode));
          ++count;
        }
    for (int columns : {3, 10, 32, 64}) {
      for (const auto &schedule : CudaDivisionCases::schedules()) {
        compile_source(CudaDivisionCases::mean(columns, schedule, false));
        ++count;
      }
      compile_source(CudaDivisionCases::mean(columns, tree_reduction_schedule(64), false, true));
      ++count;
    }
    for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default})
      if (!schedule_only) for (const auto &c : numeric_cases()) for (bool optimize : {false, true}) {
      Tensors inputs;
      for (const auto &h : c.inputs) inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
      GenerateOptions options{genType::CUDA};
      options.optimize = optimize; options.schedule = schedule;
      options.kernel_name = "test_" + c.name;
      compile_source(generate(c.build(inputs), options));
      ++count;
    }
    size_t tiled = 0;
    for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default})
      for (const auto &c : schedule_cases()) for (bool optimize : {false, true}) {
        Tensors inputs;
        for (const auto &h : c.numeric.inputs)
          inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
        GenerateOptions options{genType::CUDA};
        options.optimize = optimize; options.schedule = schedule;
        options.kernel_name = "test_" + c.numeric.name;
        auto generated = force_test_tiles(generate(c.numeric.build(inputs), options));
        size_t tiles = 0;
        for (const auto &launch : generated.launches)
          tiles += tiled_schedule(launch.schedule);
        if (tiles != c.tiled_stages) throw std::runtime_error(c.numeric.name + ": did not compile expected tile path");
        tiled += tiles;
        compile_source(generated);
        ++count;
      }
    size_t shared = 0;
    std::vector<NumericCase> reductions;
    for (auto &c : strict_schedule_cases()) reductions.push_back(std::move(c.numeric));
    const size_t strict = reductions.size();
    if (!schedule_only) for (auto &c : numeric_cases()) reductions.push_back(std::move(c));
    {
      const auto tile = cuda_reduction_tile();
      size_t strict_entries = 0;
      for (size_t i = 0; i < reductions.size(); ++i) for (bool optimize : {false, true}) {
        const auto &c = reductions[i];
        auto inputs = host_inputs(c);
        GenerateOptions options{genType::CUDA};
        options.optimize = optimize;
        options.kernel_name = "test_" + c.name;
        auto generated = generate(c.build(inputs), options);
        size_t forced = force_test_schedule(generated, tile);
        size_t entries = 0;
        for (const auto &launch : generated.launches)
          entries += launch.schedule == cuda_tile_transforms(static_cast<int>(launch.output_numel)) &&
                     launch.shared_bytes == expected_reduction_geometry(launch.output_numel).shared_bytes;
        if (entries != forced)
          throw std::runtime_error(c.name + ": did not compile expected tiled reduction path");
        if (!forced) continue;
        shared += entries;
        if (i < strict) strict_entries += entries;
        compile_source(generated);
        ++count;
      }
      if (!strict_entries)
        throw std::runtime_error("no tiled reductions compiled for strict cases");
    }
    size_t blocks = 0;
    for (const auto &[shape, axis] : {std::pair{std::vector<int>{1024, 16}, 1}, {{64, 2048}, 0}})
      for (auto kind : {ReduceKind::Sum, ReduceKind::Mean}) for (bool epilogue : {false, true}) {
        auto root = reduce(tensor(shape, std::vector<float>(checked_numel(shape), 1.0f)), kind, std::vector<int>{axis});
        if (epilogue) root = sqrt(root + tensor(0.25f));
        GenerateOptions options{genType::CUDA};
        options.kernel_name = "blocks";
        auto generated = generate(root, options);
        if (generated.launches.size() != 1 || generated.launches[0].schedule != cuda_thread_blocks() ||
            generated.launches[0].block_x != 32)
          throw std::runtime_error("32-thread block reduction was not planned");
        compile_source(generated);
        ++blocks;
        ++count;
      }
    for (auto kind : {ReduceKind::Sum, ReduceKind::Min}) {
      GenerateOptions options{genType::CUDA};
      options.optimize = false; options.kernel_name = "huge";
      auto generated = generate(reduce(expand(tensor(1.0f), {INT_MAX}), kind, std::vector<int>{0}), options);
      if (generated.launches.size() != 1 || generated.launches[0].schedule != tree_reduction_schedule(1024, 32))
        throw std::runtime_error("INT_MAX reduction is not a split tree");
      compile_source(generated);
      ++count;
    }
    size_t trees = 0, strict_trees = 0;
    for (size_t i = 0; i < reductions.size(); ++i) for (const auto &s : {tree_reduction_schedule(32),
                                                                         tree_reduction_schedule(1024),
                                                                         tree_reduction_schedule(256, 8)}) {
      const auto &c = reductions[i];
      auto inputs = host_inputs(c);
      GenerateOptions options{genType::CUDA};
      options.kernel_name = "test_" + c.name;
      auto generated = generate(c.build(inputs), options);
      size_t forced = force_test_schedule(generated, s);
      if (!forced) continue;
      trees += forced;
      if (i < strict) strict_trees += forced;
      compile_source(generated);
      ++count;
    }
    if (!strict_trees) throw std::runtime_error("no tree reductions compiled for strict cases");
    std::cout << "CUDA NVRTC: " << count << " sources compiled, " << tiled << " tiled entries, "
              << shared << " shared-memory reduction entries, " << blocks << " 32-thread block entries, "
              << trees << " tree reduction entries\n";
    return 0;
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
