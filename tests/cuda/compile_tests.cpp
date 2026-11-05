#include "support/numeric_cases.hpp"
#include "support/schedule_cases.hpp"
#include "support/cuda_division_cases.hpp"
#include <nvrtc.h>
#include <iostream>
#include <stdexcept>

static void compile_source(const GeneratedKernel &g) {
  nvrtcProgram program = nullptr;
  auto result = nvrtcCreateProgram(&program, g.source.c_str(), "numeric.cu", 0, nullptr, nullptr);
  if (result != NVRTC_SUCCESS) throw std::runtime_error(nvrtcGetErrorString(result));
  const char *options[] = {"--gpu-architecture=compute_86", "--fmad=false", "--ftz=false", "--prec-div=true"};
  result = nvrtcCompileProgram(program, 4, options);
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
        for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default, ScheduleMode::Fast}) {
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
    for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default, ScheduleMode::Fast})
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
    for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default, ScheduleMode::Fast})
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
          tiles += launch.schedule.kind == ScheduleKind::CudaMatmul;
        if (tiles != c.tiled_stages) throw std::runtime_error(c.numeric.name + ": did not compile expected tile path");
        tiled += tiles;
        compile_source(generated);
        ++count;
      }
    // 32-thread CTAs keep the scalar source, so only staged reductions need new compilations.
    size_t staged = 0, strict_staged = 0;
    std::vector<NumericCase> reductions;
    for (auto &c : strict_schedule_cases()) reductions.push_back(std::move(c.numeric));
    // The strict cases must reach each forced path on their own, as under --schedule-only.
    const size_t strict = reductions.size();
    if (!schedule_only) for (auto &c : numeric_cases()) reductions.push_back(std::move(c));
    for (size_t i = 0; i < reductions.size(); ++i) for (bool optimize : {false, true}) {
      const auto &c = reductions[i];
      auto inputs = host_inputs(c);
      GenerateOptions options{genType::CUDA};
      options.optimize = optimize;
      options.kernel_name = "test_" + c.name;
      auto generated = generate(c.build(inputs), options);
      size_t forced = force_test_schedule(generated, cuda_reduction_schedule(32));
      size_t entries = 0;
      for (const auto &launch : generated.launches)
        entries += launch.schedule.kind == ScheduleKind::CudaReduction && launch.shared_bytes == 4224;
      if (entries != forced) throw std::runtime_error(c.name + ": did not compile expected staged path");
      if (!forced) continue;
      staged += entries;
      if (i < strict) strict_staged += entries;
      compile_source(generated);
      ++count;
    }
    if (!strict_staged) throw std::runtime_error("no staged reductions compiled for strict cases");
    // Tree entries: one warp, a block of 1024 lanes and a split, for every reduction kind.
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
              << staged << " staged reduction entries, " << trees << " tree reduction entries\n";
    return 0;
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
