#include "intellect.hpp"
#include "cuda_jit.hpp"
#include "render/cuda.hpp"
#include "tests_schedule.hpp"
#include <climits>
#include <iostream>
#include <stdexcept>

static int checks = 0;
static void check(bool ok, const std::string &what) {
  ++checks; if (!ok) throw std::runtime_error(what);
}
template<class F> static void rejects(F f, const std::string &what) {
  try { f(); } catch (const std::exception &e) { check(*e.what() != '\0', what); return; }
  throw std::runtime_error("accepted " + what);
}
static Linearizer stages() {
  auto x = tensor({2, 3}, {1,2,3,4,5,6});
  auto graph = sum(x, {1}, true) + mean(x, {1}, true);
  ComputationGraph cg; Linearizer lin; lin.linearize(cg.lower(graph)); return lin;
}
static void scheduled_sources() {
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
    for (bool optimize : {false, true}) for (const auto &c : schedule_cases()) {
      Tensors inputs;
      for (const auto &h : c.numeric.inputs)
        inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
      GenerateOptions options{genType::CUDA};
      options.optimize = optimize; options.schedule = mode;
      auto generated = force_test_tiles(generate(c.numeric.build(inputs), options));
      size_t tiles = 0;
      for (const auto &launch : generated.launches) {
        if (launch.schedule.kind != ScheduleKind::CudaMatmul) continue;
        ++tiles;
        check(launch.schedule.tile_m == 16 && launch.schedule.tile_n == 16 &&
              launch.schedule.tile_k == 16, c.numeric.name + " tile dimensions");
        check(launch.block_x == 256 && launch.shared_bytes == 2 * 16 * 16 * sizeof(float),
              c.numeric.name + " tile resources");
        check(launch.lhs_buffer < generated.bindings.size() &&
              launch.rhs_buffer < generated.bindings.size(), c.numeric.name + " operand bindings");
      }
      check(tiles == c.tiled_stages, c.numeric.name + " expected tiled path");
      if (tiles) check(generated.source.find("__syncthreads") != std::string::npos,
                       c.numeric.name + " shared tile barriers");
      check(generated.source.find("__fmul_rn") != std::string::npos ||
            generated.launches.empty() || c.tiled_stages == 0, c.numeric.name + " strict multiplication");
    }
  auto a = std::make_shared<Tensor>(std::vector<int>{17, 31}, std::vector<float>(17 * 31, 1.0f));
  auto b = std::make_shared<Tensor>(std::vector<int>{31, 33}, std::vector<float>(31 * 33, 1.0f));
  ComputationGraph graph;
  Linearizer legacy;
  legacy.linearize(graph.lower(matmul(a, b)));
  auto scalar = CodegenCUDA().generate(legacy, "legacy");
  check(scalar.find("__syncthreads") == std::string::npos, "low-level legacy emitter stays scalar");
  check(scalar.find("__fmul_rn") != std::string::npos, "low-level legacy emitter strict multiply");
}
int main() {
  try {
    auto lin = stages();
    validate_stages(lin, "test");
    check(lin.stage_specs.size() >= 3, "dependent stages");
    bool reused = false;
    for (size_t i = 1; i < lin.stage_specs.size(); ++i)
      for (auto &dep : lin.stage_specs[i].external_dependencies)
        if (dep->op == Op::CONST)
          for (auto &earlier : lin.stage_specs[0].external_dependencies)
            reused |= earlier == dep;
    check(reused, "shared external cached constants");
    { auto bad=stages(); bad.stage_specs.back().external_dependencies.pop_back();
      rejects([&]{ validate_stages(bad,"test"); },"missing dependency"); }
    { auto bad=stages(); bad.stage_specs.back().instruction_begin++;
      rejects([&]{ validate_stages(bad,"test"); },"forged interval"); }
    { auto bad=stages(); bad.stage_specs.back().output_numel++;
      rejects([&]{ validate_stages(bad,"test"); },"forged bound"); }
    { auto bad=stages(); bad.stage_specs.back().read_buffers.clear();
      rejects([&]{ validate_stages(bad,"test"); },"missing read buffer"); }
    { auto bad=stages(); bad.stage_specs.clear();
      rejects([&]{ validate_stages(bad,"test"); },"missing stages"); }
    // Reclassifying an input as scratch leaves its first LOAD without a producer.
    { auto bad=stages(); bad.buffer_specs[0].role=BufferRole::Scratch;
      rejects([&]{ validate_stages(bad,"test"); },"scratch before producer"); }
    { auto bad=stages(); IOpPtr future;
      for (const auto &u:bad.iops)
        if (u->op==Op::DEFINE_GLOBAL && bad.buffer_specs[static_cast<size_t>(std::get<int>(u->arg))].role==BufferRole::Scratch)
          future=u;
      check(static_cast<bool>(future),"future scratch exists");
      for (const auto &u:bad.iops) if (u->op==Op::LOAD) { u->src[0]=future; break; }
      rejects([&]{ validate_stages(bad,"test"); },"forward scratch producer"); }
    { auto bad=stages(); bad.stage_specs.back().external_dependencies.push_back(bad.iops.front());
      rejects([&]{ validate_stages(bad,"test"); },"extra dependency"); }
    { auto bad=stages(); bad.stage_specs[0].outer_loop=std::make_shared<IOp>(*bad.stage_specs[0].outer_loop);
      rejects([&]{ validate_stages(bad,"test"); },"forged loop identity"); }
    CodegenCUDA emitter;
    auto first=emitter.generate(lin,"first");
    auto empty=tensor({0},{}); ComputationGraph cg; Linearizer zero; zero.linearize(cg.lower(empty));
    emitter.generate(zero,"empty");
    check(emitter.generate(lin,"first")==first,"renderer resets state");
    GenerateOptions options{genType::CUDA};
    auto generated=generate(tensor(2.0f),options);
    check(generated.backend==genType::CUDA && generated.launches.size()==1,"CUDA selection");
    // Shape-only IR avoids allocating INT_MAX host elements.
    ComputationGraph huge_graph; Linearizer huge; huge.linearize(huge_graph.lower(tensor(1.0f)));
    huge.buffer_specs.back().shape={INT_MAX};
    auto &huge_stage=huge.stage_specs[0];
    huge_stage.output_numel=INT_MAX;
    huge_stage.outer_loop->src[0]->arg=INT_MAX;
    validate_stages(huge,"huge");
    check(huge.stage_specs[0].output_numel==static_cast<size_t>(INT_MAX),"INT_MAX stage count");
    auto source=emitter.generate(huge,"huge");
    check(source.find("(unsigned long long)blockIdx.x * blockDim.x")!=std::string::npos,"wide thread arithmetic");
    auto guard=source.find("if (tid >= 2147483647ull) return;");
    auto narrow=source.find("= (int)tid;");
    check(guard!=std::string::npos && narrow!=std::string::npos && guard<narrow,"bounds check before narrowing");
    check((static_cast<uint64_t>(INT_MAX)+255)/256==8388608,"INT_MAX grid arithmetic");
#if !INTELLECT_ENABLE_CUDA
    auto availability=CudaJitKernel::availability();
    check(!availability.available && !availability.reason.empty(),"disabled availability");
    rejects([&]{ CudaJitKernel::compile(generated); },"disabled compile");
    rejects([&]{ CudaJitKernel::compile(tensor(1.0f)); },"disabled Tensor compile");
#endif
    scheduled_sources();
    std::cout << "CUDA source: " << checks << " checks passed\n"; return 0;
  } catch(const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
