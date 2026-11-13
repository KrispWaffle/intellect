#include "intellect.hpp"
#include "backends/cuda/jit.hpp"
#include "backends/cuda/access.hpp"
#include "backends/cuda/render.hpp"
#include "support/check.hpp"
#include "support/cuda_division_cases.hpp"
#include "support/schedule_cases.hpp"
#include <climits>
#include <iostream>
#include <set>
#include <stdexcept>

class ConstantDivisionSourceTests {
  static void arithmetic(const std::string &source, bool multiply, const std::string &name) {
    check((source.find("__fmul_rn(") != std::string::npos) == multiply,
          name + " rounded multiplication presence");
    check((source.find("__fdiv_rn(") != std::string::npos) == !multiply,
          name + " rounded division presence");
  }
public:
  static void run() {
    for (bool optimize : {false, true}) {
      for (const auto &divisor : CudaDivisionCases::divisors()) {
        for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
          auto generated = CudaDivisionCases::division(divisor, optimize, mode);
          arithmetic(generated.source, divisor.multiply, divisor.name);
          // The low-level emitter must use the same rule as plan-aware generation.
          Linearizer lin;
          lin.linearize(generated.plan, genType::CUDA);
          arithmetic(CodegenCUDA().generate(lin), divisor.multiply,
                     std::string(divisor.name) + " legacy");
        }
        auto reference = CudaDivisionCases::division(divisor, optimize, ScheduleMode::Baseline, true);
        arithmetic(reference.source, false, std::string(divisor.name) + " scalar reference");
      }
      for (int columns : {3, 10, 32, 64}) {
        for (const auto &schedule : CudaDivisionCases::schedules()) {
          auto generated = CudaDivisionCases::mean(columns, schedule, optimize);
          arithmetic(generated.source, columns == 32 || columns == 64,
                     "mean " + std::to_string(columns) + " " + schedule_name(schedule.kind));
        }
        auto fused = CudaDivisionCases::mean(columns, tree_reduction_schedule(64), optimize, true);
        check(fused.plan.stages.size() == 1 &&
              fused.plan.stages[0].value != fused.plan.stages[0].compute,
              "constant division remains in fused mean epilogue");
        check(fused.source.find("__fmul_rn(") != std::string::npos,
              "fused division by two uses multiplication");
        check((fused.source.find("__fdiv_rn(") != std::string::npos) == (columns == 3 || columns == 10),
              "fused mean retains non-power-of-two division");
      }
    }
  }
};

static Linearizer stages() {
  auto x = tensor({2, 3}, {1,2,3,4,5,6});
  auto graph = sum(x, {1}, true) + mean(x, {1}, true);
  ComputationGraph cg; Linearizer lin; lin.linearize(cg.lower(graph)); return lin;
}
static void input_qualifiers(const std::string &source, const KernelInfo &info) {
  size_t entries = 0;
  for (auto at = source.find("extern \"C\" __global__ void "); at != std::string::npos;
       at = source.find("extern \"C\" __global__ void ", at + 1)) {
    ++entries;
    auto begin = source.find('(', at), end = source.find(')', begin);
    auto signature = source.substr(begin + 1, end - begin - 1);
    std::string expected;
    for (size_t i = 0; i < info.num_globals; ++i) {
      if (i) expected += ", ";
      expected += info.roles[i] == BufferRole::Input ? "const float *__restrict__ " : "float *";
      expected += param_name(info, i);
    }
    check(signature == expected, "only input bindings are const restrict in every entry");
  }
  check(entries != 0, "qualifier test has emitted entries");
}
static void input_qualifiers(const GeneratedKernel &g) {
  if (g.launches.empty()) return;
  KernelInfo info;
  info.num_globals = g.bindings.size();
  for (const auto &b : g.bindings) info.roles.push_back(b.role);
  input_qualifiers(g.source, info);
}
static void scratch_reuse_qualifiers() {
  auto x = std::make_shared<Tensor>(std::vector<int>{4,37},std::vector<float>(148,1.0f));
  auto v = sum(x,{1},true);
  for (int i = 0; i < 3; ++i) v = sum(v,{1},true);
  GenerateOptions options{genType::CUDA}; options.optimize = false;
  auto g = generate(v,options);
  auto access = cuda_detail::prepare_cuda_access(g,true);
  check(access->verified_access() && access->physical_bytes() < access->logical_bytes(),
        "qualifier fixture actually shares scratch slots");
  input_qualifiers(g);
  check(force_test_schedule(g,cuda_reduction_tile()) > 0,
        "scratch qualifier fixture uses tiled reductions");
  input_qualifiers(g);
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
      input_qualifiers(generated);
      size_t tiles = 0;
      for (const auto &launch : generated.launches) {
        if (!tiled_schedule(launch.schedule)) continue;
        ++tiles;
        check(launch.block_x == 256 && launch.shared_bytes == 2 * 16 * 16 * sizeof(float),
              c.numeric.name + " tile resources");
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
static std::string entry_body(const std::string &source, const std::string &entry) {
  auto begin = source.find("void " + entry + "(");
  check(begin != std::string::npos, entry + " entry");
  auto end = source.find("extern \"C\"", begin);
  return source.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
}
static size_t occurrences(const std::string &text, const std::string &needle) {
  size_t n = 0;
  for (auto at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1)) ++n;
  return n;
}
static void reduction_sources() {
  size_t tiled = 0;
  const auto tile = cuda_reduction_tile();
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
    for (bool optimize : {false, true}) for (const auto &c : strict_schedule_cases()) {
      const auto &name = c.numeric.name;
      auto inputs = host_inputs(c.numeric);
      GenerateOptions options{genType::CUDA};
      options.optimize = optimize; options.schedule = mode; options.kernel_name = "r";
      auto base = generate(c.numeric.build(inputs), options);
      // The comparisons below are against scalar reduction source.
      scalar_reductions(base);
      auto g = base;
      size_t forced = force_test_schedule(g, tile);
      input_qualifiers(g);
      size_t expected = c.cuda_tiles;
      // The independent corpus inventory describes Baseline. Default can
      // fuse prologues and epilogues, which the tile does not take.
      for (const auto &actual : base.plan.stages)
        if (actual.compute && actual.compute->op == Op::REDUCE) {
          auto stage = actual;
          stage.value = stage.compute;
          if (strict_schedule_legal(stage, genType::CUDA, tile) &&
              !strict_schedule_legal(actual, genType::CUDA, tile, &base.plan)) {
            check(expected > 0, name + " fused reduction is in the Baseline inventory");
            --expected;
          }
        }
      check(forced == expected, name + " forced CUDA reductions");
      check(g.launches.size() == base.launches.size(), name + " launch count");
      size_t seen = 0;
      std::vector<const StagePlan *> launched;
      for (const auto &stage : g.plan.stages)
        if (checked_numel(stage.value->shape)) launched.push_back(&stage);
      check(launched.size() == g.launches.size(), name + " one launch per nonempty stage");
      for (size_t i = 0; i < g.launches.size(); ++i) {
        const auto &l = g.launches[i], &old = base.launches[i];
        check(l.entry_name == old.entry_name && l.output_numel == old.output_numel &&
              l.destination_buffer == old.destination_buffer && l.read_buffers == old.read_buffers,
              name + " launch identity");
        if (l.schedule != cuda_tile_transforms(static_cast<int>(l.output_numel))) {
          check(l.schedule == old.schedule && l.grid_x == old.grid_x &&
                l.block_x == old.block_x && l.shared_bytes == old.shared_bytes, name + " other launches");
          continue;
        }
        ++seen;
        const auto geometry = expected_reduction_geometry(l.output_numel);
        check(l.block_x == geometry.block_x && l.shared_bytes == geometry.shared_bytes &&
              l.grid_x == geometry.grid_x, name + " reduction geometry");
        auto body = entry_body(g.source, l.entry_name);
        check(body.find("fma") == std::string::npos && body.find("atomic") == std::string::npos &&
              body.find("__shfl") == std::string::npos, name + " no fused or reassociated arithmetic");
        ++tiled;
        check(body.find("extern __shared__ float shared[]") != std::string::npos, name + " dynamic tile");
        // One barrier after a chunk's copies and one after its steps, for
        // the loop over whole chunks of 32 terms and for a last short chunk.
        const auto &reduce = *launched[i]->compute;
        const int terms = reduction_size(reduce.src[0]->shape, reduce.reduction.axes);
        check(occurrences(body, "__syncthreads();") == 2u * ((terms >= 32) + (terms % 32 != 0)),
              name + " load and reuse barriers");
        check(body.find("return") == std::string::npos, name + " no early exit around barriers");
      }
      check(seen == forced, name + " one launch per forced stage");
    }
  check(tiled > 50, "reduction sources exercised");
}
// A row stage sums across the block, each thread from +0 over its strided
// columns, and folds min/max across the block with the exact tree combine. It
// keeps every thread on the path to each barrier.
static void row_sources() {
  auto ramp = [](std::vector<int> shape) {
    std::vector<float> values(checked_numel(shape));
    for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i % 7);
    return tensor(std::move(shape), std::move(values));
  };
  for (int columns : {32, 33, 64}) {
    auto x = ramp({3, columns});
    auto centered = x - mean(x, {1}, true);
    auto norm = centered / sqrt(mean(centered * centered, {1}, true) + tensor(1e-5f));
    const std::string c = std::to_string(columns);
    const size_t threads = columns == 32 ? 32 : 64;
    for (const auto &[label, root, sums, selections] :
         {std::tuple{std::string("norm"), norm, size_t{2}, size_t{0}},
          {"softmax", nn::softmax(x), 1, 1},
          {"max_rows", x - (max)(x, {1}, true), 0, 1},
          {"min_max_rows", x - (min)(x, {1}, true) + (max)(x, {1}, true), 0, 2}}) {
      const auto name = label + " " + c;
      auto g = generate(root, {genType::CUDA});
      check(g.launches.size() == 1 && g.launches[0].schedule.kind == ScheduleKind::CudaTreeRow &&
            g.launches[0].block_x == threads, name + " one row launch");
      input_qualifiers(g);
      const auto body = entry_body(g.source, g.launches[0].entry_name);
      check(body.find("__shared__ float row_terms[" + c + "];") != std::string::npos &&
            body.find("__shared__ float row_stats[" + std::to_string(sums + selections) + "];") !=
                std::string::npos, name + " static row buffers");
      const size_t block_folds = sums + selections;
      // Two barriers per reduction, plus the combine's own past one warp.
      check(occurrences(body, "__syncthreads();") ==
                2 * (sums + selections) + (threads > 32 ? block_folds : 0), name + " barriers");
      check(occurrences(body, "__shared__ float tree_value[") == (threads > 32 ? block_folds : 0),
            name + " each block fold owns its shared partials");
      check(occurrences(body, "if (threadIdx.x == 0u)") == 0, name + " no thread sums a row alone");
      check(occurrences(body, "for (int j = (int)lane; j < " + c + "; j += (int)blockDim.x)") == sums,
            name + " sums stride the block");
      check(occurrences(body, "for (int j = 1 + (int)lane; j < " + c + "; j += (int)blockDim.x) {") ==
                selections, name + " each thread folds its strided columns after term 0");
      check(body.find("__shfl_down_sync") != std::string::npos, name + " folds combine across threads");
      check(body.find("return") == std::string::npos, name + " no early exit around barriers");
      check(body.find("fma") == std::string::npos && body.find("atomic") == std::string::npos,
            name + " no fused arithmetic or atomics");
      check(occurrences(body, "acc = __fadd_rn(acc, row_terms[j]);") == sums &&
            occurrences(body, "float acc = __uint_as_float(0u);") == sums, name + " sums from +0");
      if (label == "norm") {
        // Mean divides by its count exactly as the scalar stage does.
        const char *division = columns == 32   ? "__fmul_rn(acc, __uint_as_float(0x3d000000u))"
                               : columns == 64 ? "__fmul_rn(acc, __uint_as_float(0x3c800000u))"
                                               : "__fdiv_rn(acc, __uint_as_float(0x42040000u))";
        check(occurrences(body, division) == 2, name + " mean division");
      } else {
        check(body.find("if (!(acc > term || acc != acc)) {") != std::string::npos &&
              occurrences(body, "float acc = row_terms[0];") == selections,
              name + " max seeds with term 0 and keeps NaN");
      }
    }
  }
}
// row_group's elementwise inventory, probed with every Op value over a row sum,
// must equal the ops of one generated row group. An op that the row predicate
// starts accepting fails here until a case below makes a row stage render it.
static void row_elementwise_ops() {
  auto node = [](Op op, std::vector<IOpPtr> sources, std::vector<int> shape) {
    auto n = std::make_shared<IOp>();
    n->op = op;
    n->dtype = Dtype::FLOAT;
    n->src = std::move(sources);
    n->shape = std::move(shape);
    return n;
  };
  auto x = node(Op::ARRAY, {}, {3, 40});
  auto row_sum = node(Op::REDUCE, {x}, {3, 1});
  row_sum->reduction = {ReduceKind::Sum, {1}, true};
  std::set<Op> grouped;
  for (int value = 0; value < 256; ++value)
    if (row_group(node(static_cast<Op>(value), {row_sum, x, x}, {3, 40}), {}))
      grouped.insert(static_cast<Op>(value));

  auto ramp = [](float offset) {
    std::vector<float> values(120);
    for (size_t i = 0; i < values.size(); ++i) values[i] = offset + static_cast<float>(i % 7);
    return tensor({3, 40}, std::move(values));
  };
  auto a = ramp(0.5f), b = ramp(1.25f);
  auto t = a + sum(a, {1}, true);
  t = (t - b) * b / b / tensor(4.0f);
  t = minimum(maximum(t, b), a);
  t = where(less(t, b), t, b) + equal(t, a);
  auto root = cos(sin(pow(erf(tanh(abs(sqrt(log(exp(t)))))), b))) *
              stateless_uniform(tensor(2.0f), {3, 40}, 1);
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
    GenerateOptions options{genType::CUDA};
    options.schedule = mode;
    options.optimize = false;
    auto g = generate(root, options);
    input_qualifiers(g);
    if (mode == ScheduleMode::Baseline) continue;
    check(g.launches.size() == 1 && g.launches[0].schedule.kind == ScheduleKind::CudaTreeRow,
          "every elementwise op in one row launch");
    std::set<Op> present;
    std::vector<IOpPtr> pending{g.plan.root};
    while (!pending.empty()) {
      auto n = pending.back();
      pending.pop_back();
      if (n->op != Op::ARRAY && n->op != Op::CONST && n->op != Op::REDUCE) present.insert(n->op);
      pending.insert(pending.end(), n->src.begin(), n->src.end());
    }
    check(present == grouped, "the row group renders every op row_group accepts");
  }
}
int main() {
  try {
    ConstantDivisionSourceTests::run();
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
    { auto bad=stages(); bad.stage_specs[0].loops[0]=std::make_shared<IOp>(*bad.stage_specs[0].loops[0]);
      rejects([&]{ validate_stages(bad,"test"); },"forged loop identity"); }
    CodegenCUDA emitter;
    auto first=emitter.generate(lin,"first");
    input_qualifiers(first, validate_stages(lin, "first"));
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
    huge_stage.iterations=INT_MAX;
    huge_stage.loops[0]->src[0]->arg=INT_MAX;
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
    scratch_reuse_qualifiers();
    scheduled_sources();
    reduction_sources();
    row_sources();
    row_elementwise_ops();
    std::cout << "CUDA source: " << checks << " checks passed\n"; return 0;
  } catch(const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
