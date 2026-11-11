#include "intellect.hpp"
#include "backends/webgpu/render.hpp"
#include "support/check.hpp"
#include "support/numeric_cases.hpp"
#include <cctype>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

static size_t count(const std::string &text, const std::string &needle) {
  size_t n = 0;
  for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1)) ++n;
  return n;
}

static void check_bindings(const GeneratedKernel &g, const std::string &name) {
  check(g.backend == genType::WGSL, name + " backend");
  check(g.launches.size() <= g.plan.stages.size(), name + " at most one launch per stage");
  for (size_t k = 0; k < g.launches.size(); ++k) {
    const auto &launch = g.launches[k];
    const std::string stage = name + " stage " + std::to_string(k);
    check(launch.output_numel > 0, stage + " has outputs");
    check(launch.entry_name == stage_name(g.kernel_name, k), stage + " entry name");
    check(count(g.source, "fn " + launch.entry_name + "(") == 1, stage + " defines its entry once");
    const auto bindings = wgsl_stage_bindings(launch);
    const std::string prefix = "> s" + std::to_string(k) + "_";
    check(count(launch.source, "var<storage, ") == bindings.size(), stage + " declares each binding");
    for (size_t b = 0; b < bindings.size(); ++b) {
      const bool written = b + 1 == bindings.size();
      std::ostringstream declaration;
      declaration << "@group(0) @binding(" << b << ") var<storage, " << (written ? "read_write" : "read")
                  << prefix;
      check(g.source.find(declaration.str()) != std::string::npos, stage + " binding " + std::to_string(b));
    }
    if (launch.schedule.kind == ScheduleKind::WgslTreeReduction) {
      check(launch.block_x == static_cast<std::uint32_t>(launch.schedule.reduction_chunk),
            stage + " tree workgroup size");
      check(launch.grid_x == launch.output_numel, stage + " one workgroup per output");
      check(launch.source.find("workgroupBarrier();") != std::string::npos, stage + " combines in a tree");
    } else {
      // An output block's invocation writes one output per lane.
      const bool block = launch.schedule.kind == ScheduleKind::WgslOutputBlock;
      const size_t lanes = block ? size_t(launch.schedule.tile_m) * launch.schedule.tile_n : 1;
      check(launch.block_x == wgsl_workgroup_size, stage + " workgroup size");
      check(launch.output_numel % lanes == 0 &&
                launch.grid_x == (launch.output_numel / lanes + wgsl_workgroup_size - 1) / wgsl_workgroup_size,
            stage + " one invocation per output or block");
      const std::string written = "s" + std::to_string(k) + "_" +
                                  (launch.destination_buffer + 1 == g.bindings.size()
                                       ? "output" : "scratch" + std::to_string(launch.destination_buffer));
      check(count(launch.source, "\n  " + written + "[") == lanes, stage + " one store per lane");
    }
    check(launch.source.find("fn " + launch.entry_name + "(") != std::string::npos &&
              launch.source.find("fn " + g.kernel_name + "_stage_" + std::to_string(k + 1) + "(") == std::string::npos,
          stage + " has its own module");
  }
}

static void numeric_corpus() {
  for (const auto &c : numeric_cases()) {
    Tensors inputs;
    for (const auto &h : c.inputs)
      inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
    for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      GenerateOptions options{genType::WGSL};
      options.schedule = mode;
      check_bindings(generate(c.build(inputs), options), c.name);
    }
  }
}

// Default gives long contiguous reductions a workgroup each; short or strided
// ones keep scalar loops, and Baseline keeps every stage scalar.
static void tree_schedules() {
  auto kind = [](const TensorPtr &out, ScheduleMode mode) {
    GenerateOptions options{genType::WGSL};
    options.schedule = mode;
    const auto g = generate(out, options);
    check_bindings(g, "tree schedule");
    return g.launches.at(0).schedule;
  };
  auto rows = zeros({4, 2048});
  const auto tree = kind(sum(rows, {1}), ScheduleMode::Default);
  check(tree.kind == ScheduleKind::WgslTreeReduction && tree.reduction_chunk == 128,
        "2048-term rows sum in a 128-invocation tree");
  check(kind(sum(rows, {1}), ScheduleMode::Baseline).kind == ScheduleKind::Scalar, "Baseline stays scalar");
  check(kind(sum(zeros({4, 63}), {1}), ScheduleMode::Default).kind == ScheduleKind::Scalar, "short rows stay scalar");
  check(kind(sum(rows, {0}), ScheduleMode::Default).kind == ScheduleKind::Scalar, "strided sums stay scalar");
  check(kind(max(zeros({2, 100000}), {1}), ScheduleMode::Default).reduction_chunk == 256, "very long rows use 256");
}

static TensorPtr filled(std::vector<int> shape) {
  size_t n = 1;
  for (int d : shape) n *= static_cast<size_t>(d);
  return tensor(shape, std::vector<float>(n, 1.0f));
}

// Default gives a matmul or a sum of a product an output block: 8 lanes along
// the outer axis by 4 along the inner, fewer where the lanes do not divide an
// axis or would leave under 2^14 invocations. Baseline keeps scalar loops.
static void block_schedules() {
  auto plan = [](const TensorPtr &out, ScheduleMode mode = ScheduleMode::Default) {
    GenerateOptions options{genType::WGSL};
    options.schedule = mode;
    auto g = generate(out, options);
    check_bindings(g, "block schedule");
    return g;
  };
  auto compute = [](const GeneratedKernel &g, Op op) {
    for (size_t k = 0; k < g.plan.stages.size(); ++k)
      if (g.plan.stages[k].compute && g.plan.stages[k].compute->op == op) return g.plan.stages[k].schedule;
    throw std::runtime_error("plan has no " + op_to_str(op) + " stage");
  };
  auto is = [](const StageSchedule &s, int m, int n, int axis_m, int axis_n) {
    return s.kind == ScheduleKind::WgslOutputBlock && s.tile_m == m && s.tile_n == n &&
           s.lane_axis == axis_m && s.lane_axis_n == axis_n && !s.tile_k && !s.output_block &&
           !s.reduction_chunk && !s.reduction_blocks;
  };
  auto mm = [&](std::vector<int> a, std::vector<int> b, ScheduleMode mode = ScheduleMode::Default) {
    return compute(plan(matmul(filled(a), filled(b)), mode), Op::MATMUL);
  };
  check(is(mm({1024, 8}, {8, 1024}), 8, 4, 0, 1), "a matmul takes 8 rows by 4 columns");
  check(is(mm({3, 512, 8}, {8, 512}), 8, 4, 1, 2), "a batched matmul blocks its last two axes");
  check(is(mm({1022, 8}, {8, 1026}), 2, 2, 0, 1), "lanes halve until they divide each axis");
  check(is(mm({1023, 8}, {8, 1024}), 1, 4, 0, 1), "an odd axis takes no lanes");
  check(mm({1023, 8}, {8, 1025}).kind == ScheduleKind::Scalar, "two odd axes stay scalar");
  // 2^17 outputs: 8x4 would leave 2^12 invocations, 2x4 leaves 2^14.
  check(is(mm({512, 8}, {8, 256}), 2, 4, 0, 1), "a small matmul takes fewer lanes");
  check(mm({64, 8}, {8, 64}).kind == ScheduleKind::Scalar, "a matmul under 2^15 outputs stays scalar");
  check(mm({1024}, {1024, 1024}).kind == ScheduleKind::Scalar, "a vector matmul stays scalar");
  check(mm({1024, 8}, {8, 1024}, ScheduleMode::Baseline).kind == ScheduleKind::Scalar,
        "Baseline keeps a scalar matmul");

  auto x = filled({2, 8, 128, 128}), w = filled({16, 8, 3, 3});
  const auto conv = plan(nn::conv2d(x, w, nullptr, 1, 1));
  check(is(compute(conv, Op::REDUCE), 8, 4, 1, 3), "a convolution blocks output channels by columns");
  check(is(compute(plan(nn::conv2d(filled({2, 8, 64, 64}), w, nullptr, 1, 1)), Op::REDUCE), 2, 4, 1, 3),
        "a small convolution takes fewer lanes");
  check(compute(plan(nn::conv2d(x, w, nullptr, 1, 1), ScheduleMode::Baseline), Op::REDUCE).kind ==
            ScheduleKind::Scalar,
        "Baseline keeps a scalar convolution");
  // Rows of 2048 terms are contiguous, so they keep the workgroup tree.
  check(compute(plan(sum(filled({64, 2048}) * filled({64, 2048}), {1})), Op::REDUCE).kind ==
            ScheduleKind::WgslTreeReduction,
        "a contiguous sum of a product keeps its tree");
  check(compute(plan((max)(filled({512, 4, 512}) * filled({1, 4, 512}), {1})), Op::REDUCE).kind ==
            ScheduleKind::Scalar,
        "a maximum of a product stays scalar");
  check(is(compute(plan(sum(filled({512, 4, 512}) * filled({1, 4, 1}), {1})), Op::REDUCE), 8, 1, 1, 0),
        "a sum sharing one factor takes lanes along one axis");
}

// A reduction's factor that is broadcast over the outputs is read once per
// output, so WGSL plans store an elementwise value or permute under it; the
// other backends keep their own prologue rules.
static void reread_values() {
  auto stored = [](const TensorPtr &out, genType backend) {
    GenerateOptions options{backend};
    options.schedule = ScheduleMode::Default;
    std::vector<Op> ops;
    const auto g = generate(out, options);
    for (size_t k = 0; k + 1 < g.plan.stages.size(); ++k) ops.push_back(g.plan.stages[k].value->op);
    return ops;
  };
  auto x = filled({2, 8, 16, 16}), w = filled({16, 8, 1, 1});
  using Ops = std::vector<Op>;
  check(stored(nn::conv2d(x, w), genType::WGSL).empty(), "a convolution reads an input in place");
  check(stored(nn::conv2d(x * x, w), genType::WGSL) == Ops{Op::MUL},
        "WGSL stores the product a 1x1 convolution reads 16 times");
  check(stored(nn::conv2d(x * x, w), genType::C).empty(), "C fuses the same product");
  auto t = filled({2, 256, 8});
  check(stored(nn::conv2d(reshape(permute(t + t, {0, 2, 1}), {2, 8, 16, 16}), w), genType::WGSL) ==
            Ops{Op::PERMUTE},
        "WGSL stores a re-read permute, with the sum under it");
  check(stored(sum(x * x, {1}), genType::WGSL).empty(), "a product read once stays fused");
}

// An explicit plan may put any legal block on a matmul or reduction stage;
// every other use is rejected, by validate_plan and by the renderer.
static void block_plans() {
  GenerateOptions options{genType::WGSL};
  auto fixture = [&] { return generate(matmul(filled({3, 12, 5}), filled({5, 8})) + filled({8}), options); };
  using SK = ScheduleKind;
  auto with = [&](const StageSchedule &schedule) {
    auto g = fixture();
    g.plan.stages.at(0).schedule = schedule;
    return g;
  };
  const StageSchedule good[] = {
      {SK::WgslOutputBlock, 4, 8, 0, 0, 0, 0, 1, 2}, {SK::WgslOutputBlock, 1, 2, 0, 0, 0, 0, 0, 2},
      {SK::WgslOutputBlock, 2, 1, 0, 0, 0, 0, 1, 0}, {SK::WgslOutputBlock, 1, 4, 0, 0, 0, 0, 0, 1},
      {SK::WgslOutputBlock, 2, 2, 0, 0, 0, 0, 1, 2},
  };
  for (const auto &schedule : good) {
    auto g = with(schedule);
    validate_plan(g.plan, genType::WGSL);
    const auto code = generate_wgsl(g.plan, g.kernel_name);
    g.source = code.source;
    g.launches = code.launches;
    check_bindings(g, "explicit block");
    check(g.launches.at(0).grid_x == (3 * 12 * 8 / (schedule.tile_m * schedule.tile_n) + 255) / 256,
          "an explicit block's workgroups");
  }
  const std::pair<const char *, StageSchedule> bad[] = {
      {"a tile depth", {SK::WgslOutputBlock, 4, 8, 16, 0, 0, 0, 1, 2}},
      {"an output block", {SK::WgslOutputBlock, 4, 8, 0, 4, 0, 0, 1, 2}},
      {"a reduction chunk", {SK::WgslOutputBlock, 4, 8, 0, 0, 64, 0, 1, 2}},
      {"a block split", {SK::WgslOutputBlock, 4, 8, 0, 0, 0, 2, 1, 2}},
      {"one lane", {SK::WgslOutputBlock, 1, 1, 0, 0, 0, 0, 0, 0}},
      {"3 lanes", {SK::WgslOutputBlock, 3, 8, 0, 0, 0, 0, 1, 2}},
      {"16 lanes", {SK::WgslOutputBlock, 4, 16, 0, 0, 0, 0, 1, 2}},
      {"negative lanes", {SK::WgslOutputBlock, -4, 8, 0, 0, 0, 0, 1, 2}},
      {"lanes that do not divide the axis", {SK::WgslOutputBlock, 8, 8, 0, 0, 0, 0, 1, 2}},
      {"an axis past the rank", {SK::WgslOutputBlock, 4, 8, 0, 0, 0, 0, 1, 3}},
      {"a negative axis", {SK::WgslOutputBlock, 4, 8, 0, 0, 0, 0, -1, 2}},
      {"axes out of order", {SK::WgslOutputBlock, 8, 4, 0, 0, 0, 0, 2, 1}},
      {"one axis twice", {SK::WgslOutputBlock, 2, 4, 0, 0, 0, 0, 2, 2}},
      {"an axis for no lanes", {SK::WgslOutputBlock, 1, 8, 0, 0, 0, 0, 1, 2}},
      {"a second axis for no lanes", {SK::WgslOutputBlock, 4, 1, 0, 0, 0, 0, 1, 2}},
      {"a scalar stage with a second lane axis", {SK::Scalar, 0, 0, 0, 0, 0, 0, 0, 1}},
  };
  for (const auto &[name, schedule] : bad) {
    const auto g = with(schedule);
    rejects<std::invalid_argument>([&] { validate_plan(g.plan, genType::WGSL); }, std::string("a block with ") + name);
    rejects<std::invalid_argument>([&] { generate_wgsl(g.plan, g.kernel_name); },
                                   std::string("the renderer on a block with ") + name);
  }
  // Only a matmul or a reduction has an accumulation for lanes to share.
  auto ids = tensor({4}, {0, 1, 2, 3});
  for (const auto &out : {filled({8, 8}) * filled({8, 8}), gather(filled({8, 8}), ids, 0)}) {
    auto g = generate(out, options);
    g.plan.stages.at(0).schedule = {SK::WgslOutputBlock, 2, 2, 0, 0, 0, 0, 0, 1};
    rejects<std::invalid_argument>([&] { validate_plan(g.plan, genType::WGSL); },
                                   "a block on a stage without a matmul or reduction");
  }
  GenerateOptions c{genType::C};
  auto on_c = generate(matmul(filled({8, 5}), filled({5, 8})), c);
  on_c.plan.stages.at(0).schedule = {SK::WgslOutputBlock, 4, 4, 0, 0, 0, 0, 0, 1};
  rejects<std::invalid_argument>([&] { validate_plan(on_c.plan, genType::C); }, "a WGSL block on C");
}

static void constants() {
  auto x = tensor({3}, {1, 2, 3});
  const float inf = std::numeric_limits<float>::infinity();
  auto g = generate(maximum(x, tensor(-inf)) + tensor(0.5f), {genType::WGSL});
  // A constant expression may not be or compute an infinity, so every float
  // constant is a runtime value.
  check(g.source.find("f32_bits(0xff800000u)") != std::string::npos, "negative infinity is a runtime value");
  check(g.source.find("f32_bits(0x3f000000u)") != std::string::npos, "finite constants keep their bits");
  check(g.source.find("bitcast<f32>(0x") == std::string::npos, "no constant-expression float");
  rejects([&] { generate(x * tensor(2.0f), {genType::WGSL, "_"}); }, "kernel name '_'");
  // WGSL rejects a bitcast of a negative abstract integer, which a padded read
  // at a constant coordinate would make, so every bitcast<u32> takes a name.
  auto corner = generate(slice(pad(tensor({1}, {42}), {{1, 0}}, -1.0f), 0, 0, 1), {genType::WGSL});
  size_t bitcasts = 0;
  for (size_t at = corner.source.find("bitcast<u32>("); at != std::string::npos;
       at = corner.source.find("bitcast<u32>(", at + 1), bitcasts++) {
    const char next = corner.source[at + std::string("bitcast<u32>(").size()];
    check(std::isalpha(static_cast<unsigned char>(next)) || next == '_',
          "a pad bound bitcasts a named i32, not a constant expression");
  }
  check(bitcasts > 0, "the constant-coordinate pad tests its bound");
}

static void helpers() {
  auto x = tensor({4}, {-2, -0.5f, 0.5f, 2});
  auto g = generate(erf(x) + sin(x) + cos(x) + tanh(x) + pow(x, tensor(3.0f)), {genType::WGSL});
  for (const char *helper : {"fn erf_f32(", "fn trig_f32(", "fn pow_f32(",
                             "fn f32_bits("})
    check(g.source.find(helper) != std::string::npos, std::string("defines ") + helper);
  auto plain = generate(x * tensor(2.0f), {genType::WGSL});
  check(plain.source.find("fn erf_f32(") == std::string::npos, "unused helpers are omitted");
}

static void devices() {
  CompileOptions c_on_webgpu{Device::webgpu()};
  c_on_webgpu.backend = Backend::C;
  rejects<std::invalid_argument>([&] { Kernel::compile(tensor({1}, {1}) * tensor(2.0f), c_on_webgpu); },
                                 "C on a WebGPU device");
}

int main() {
  try {
    numeric_corpus();
    tree_schedules();
    block_schedules();
    reread_values();
    block_plans();
    constants();
    helpers();
    devices();
    std::cout << "webgpu source tests passed: " << checks << " checks\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
