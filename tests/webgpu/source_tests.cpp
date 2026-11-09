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
      check(launch.block_x == wgsl_workgroup_size, stage + " workgroup size");
      check(launch.grid_x == (launch.output_numel + wgsl_workgroup_size - 1) / wgsl_workgroup_size,
            stage + " one invocation per output");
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
