#include "intellect.hpp"
#include "backends/webgpu/render.hpp"
#include "support/check.hpp"
#include "support/numeric_cases.hpp"
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

static size_t count(const std::string &text, const std::string &needle) {
  size_t n = 0;
  for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1)) ++n;
  return n;
}

// Each entry point declares exactly the buffers its launch binds, numbered
// from 0, with only the last writable.
static void check_bindings(const GeneratedKernel &g, const std::string &name) {
  check(g.backend == genType::WGSL, name + " backend");
  // Empty stages have no launch.
  check(g.launches.size() <= g.plan.stages.size(), name + " at most one launch per stage");
  for (size_t k = 0; k < g.launches.size(); ++k) {
    const auto &launch = g.launches[k];
    const std::string stage = name + " stage " + std::to_string(k);
    check(launch.output_numel > 0, stage + " has outputs");
    check(launch.entry_name == stage_name(g.kernel_name, k), stage + " entry name");
    check(count(g.source, "fn " + launch.entry_name + "(") == 1, stage + " defines its entry once");
    const auto bindings = wgsl_stage_bindings(launch);
    const std::string prefix = "> s" + std::to_string(k) + "_";
    check(count(g.source, prefix) == bindings.size(), stage + " declares each binding");
    for (size_t b = 0; b < bindings.size(); ++b) {
      const bool written = b + 1 == bindings.size();
      std::ostringstream declaration;
      declaration << "@group(0) @binding(" << b << ") var<storage, " << (written ? "read_write" : "read")
                  << prefix;
      check(g.source.find(declaration.str()) != std::string::npos, stage + " binding " + std::to_string(b));
    }
    check(launch.block_x == wgsl_workgroup_size, stage + " workgroup size");
    check(launch.grid_x == (launch.output_numel + wgsl_workgroup_size - 1) / wgsl_workgroup_size,
          stage + " one invocation per output");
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

static void constants() {
  auto x = tensor({3}, {1, 2, 3});
  const float inf = std::numeric_limits<float>::infinity();
  auto g = generate(maximum(x, tensor(-inf)) + tensor(0.5f), {genType::WGSL});
  // A constant expression may not be infinite, so infinity is a runtime value.
  check(g.source.find("f32_bits(0xff800000u)") != std::string::npos, "negative infinity is a runtime value");
  check(g.source.find("bitcast<f32>(0x3f000000u)") != std::string::npos, "finite constants keep their bits");
  check(g.source.find("bitcast<f32>(0xff800000u)") == std::string::npos, "no constant-expression infinity");
  rejects([&] { generate(x * tensor(2.0f), {genType::WGSL, "_"}); }, "kernel name '_'");
}

static void helpers() {
  auto x = tensor({4}, {-2, -0.5f, 0.5f, 2});
  auto g = generate(erf(x) + sin(x) + cos(x) + tanh(x) + pow(x, tensor(3.0f)), {genType::WGSL});
  for (const char *helper : {"fn erf_f32(", "fn trig_f32(", "fn tanh_f32(", "fn pow_f32(",
                             "fn f32_bits("})
    check(g.source.find(helper) != std::string::npos, std::string("defines ") + helper);
  auto plain = generate(x * tensor(2.0f), {genType::WGSL});
  check(plain.source.find("fn erf_f32(") == std::string::npos, "unused helpers are omitted");
}

static void devices() {
  check(Device::parse("cpu") == Device::cpu(), "parse cpu");
  check(Device::parse("cuda") == Device::cuda(0), "parse cuda");
  check(Device::parse("cuda:2") == Device::cuda(2), "parse cuda:2");
  check(Device::parse("webgpu") == Device::webgpu(0), "parse webgpu");
  check(Device::parse("webgpu:1") == Device::webgpu(1), "parse webgpu:1");
  for (const char *bad : {"", "gpu", "webgpu:", "webgpu:-1", "webgpu:1x", "cuda:", "CPU"})
    rejects<std::invalid_argument>([&] { Device::parse(bad); }, std::string("device '") + bad + "'");
  CompileOptions c_on_webgpu{Device::webgpu()};
  c_on_webgpu.backend = Backend::C;
  rejects<std::invalid_argument>([&] { Kernel::compile(tensor({1}, {1}) * tensor(2.0f), c_on_webgpu); },
                                 "C on a WebGPU device");
}

int main() {
  try {
    numeric_corpus();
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
