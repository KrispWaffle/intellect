// Plans every shared test graph for WGSL under both schedules and prints one
// line per plan: name, schedule, stages, launches, widest binding count.
// With --time, also runs each named plan on Dawn (adapter 0) and prints its
// median microseconds per run and its largest error against the CPU, from a
// run after the timed ones whose host and device outputs hold NaN. Exits 1 when a plan
// fails, mismatches the CPU, or a named plan is missing.
//   sweep.cpp                 list every plan
//   sweep.cpp --time NAMES... time the plans whose "name|schedule" key is listed
#include "intellect.hpp"
#include "backends/webgpu/runtime_test.hpp"
#include "../../tests/support/numeric_cases.cpp"
#include "../../tests/support/schedule_cases.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <set>

namespace {
struct Graph {
  std::string name;
  TensorPtr root;
};

TensorPtr random(std::vector<int> shape, float scale = 1.0f) { return nn::normal(std::move(shape), 0.0f, scale); }

void add_numeric(std::vector<Graph> &out, const NumericCase &c) {
  Tensors inputs;
  for (const auto &h : c.inputs) inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
  out.push_back({c.name, c.build(inputs)});
}

void add_gradients(std::vector<Graph> &out, const std::string &name, const TensorPtr &loss,
                   const std::vector<TensorPtr> &parameters) {
  const auto grads = gradients(loss, parameters);
  for (size_t i = 0; i < grads.size(); ++i) out.push_back({name + " grad " + std::to_string(i), grads[i]});
}

std::vector<Graph> graphs() {
  std::vector<Graph> out;
  for (const auto &c : numeric_cases()) add_numeric(out, c);
  for (const auto &c : schedule_cases()) add_numeric(out, c.numeric);
  for (const auto &c : strict_schedule_cases()) add_numeric(out, c.numeric);
  for (const auto &c : lane_cases()) add_numeric(out, c.numeric);
  for (const auto &c : one_output_cases()) add_numeric(out, c.numeric);

  {
    auto x = random({16, 32}), w1 = random({32, 64}, 0.2f), b1 = random({64}), w2 = random({64, 10}, 0.2f),
         t = random({16, 10});
    add_gradients(out, "mlp", nn::mse_loss(matmul(relu(matmul(x, w1) + b1), w2), t), {x, w1, b1, w2});
  }
  {
    auto x = random({4, 6, 32}), w = random({32}), b = random({32});
    add_gradients(out, "layer_norm", sum(nn::layer_norm(x, {32}, w, b) * random({4, 6, 32})), {x, w, b});
    add_gradients(out, "rms_norm", sum(nn::rms_norm(x, {32}, w) * random({4, 6, 32})), {x, w});
  }
  {
    auto q = random({2, 8, 16}), k = random({2, 8, 16}), v = random({2, 8, 16});
    auto y = matmul(nn::softmax(matmul(q, permute(k, {0, 2, 1})) * full({}, 0.25f)), v);
    add_gradients(out, "attention", sum(y * random({2, 8, 16})), {q, k, v});
  }
  {
    struct Conv {
      std::vector<int> x, w;
      nn::Size2 stride, padding, dilation;
      int groups;
    };
    int i = 0;
    for (const auto &c : {Conv{{2, 4, 6, 7}, {8, 4, 3, 3}, 1, 1, 1, 1},
                          Conv{{2, 4, 7, 8}, {6, 2, 3, 2}, {2, 3}, {1, 2}, {2, 1}, 2},
                          Conv{{1, 64, 8, 8}, {64, 64, 3, 3}, 1, 1, 1, 1},
                          Conv{{64, 3, 32, 32}, {16, 3, 3, 3}, 1, 1, 1, 1},
                          Conv{{1, 4, 8, 8}, {4, 1, 3, 3}, 3, 1, 1, 4}}) {
      auto x = random(c.x), w = random(c.w, 0.2f), b = random({c.w[0]});
      auto y = nn::conv2d(x, w, b, c.stride, c.padding, c.dilation, c.groups);
      out.push_back({"conv2d " + std::to_string(i), y});
      add_gradients(out, "conv2d " + std::to_string(i), sum(y * y), {x, w, b});
      ++i;
    }
  }
  for (int k : {3, 7}) {
    auto x = random({2, 3, 16, 16});
    auto max = nn::max_pool2d(x, k, 1, k / 2), avg = nn::avg_pool2d(x, k, 1, k / 2);
    const std::string tag = std::to_string(k) + "x" + std::to_string(k);
    out.push_back({"max_pool2d " + tag, max});
    out.push_back({"avg_pool2d " + tag, avg});
    add_gradients(out, "max_pool2d " + tag, sum(max * max), {x});
    add_gradients(out, "avg_pool2d " + tag, sum(avg * avg), {x});
    add_gradients(out, "max_pool2d without y " + tag, sum(max), {x});
  }
  {
    std::vector<TensorPtr> parts;
    for (int i = 0; i < 12; ++i) parts.push_back(random({4, 64}));
    auto x = random({4, 64});
    auto shared = parts[0] * x;
    for (int i = 1; i < 12; ++i) shared = shared + parts[i] * x;
    auto product = parts[0];
    for (int i = 1; i < 9; ++i) product = product * parts[i];
    auto epilogue = matmul(random({4, 4}), parts[0]);
    for (int i = 1; i < 9; ++i) epilogue = epilogue + parts[i];
    auto reduction_epilogue = sum(product, {1}, true);
    for (int i = 0; i < 9; ++i) reduction_epilogue = reduction_epilogue + random({4, 1});
    auto reduced = parts[0];
    for (int i = 1; i < 7; ++i) reduced = reduced * parts[i];
    auto prologue = sum(reduced, {1}, true);
    for (int i = 0; i < 9; ++i) prologue = prologue + random({4, 1});
    auto twice = matmul(random({4, 4}), parts[0]), side = twice;
    for (int i = 1; i < 7; ++i) side = side + parts[i];
    twice = (twice + parts[7]) * side;
    for (int i = 8; i < 11; ++i) twice = twice + parts[i];
    auto sum5 = parts[1];
    for (int i = 2; i < 6; ++i) sum5 = sum5 + parts[i];
    auto reread_side = matmul(random({4, 4}), parts[0]) + sum5 + parts[6] + sum5;
    out.push_back({"binding concat of 12", concat(parts)});
    out.push_back({"binding 12 products with a shared factor", shared});
    out.push_back({"binding a reduction of a product of 9", sum(product, {1})});
    out.push_back({"binding a matmul epilogue reading 9", epilogue});
    out.push_back({"binding a reduction epilogue reading 9", reduction_epilogue});
    out.push_back({"binding a stored prologue under a wide epilogue", prologue});
    out.push_back({"binding a matmul read twice in its epilogue", twice});
    out.push_back({"binding a side value read again past the split", reread_side});
  }
  {
    std::vector<TensorPtr> parts;
    for (int i = 0; i < 12; ++i) parts.push_back(random({1 << 20}));
    auto x = random({1 << 20});
    auto shared = parts[0] * x;
    for (int i = 1; i < 12; ++i) shared = shared + parts[i] * x;
    out.push_back({"large concat of 12 x 1M", concat(parts)});
    out.push_back({"large 12 products with a shared factor x 1M", shared});
  }
  return out;
}

// Uploads the NaN-filled output into the kernel's device output before the
// run, so a dispatch that writes nothing reads back NaN.
struct DevicePoison {
  DevicePoison() { webgpu_detail::test::upload_output_before_run(true); }
  ~DevicePoison() { webgpu_detail::test::upload_output_before_run(false); }
};

const char *mode_name(ScheduleMode mode) { return mode == ScheduleMode::Baseline ? "baseline" : "default"; }

double time_us(const Kernel &kernel, std::span<float> out) {
  for (int i = 0; i < 20; ++i) kernel.run_into(out);
  std::vector<double> samples;
  for (int round = 0; round < 15; ++round) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 50; ++i) kernel.run_into(out);
    samples.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() /
                      50);
  }
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}
}

int main(int argc, char **argv) {
  std::set<std::string> timed;
  size_t found = 0;
  int failures = 0;
  const bool time = argc > 1 && std::string(argv[1]) == "--time";
  for (int i = 2; i < argc; ++i) timed.insert(argv[i]);
  for (const auto &g : graphs())
    for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      const std::string key = g.name + "|" + mode_name(mode);
      if (time && !timed.count(key)) continue;
      try {
        GenerateOptions options{genType::WGSL};
        options.schedule = mode;
        const auto generated = generate(g.root, options);
        size_t widest = 0;
        for (const auto &launch : generated.launches) widest = std::max(widest, launch.read_buffers.size() + 1);
        std::printf("%s\tstages=%zu\tlaunches=%zu\twidest=%zu", key.c_str(), generated.plan.stages.size(),
                    generated.launches.size(), widest);
        if (time) {
          CompileOptions compile{Device::webgpu()};
          compile.graph = GraphCompileOptions{};
          compile.graph->schedule = mode;
          const auto kernel = Kernel::compile(g.root, compile);
          std::vector<float> out(kernel.generated().bindings.back().numel);
          const double us = time_us(kernel, out);
          {
            DevicePoison poison;
            std::fill(out.begin(), out.end(), std::numeric_limits<float>::quiet_NaN());
            kernel.run_into(out);
          }
          const auto want = Kernel::compile(g.root, Device::cpu()).run();
          double error = 0;
          bool matches = out.size() == want.size();
          for (size_t i = 0; matches && i < want.size(); ++i) {
            if (!std::isfinite(want[i])) {
              matches = std::isnan(want[i]) ? std::isnan(out[i]) : out[i] == want[i];
              continue;
            }
            error = std::max(error, std::fabs(double(out[i]) - want[i]) / std::max(1.0, std::fabs(double(want[i]))));
            matches = std::isfinite(out[i]) && error <= 1e-4;
          }
          ++found;
          failures += !matches;
          std::printf("\tus=%.2f\terror=%.3g%s", us, error, matches ? "" : "\tMISMATCH");
        }
        std::printf("\n");
      } catch (const std::exception &e) {
        ++failures;
        std::printf("%s\terror=%s\n", key.c_str(), e.what());
      }
    }
  if (time && found != timed.size()) {
    std::fprintf(stderr, "timed %zu of the %zu named plans\n", found, timed.size());
    return 1;
  }
  return failures ? 1 : 0;
}
