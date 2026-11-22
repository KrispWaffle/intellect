//   intellect stages.cpp --label NAME --compiler PATH --threads T --rounds N
#include "intellect.hpp"
#include "../../examples/training/transformer.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double median_us(const std::function<void()> &call) {
  call();
  std::vector<double> t;
  for (int i = 0; i < 15; i++) {
    const auto start = Clock::now();
    call();
    t.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
  }
  std::nth_element(t.begin(), t.begin() + 7, t.end());
  return t[7];
}

std::vector<float> ramp(size_t n, float lo, float hi) {
  std::vector<float> v(n);
  for (size_t i = 0; i < n; i++) v[i] = lo + (hi - lo) * static_cast<float>((i * 7919) % n) / static_cast<float>(n);
  return v;
}

void check_close(const std::vector<float> &got, const std::vector<double> &want, const std::string &what) {
  for (size_t i = 0; i < got.size(); i++)
    if (!(std::fabs(got[i] - want[i]) <= 1e-5 * std::max(1.0, std::fabs(want[i]))))
      throw std::runtime_error(what + ": element " + std::to_string(i) + " is " + std::to_string(got[i]) +
                               ", expected " + std::to_string(want[i]));
}

struct Elementwise {
  const char *name;
  TensorPtr (*op)(const TensorPtr &);
  double (*reference)(double);
};

}

int main(int argc, char **argv) {
  try {
    std::string label, compiler;
    int rounds = 0, threads = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
      const std::string flag = argv[i], value = argv[i + 1];
      if (flag == "--label") label = value;
      else if (flag == "--compiler") compiler = value;
      else if (flag == "--threads") threads = std::stoi(value);
      else if (flag == "--rounds") rounds = std::stoi(value);
      else throw std::runtime_error("unknown flag " + flag);
    }
    if (label.empty() || compiler.empty() || rounds < 1) throw std::runtime_error("usage: see the header");
    set_cpu_threads(static_cast<unsigned>(threads));
    CompileOptions options;
    options.native.compiler = compiler;
    options.native.compile_cache_directory.clear();

    std::vector<std::pair<std::string, std::function<double()>>> workloads;
    const int rows = 256, cols = 1024;
    const auto x = ramp(static_cast<size_t>(rows) * cols, -8.0f, 8.0f);
    for (bool log : {false, true}) {
      auto kernel = std::make_shared<JitKernel>(JitKernel::compile(
          log ? nn::log_softmax(tensor({rows, cols}, x), 1) : nn::softmax(tensor({rows, cols}, x), 1), {},
          options.native));
      std::vector<double> want(x.size());
      for (int r = 0; r < rows; r++) {
        double m = -INFINITY, s = 0;
        for (int c = 0; c < cols; c++) m = std::max(m, static_cast<double>(x[r * cols + c]));
        for (int c = 0; c < cols; c++) s += std::exp(x[r * cols + c] - m);
        for (int c = 0; c < cols; c++)
          want[r * cols + c] = log ? x[r * cols + c] - m - std::log(s) : std::exp(x[r * cols + c] - m) / s;
      }
      const std::string name = log ? "log_softmax" : "softmax";
      workloads.push_back({name, [kernel, want, name] {
                             std::vector<float> out(want.size(), std::nanf(""));
                             kernel->run_into(out);
                             check_close(out, want, name);
                             return median_us([&] { kernel->run_into(out); });
                           }});
    }
    const Elementwise elementwise[] = {
        {"gelu", nn::gelu, [](double v) { return 0.5 * v * (1 + std::erf(v / std::sqrt(2.0))); }},
        {"gelu_tanh", nn::gelu_tanh,
         [](double v) { return 0.5 * v * (1 + std::tanh(std::sqrt(2 / M_PI) * (v + 0.044715 * v * v * v))); }},
        {"silu", nn::silu, [](double v) { return v / (1 + std::exp(-v)); }},
    };
    for (const auto &e : elementwise) {
      auto kernel = std::make_shared<JitKernel>(
          JitKernel::compile(e.op(tensor({static_cast<int>(x.size())}, x)), {}, options.native));
      std::vector<double> want(x.size());
      for (size_t i = 0; i < x.size(); i++) want[i] = e.reference(x[i]);
      const std::string name = e.name;
      workloads.push_back({name, [kernel, want, name] {
                             std::vector<float> out(want.size(), std::nanf(""));
                             kernel->run_into(out);
                             check_close(out, want, name);
                             return median_us([&] { kernel->run_into(out); });
                           }});
    }

    transformer::Config config;
    config.context = 64;
    config.width = 128;
    config.heads = 4;
    config.layers = 2;
    nn::manual_seed(7);
    auto model = std::make_shared<transformer::Transformer>(30, config);
    auto tokens = zeros({1, config.context}), targets = zeros({1, config.context});
    for (int t = 0; t < config.context; ++t) {
      tokens->values()[t] = float((t * 7) % 30);
      targets->values()[t] = float((t * 7 + 3) % 30);
    }
    const auto logits = model->forward(reshape(tokens, {config.context}));
    const auto loss = nn::sparse_categorical_crossentropy(logits, reshape(targets, {config.context}));
    auto forward = std::make_shared<JitKernel>(JitKernel::compile(logits, {}, options.native));
    workloads.push_back({"transformer_forward", [forward] {
                           std::vector<float> out(forward->generated().bindings.back().numel, std::nanf(""));
                           forward->run_into(out);
                           for (float v : out)
                             if (!std::isfinite(v)) throw std::runtime_error("forward left an output unwritten");
                           return median_us([&] { forward->run_into(out); });
                         }});
    auto optimizer = std::make_shared<nn::Adam>(model->parameters(), 0.002f);
    auto step = std::make_shared<decltype(optimizer->compile(loss, options))>(optimizer->compile(loss, options));
    workloads.push_back({"transformer_adam_step", [step, model] {
                           const float before = model->parameters()[0]->values()[0];
                           if (!std::isfinite((*step)())) throw std::runtime_error("the step's loss is not finite");
                           if (model->parameters()[0]->values()[0] == before)
                             throw std::runtime_error("the step changed no parameter");
                           return median_us([&] { (*step)(); });
                         }});

    std::cout << "label,workload,round,us\n";
    for (int round = 0; round < rounds; round++)
      for (const auto &[name, run] : workloads)
        std::cout << label << ',' << name << ',' << round << ',' << run() << std::endl;
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "stages: " << e.what() << '\n';
    return 1;
  }
}
