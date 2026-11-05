#include "intellect.hpp"
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace {
using TensorPtr = std::shared_ptr<Tensor>;
struct Input {
  std::vector<int> shape;
  std::vector<float> values;
  bool differentiable;
};
struct Case {
  std::string name;
  std::vector<Input> inputs;
  std::function<TensorPtr(const std::vector<TensorPtr> &)> build;
};

std::vector<float> inexact_values(size_t n, unsigned seed) {
  std::vector<float> v(n);
  for (float &x : v) {
    seed = seed * 1103515245u + 12345u;
    x = static_cast<float>(static_cast<int>(seed >> 16 & 0x7ffu) - 1024) / 1792.0f;
  }
  return v;
}
Input random(std::vector<int> shape, unsigned seed) {
  auto n = static_cast<size_t>(checked_numel(shape));
  return {std::move(shape), inexact_values(n, seed), true};
}
Input spread(std::vector<float> specials, size_t n, unsigned seed, float scale) {
  for (float v : inexact_values(n, seed))
    specials.push_back(v * scale * (1792.0f / 1024.0f));
  int count = static_cast<int>(specials.size());
  return {{count}, std::move(specials), true};
}
// PyTorch rejects ids outside the table, so these hold valid ids only; the
// shared numeric cases cover invalid ids against the host reference.
Input ids(std::vector<int> shape, std::vector<float> v) { return {std::move(shape), std::move(v), false}; }
Input edge_rows() {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  return {{10, 3}, {-inf,  -inf,  -inf,
                   1,     inf,   2,
                   inf,   inf,   0,
                   1,     nan,   2,
                   -inf,  0,     1,
                   -0.0f, 0,     -0.0f,
                   1000,  1000,  -1000,
                   -inf,  inf,   0,
                   0.5f,  -1.25f, 3,
                   1000,  inf,   FLT_MAX}, true};
}

std::vector<Case> cases() {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> large = {-inf, -FLT_MAX, -1e4f, -88.8f, -20.0f, -0.0f, 0.0f, 1e-8f,
                                    20.0f, 88.8f, 1e4f, FLT_MAX, inf, nan};
  // Without +-FLT_MAX, whose float32 square overflows: gelu_tanh's gradient is
  // NaN there and the float64 reference is finite. Its float32 gradient error
  // peaks near -5.15625.
  const std::vector<float> gelu_large = {-inf, -1e4f, -88.8f, -20.0f, -5.15625f, -0.0f, 0.0f,
                                         1e-8f, 20.0f, 88.8f, 1e4f, inf, nan};
  const std::vector<float> at_bounds = {-inf, -1.0f, -0.5f, -0.0f, 0.0f, 1.0f, 2.0f, inf, nan};
  return {
      {"gather", {random({6, 4}, 1), ids({9}, {0, 5, 2, 2, 1, 3, -0.0f, 4, 2})},
       [](const auto &t) { return gather(t[0], t[1]); }},
      {"gather_middle_axis", {random({2, 5, 3}, 2), ids({2, 3}, {4, 0, 0, 3, 1, 4})},
       [](const auto &t) { return gather(t[0], t[1], 1); }},
      {"softmax", {random({5, 7}, 3)}, [](const auto &t) { return nn::softmax(t[0]); }},
      {"softmax_middle_axis", {random({2, 3, 4}, 4)}, [](const auto &t) { return nn::softmax(t[0], 1); }},
      {"softmax_edges", {edge_rows()}, [](const auto &t) { return nn::softmax(t[0]); }},
      {"softmax_empty_axis", {random({2, 0}, 5)}, [](const auto &t) { return nn::softmax(t[0]); }},
      {"log_softmax", {random({5, 7}, 6)}, [](const auto &t) { return nn::log_softmax(t[0]); }},
      {"log_softmax_axis0", {random({4, 6}, 7)}, [](const auto &t) { return nn::log_softmax(t[0], 0); }},
      {"log_softmax_edges", {edge_rows()}, [](const auto &t) { return nn::log_softmax(t[0]); }},
      {"logsumexp", {random({5, 7}, 8)}, [](const auto &t) { return nn::logsumexp(t[0]); }},
      {"logsumexp_axis0_keepdims", {random({4, 6}, 9)},
       [](const auto &t) { return nn::logsumexp(t[0], 0, true); }},
      {"logsumexp_edges", {edge_rows()}, [](const auto &t) { return nn::logsumexp(t[0]); }},
      {"logsumexp_empty_axis", {random({2, 0}, 10)}, [](const auto &t) { return nn::logsumexp(t[0]); }},
      {"abs", {spread(at_bounds, 24, 11, 4.0f)}, [](const auto &t) { return abs(t[0]); }},
      {"clamp", {spread(at_bounds, 24, 12, 2.0f)}, [](const auto &t) { return clamp(t[0], -0.5f, 1.0f); }},
      {"clamp_zero_bound", {spread(at_bounds, 24, 13, 2.0f)},
       [](const auto &t) { return clamp(t[0], 0.0f, 1.0f); }},
      {"tanh", {spread(large, 40, 14, 6.0f)}, [](const auto &t) { return tanh(t[0]); }},
      {"erf", {spread(large, 40, 18, 4.0f)}, [](const auto &t) { return erf(t[0]); }},
      {"sigmoid", {spread(large, 40, 15, 12.0f)}, [](const auto &t) { return nn::sigmoid(t[0]); }},
      {"silu", {spread(large, 40, 16, 12.0f)}, [](const auto &t) { return nn::silu(t[0]); }},
      {"gelu_tanh", {spread(gelu_large, 40, 17, 6.0f)}, [](const auto &t) { return nn::gelu_tanh(t[0]); }},
      {"gelu", {spread(large, 40, 19, 6.0f)}, [](const auto &t) { return nn::gelu(t[0]); }},
      {"leaky_relu", {spread(large, 24, 20, 4.0f)}, [](const auto &t) { return nn::leaky_relu(t[0]); }},
      {"leaky_relu_zero_slope", {spread(large, 24, 21, 4.0f)},
       [](const auto &t) { return nn::leaky_relu(t[0], 0.0f); }},
  };
}

// NaN and Infinity are not JSON, but Python's json module reads them.
void print(const std::vector<float> &v) {
  std::printf("[");
  for (size_t i = 0; i < v.size(); i++) {
    std::printf("%s", i ? ", " : "");
    if (std::isnan(v[i]))
      std::printf("NaN");
    else if (std::isinf(v[i]))
      std::printf("%sInfinity", v[i] < 0 ? "-" : "");
    else
      std::printf("%.9g", v[i]);
  }
  std::printf("]");
}
void print(const std::vector<int> &v) {
  std::printf("[");
  for (size_t i = 0; i < v.size(); i++)
    std::printf("%s%d", i ? ", " : "", v[i]);
  std::printf("]");
}
} // namespace

int main(int argc, char **argv) try {
  CompileOptions options{Device::cpu()};
  options.native.work_root = std::filesystem::temp_directory_path() / "intellect-pytorch-cases";
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (i + 1 < argc && a == "--work-root")
      options.native.work_root = argv[++i];
    else if (i + 1 < argc && a == "--cc")
      options.native.compiler = argv[++i];
    else {
      std::fprintf(stderr, "usage: intellect_pytorch_cases [--work-root DIR] [--cc CC]\n");
      return 2;
    }
  }
  std::filesystem::create_directories(options.native.work_root);
  auto run = [&](const TensorPtr &e) { return Kernel::compile(e, options).run(); };
  auto all = cases();
  std::printf("{\"cases\": [");
  for (size_t c = 0; c < all.size(); c++) {
    const auto &k = all[c];
    std::vector<TensorPtr> inputs, wanted;
    for (const auto &input : k.inputs) {
      inputs.push_back(tensor(input.shape, input.values));
      if (input.differentiable)
        wanted.push_back(inputs.back());
    }
    auto out = k.build(inputs);
    auto upstream = inexact_values(static_cast<size_t>(out->numel), 100 + static_cast<unsigned>(c));
    auto grads = gradients(sum(out * tensor(out->shape, upstream)), wanted);
    std::printf("%s\n{\"name\": \"%s\", \"inputs\": [", c ? "," : "", k.name.c_str());
    for (size_t i = 0; i < k.inputs.size(); i++) {
      std::printf("%s{\"shape\": ", i ? ", " : "");
      print(k.inputs[i].shape);
      std::printf(", \"differentiable\": %s, \"values\": ", k.inputs[i].differentiable ? "true" : "false");
      print(k.inputs[i].values);
      std::printf("}");
    }
    std::printf("],\n \"forward\": ");
    print(run(out));
    std::printf(",\n \"upstream\": ");
    print(upstream);
    std::printf(",\n \"gradients\": [");
    for (size_t g = 0; g < grads.size(); g++) {
      std::printf("%s", g ? ", " : "");
      print(run(grads[g]));
    }
    std::printf("]}");
  }
  std::printf("]}\n");
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "intellect_pytorch_cases: %s\n", e.what());
  return 1;
}
