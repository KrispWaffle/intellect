#ifndef STORE_OR_RECOMPUTE_CASES_HPP
#define STORE_OR_RECOMPUTE_CASES_HPP
#include "intellect.hpp"
#include "../../tests/support/numeric_cases.cpp"
#include "../../tests/support/schedule_cases.hpp"

namespace store_or_recompute {
using Graph = std::function<TensorPtr()>;

inline std::vector<std::pair<std::string, Graph>> model_gradients() {
  std::vector<std::pair<std::string, Graph>> result;
  auto both = [&](const std::string &name, std::function<std::pair<TensorPtr, Tensors>()> build) {
    result.push_back({name + ":forward", [=] { return build().first; }});
    const size_t count = build().second.size();
    for (size_t i = 0; i < count; i++)
      result.push_back({name + ":grad" + std::to_string(i), [=] {
                          auto [loss, parameters] = build();
                          return gradients(loss, {parameters[i]})[0];
                        }});
  };
  auto ramp = [](std::vector<int> shape, float scale) {
    std::vector<float> values(checked_numel(shape));
    for (size_t i = 0; i < values.size(); i++)
      values[i] = scale * static_cast<float>(static_cast<int>(i * 7919 % 23) - 11) / 11.0f;
    return std::make_shared<Tensor>(shape, values);
  };
  for (int k : {3, 7}) {
    const std::string size = std::to_string(k) + "x" + std::to_string(k);
    both("model/max_pool2d_" + size, [=] {
      auto x = ramp({2, 3, 16, 16}, 1.0f);
      auto y = nn::max_pool2d(x, k, 1, k / 2);
      return std::pair{sum(y * y), Tensors{x}};
    });
    both("model/max_pool2d_sum_" + size, [=] {
      auto x = ramp({2, 3, 16, 16}, 1.0f);
      return std::pair{sum(nn::max_pool2d(x, k, 1, k / 2)), Tensors{x}};
    });
    both("model/avg_pool2d_" + size, [=] {
      auto x = ramp({2, 3, 16, 16}, 1.0f);
      auto y = nn::avg_pool2d(x, k, 1, k / 2);
      return std::pair{sum(y * y), Tensors{x}};
    });
  }
  both("model/max_pool2d_2x2_stride2", [=] {
    auto x = ramp({4, 8, 32, 32}, 1.0f);
    auto y = nn::max_pool2d(x, 2);
    return std::pair{sum(y * y), Tensors{x}};
  });
  both("model/conv_pool", [=] {
    auto x = ramp({2, 4, 16, 16}, 1.0f), w = ramp({8, 4, 3, 3}, 0.2f);
    auto y = nn::max_pool2d(relu(nn::conv2d(x, w, nullptr, 1, 1)), 2);
    return std::pair{sum(y * y), Tensors{x, w}};
  });
  both("model/conv2d_3x3", [=] {
    auto x = ramp({2, 4, 16, 16}, 1.0f), w = ramp({8, 4, 3, 3}, 0.2f), b = ramp({8}, 0.1f);
    auto y = nn::conv2d(x, w, b, 1, 1);
    return std::pair{sum(y * y), Tensors{x, w, b}};
  });
  both("model/mlp", [=] {
    auto x = ramp({32, 64}, 1.0f), w1 = ramp({64, 128}, 0.1f), w2 = ramp({128, 16}, 0.1f),
         t = ramp({32, 16}, 1.0f);
    return std::pair{nn::mse_loss(matmul(relu(matmul(x, w1)), w2), t), Tensors{x, w1, w2}};
  });
  both("model/gelu_mlp_layer_norm", [=] {
    auto x = ramp({16, 64}, 1.0f), g = ramp({64}, 1.0f), w1 = ramp({64, 256}, 0.1f),
         w2 = ramp({256, 64}, 0.1f);
    auto h = nn::layer_norm(x, {64}, g);
    return std::pair{sum(x + matmul(nn::gelu(matmul(h, w1)), w2)), Tensors{x, g, w1, w2}};
  });
  both("model/attention", [=] {
    auto x = ramp({2, 16, 32}, 1.0f), wq = ramp({32, 32}, 0.1f), wk = ramp({32, 32}, 0.1f),
         wv = ramp({32, 32}, 0.1f);
    auto q = matmul(x, wq), kk = matmul(x, wk), v = matmul(x, wv);
    auto p = nn::softmax(matmul(q, transpose(kk, 1, 2)) * tensor(0.17677669f), -1);
    auto y = matmul(p, v);
    return std::pair{sum(y * y), Tensors{x, wq, wk, wv}};
  });
  both("model/cross_entropy", [=] {
    auto logits = ramp({8, 10}, 2.0f), w = ramp({10, 10}, 0.3f), target = nn::softmax(ramp({8, 10}, 1.0f));
    return std::pair{nn::cross_entropy(matmul(logits, w), target), Tensors{logits, w}};
  });
  both("model/sparse_cross_entropy", [=] {
    auto logits = ramp({8, 10}, 2.0f), w = ramp({10, 10}, 0.3f);
    std::vector<float> labels{0, 3, 9, 1, 2, 5, 7, 4};
    return std::pair{nn::sparse_categorical_crossentropy(matmul(logits, w),
                                                         std::make_shared<Tensor>(std::vector<int>{8}, labels)),
                     Tensors{logits, w}};
  });
  for (auto [rows, hidden] : {std::pair{64, 256}, std::pair{2048, 8192}}) {
    const std::string size = std::to_string(rows) + "x" + std::to_string(hidden);
    both("model/decode_mlp_" + size, [=] {
      auto h = ramp({1, rows}, 1.0f), wg = ramp({hidden, rows}, 0.05f), wu = ramp({hidden, rows}, 0.05f),
           wd = ramp({rows, hidden}, 0.05f);
      auto m = nn::silu(sum(wg * h, {1})) * sum(wu * h, {1});
      auto y = sum(wd * reshape(m, {1, hidden}), {1});
      return std::pair{sum(y * y), Tensors{h, wg, wu, wd}};
    });
    both("model/decode_mlp_rms_" + size, [=] {
      auto x = ramp({1, rows}, 1.0f), g = ramp({rows}, 1.0f), wg = ramp({hidden, rows}, 0.05f),
           wu = ramp({hidden, rows}, 0.05f), wd = ramp({rows, hidden}, 0.05f);
      auto h = nn::rms_norm(x, {rows}, g);
      auto m = nn::silu(sum(wg * h, {1})) * sum(wu * h, {1});
      auto y = sum(wd * reshape(m, {1, hidden}), {1});
      return std::pair{sum(y * y), Tensors{x, g, wg, wu, wd}};
    });
  }
  return result;
}

inline std::vector<std::pair<std::string, Graph>> all_graphs() {
  std::vector<std::pair<std::string, Graph>> result;
  auto add = [&](const std::string &group, const NumericCase &c) {
    result.push_back({group + "/" + c.name, [c] { return c.build(host_inputs(c)); }});
    for (size_t i = 0; i < c.inputs.size(); i++)
      result.push_back({group + "/" + c.name + ":grad" + std::to_string(i), [c, i] {
                          const auto inputs = host_inputs(c);
                          const auto y = c.build(inputs);
                          return gradients(sum(y * y), {inputs[i]})[0];
                        }});
  };
  for (const auto &c : numeric_cases())
    add("numeric", c);
  for (const auto &c : schedule_cases())
    add("schedule", c.numeric);
  for (const auto &c : strict_schedule_cases())
    add("strict", c.numeric);
  for (const auto &c : lane_cases())
    add("lane", c.numeric);
  for (const auto &c : one_output_cases())
    add("one_output", c.numeric);
  for (auto &graph : model_gradients())
    result.push_back(std::move(graph));
  return result;
}
}
#endif
