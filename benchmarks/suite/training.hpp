#ifndef INTELLECT_BENCHMARKS_SUITE_TRAINING_HPP
#define INTELLECT_BENCHMARKS_SUITE_TRAINING_HPP
#include "bench.hpp"
#include "../../examples/training/transformer.hpp"
#include <algorithm>
#include <utility>

namespace host {
using Matrix = std::vector<std::vector<double>>;

inline Matrix linear(const Matrix &x, const std::vector<float> &weight, const std::vector<float> &bias) {
  const size_t in = x.front().size(), out = bias.size();
  if (weight.size() != in * out) throw std::logic_error("host linear: weight shape");
  Matrix y(x.size(), std::vector<double>(out));
  for (size_t i = 0; i < x.size(); ++i)
    for (size_t o = 0; o < out; ++o) {
      double value = bias[o];
      for (size_t k = 0; k < in; ++k) value += x[i][k] * weight[o * in + k];
      y[i][o] = value;
    }
  return y;
}

inline Matrix linear(const Matrix &x, const nn::Linear &layer) {
  const auto w = layer.weight->values(), b = layer.bias->values();
  return linear(x, {w.begin(), w.end()}, {b.begin(), b.end()});
}

inline Matrix relu(Matrix x) {
  for (auto &row : x)
    for (double &v : row) v = std::max(v, 0.0);
  return x;
}

inline double cross_entropy(const Matrix &logits, const std::vector<float> &labels) {
  double total = 0;
  for (size_t i = 0; i < logits.size(); ++i) {
    const double top = *std::max_element(logits[i].begin(), logits[i].end());
    double sum = 0;
    for (double v : logits[i]) sum += std::exp(v - top);
    total += top + std::log(sum) - logits[i][size_t(labels[i])];
  }
  return total / double(logits.size());
}

inline Matrix layer_norm(const Matrix &x, const nn::LayerNorm &norm) {
  const auto w = norm.weight->values(), b = norm.bias->values();
  Matrix y = x;
  for (auto &row : y) {
    double mean = 0, variance = 0;
    for (double v : row) mean += v / double(row.size());
    for (double v : row) variance += (v - mean) * (v - mean) / double(row.size());
    for (size_t c = 0; c < row.size(); ++c) row[c] = (row[c] - mean) / std::sqrt(variance + norm.eps) * w[c] + b[c];
  }
  return y;
}

inline Matrix causal_attention(const Matrix &x, const nn::MultiheadAttention &attention) {
  const size_t n = x.size(), width = x.front().size(), heads = attention.num_heads, d = width / heads;
  const auto w = attention.in_proj_weight->values(), b = attention.in_proj_bias->values();
  auto project = [&](size_t part) {
    return linear(x, {w.begin() + part * width * width, w.begin() + (part + 1) * width * width},
                  {b.begin() + part * width, b.begin() + (part + 1) * width});
  };
  const Matrix q = project(0), k = project(1), v = project(2);
  Matrix out(n, std::vector<double>(width));
  for (size_t h = 0; h < heads; ++h)
    for (size_t i = 0; i < n; ++i) {
      std::vector<double> score(i + 1, 0.0);
      double top = -INFINITY, total = 0;
      for (size_t j = 0; j <= i; ++j) {
        for (size_t c = h * d; c < (h + 1) * d; ++c) score[j] += q[i][c] * k[j][c];
        top = std::max(top, score[j] /= std::sqrt(double(d)));
      }
      for (double &s : score) total += s = std::exp(s - top);
      for (size_t c = h * d; c < (h + 1) * d; ++c)
        for (size_t j = 0; j <= i; ++j) out[i][c] += score[j] / total * v[j][c];
    }
  return linear(out, *attention.out_proj);
}

inline Matrix add(Matrix a, const Matrix &b) {
  for (size_t i = 0; i < a.size(); ++i)
    for (size_t c = 0; c < a[i].size(); ++c) a[i][c] += b[i][c];
  return a;
}

inline double host_transformer_loss(const transformer::Transformer &model, const std::vector<float> &ids,
                             const std::vector<float> &targets) {
  const auto token = model.token->weight->values(), position = model.position->weight->values();
  const size_t width = model.token->weight->shape[1];
  Matrix x(ids.size(), std::vector<double>(width));
  for (size_t t = 0; t < ids.size(); ++t)
    for (size_t c = 0; c < width; ++c)
      x[t][c] = double(token[size_t(ids[t]) * width + c]) + position[t * width + c];
  for (const auto &block : model.blocks) {
    const auto attended = add(x, causal_attention(layer_norm(x, *block->norm1), *block->self_attn));
    x = add(attended, linear(relu(linear(layer_norm(attended, *block->norm2), *block->linear1)), *block->linear2));
  }
  return cross_entropy(linear(layer_norm(x, *model.norm), *model.output), targets);
}

inline std::string vocabulary() {
  std::string vocabulary = transformer::corpus;
  std::sort(vocabulary.begin(), vocabulary.end());
  vocabulary.erase(std::unique(vocabulary.begin(), vocabulary.end()), vocabulary.end());
  return vocabulary;
}

struct Window {
  std::vector<float> ids, targets;
};

inline Window window(int context) {
  const auto alphabet = vocabulary();
  std::vector<float> ids, targets;
  for (int t = 0; t < context; ++t) {
    ids.push_back(float(alphabet.find(transformer::corpus[t])));
    targets.push_back(float(alphabet.find(transformer::corpus[t + 1])));
  }
  return {ids, targets};
}

struct Transformer {
  transformer::Config config;
  Window data = window(config.context);
  transformer::Transformer model{int(vocabulary().size()), config};
  nn::Adam optim{model.parameters(), 0.002f};
  std::shared_ptr<Tensor> loss = nn::sparse_categorical_crossentropy(
      model.forward(tensor({config.context}, data.ids)), tensor({config.context}, data.targets));
};

inline void check_transformer_step(bench::Run &run, const CompileOptions &options) {
  Transformer small{{4, 8, 2, 1}};
  const auto parameters = small.model.parameters();
  const auto before = bench::snapshot(parameters);
  const float want = float(host_transformer_loss(small.model, small.data.ids, small.data.targets));
  float loss = 0;
  {
    bench::PoisonedOutputs poison;
    auto step = small.optim.compile(small.loss, options);
    loss = step();
  }
  run.compare("transformer-step-small loss", {&loss, 1}, {&want, 1}, 1e-4f);
  bench::require_updated(before, parameters, "the checked step");
}
}

#endif
