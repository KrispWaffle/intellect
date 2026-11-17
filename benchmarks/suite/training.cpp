#include "bench.hpp"
#include "../../examples/training/mnist.hpp"
#include "../../examples/training/transformer.hpp"
#include <algorithm>

namespace {
using TensorPtr = std::shared_ptr<Tensor>;
using Matrix = std::vector<std::vector<double>>;

Matrix linear(const Matrix &x, const std::vector<float> &weight, const std::vector<float> &bias) {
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

Matrix linear(const Matrix &x, const nn::Linear &layer) {
  const auto w = layer.weight->values(), b = layer.bias->values();
  return linear(x, {w.begin(), w.end()}, {b.begin(), b.end()});
}

Matrix relu(Matrix x) {
  for (auto &row : x)
    for (double &v : row) v = std::max(v, 0.0);
  return x;
}

double cross_entropy(const Matrix &logits, const std::vector<float> &labels) {
  double total = 0;
  for (size_t i = 0; i < logits.size(); ++i) {
    const double top = *std::max_element(logits[i].begin(), logits[i].end());
    double sum = 0;
    for (double v : logits[i]) sum += std::exp(v - top);
    total += top + std::log(sum) - logits[i][size_t(labels[i])];
  }
  return total / double(logits.size());
}

struct Mnist {
  nn::Sequential model = mnist::mlp();
  TensorPtr x, labels;
  nn::Adam optim{model.parameters(), 0.001f};
  nn::TrainStep step;
  Mnist(int batch, Device device)
      : x(nn::rand({batch, 1, 28, 28})), labels(cycling(batch)),
        step(optim.compile(nn::sparse_categorical_crossentropy(model.forward(flatten(x, 1)), labels), device)) {}
  static TensorPtr cycling(int batch) {
    std::vector<float> labels(batch);
    for (int i = 0; i < batch; ++i) labels[i] = float(i % 10);
    return tensor({batch}, labels);
  }
};

double mnist_step(bench::Run &run) {
  {
    Mnist small(4, run.device());
    const auto parameters = small.model.parameters();
    const auto before = bench::snapshot(parameters);
    const auto x = small.x->values();
    Matrix pixels(4, std::vector<double>(784));
    for (size_t i = 0; i < x.size(); ++i) pixels[i / 784][i % 784] = x[i];
    const auto labels = small.labels->values();
    const float want = float(cross_entropy(linear(relu(linear(pixels, before[0], before[1])), before[2], before[3]),
                                           {labels.begin(), labels.end()}));
    float loss = 0;
    {
      cuda_detail::test::PoisonedDeviceMemory poison;
      loss = small.step();
    }
    run.compare("mnist-step-4 loss", {&loss, 1}, {&want, 1}, 1e-4f);
    bench::require_updated(before, parameters, "the checked step");
  }
  Mnist large(128, run.device());
  return 1e3 * run.step_seconds(large.model.parameters(), [&] { return large.step(); });
}

Matrix layer_norm(const Matrix &x, const nn::LayerNorm &norm) {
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

Matrix causal_attention(const Matrix &x, const nn::MultiheadAttention &attention) {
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

Matrix add(Matrix a, const Matrix &b) {
  for (size_t i = 0; i < a.size(); ++i)
    for (size_t c = 0; c < a[i].size(); ++c) a[i][c] += b[i][c];
  return a;
}

double host_transformer_loss(const transformer::Transformer &model, const std::vector<float> &ids,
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

double transformer_step(bench::Run &run) {
  std::string vocabulary = transformer::corpus;
  std::sort(vocabulary.begin(), vocabulary.end());
  vocabulary.erase(std::unique(vocabulary.begin(), vocabulary.end()), vocabulary.end());
  const int vocab = int(vocabulary.size());
  auto window = [&](int context) {
    std::vector<float> ids, targets;
    for (int t = 0; t < context; ++t) {
      ids.push_back(float(vocabulary.find(transformer::corpus[t])));
      targets.push_back(float(vocabulary.find(transformer::corpus[t + 1])));
    }
    return std::pair{ids, targets};
  };
  auto loss_of = [&](const transformer::Transformer &model, const transformer::Config &config,
                     const std::vector<float> &ids, const std::vector<float> &targets) {
    return nn::sparse_categorical_crossentropy(model.forward(tensor({config.context}, ids)),
                                               tensor({config.context}, targets));
  };
  {
    const transformer::Config config{4, 8, 2, 1};
    const auto [ids, targets] = window(config.context);
    transformer::Transformer model(vocab, config);
    nn::Adam optim(model.parameters(), 0.002f);
    auto step = optim.compile(loss_of(model, config, ids, targets), run.device());
    const auto parameters = model.parameters();
    const auto before = bench::snapshot(parameters);
    const float want = float(host_transformer_loss(model, ids, targets));
    float loss = 0;
    {
      cuda_detail::test::PoisonedDeviceMemory poison;
      loss = step();
    }
    run.compare("transformer-step-small loss", {&loss, 1}, {&want, 1}, 1e-4f);
    bench::require_updated(before, parameters, "the checked step");
  }
  const transformer::Config config;
  const auto [ids, targets] = window(config.context);
  transformer::Transformer model(vocab, config);
  nn::Adam optim(model.parameters(), 0.002f);
  auto step = optim.compile(loss_of(model, config, ids, targets), run.device());
  return 1e3 * run.step_seconds(model.parameters(), [&] { return step(); });
}

constexpr bench::Workload workloads[]{
    {"mnist-step", "ms", bench::Better::lower, mnist_step},
    {"transformer-step", "ms", bench::Better::lower, transformer_step},
};
}

int main(int argc, char **argv) { return bench::main("training", workloads, argc, argv); }
