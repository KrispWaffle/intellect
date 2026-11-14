// Optimizer trajectories on the ReLU MLP with softmax cross-entropy that the
// examples train. By default it runs exact checks (tolerance 0): runs that must
// agree bit for bit, and a linear model against a scalar formula reference.
// --trajectory writes every step's loss, learning rate, parameters and
// optimizer state for test_pytorch_optimizers.py.
#include "intellect.hpp"
#include "support/check.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using nn::TensorPtr;

namespace {
constexpr int rows = 8, features = 6, hidden = 12, classes = 3, updates = 20;

struct Config {
  std::string name, optimizer = "sgd";
  float lr = 0.1f;
  // With a second rate, the first half of the parameters is group 0 at lr and
  // the second half group 1 at lr2, both on the same schedule.
  std::optional<float> lr2;
  float b1 = 0.9f, b2 = 0.999f, alpha = 0.99f, eps = 1e-8f, weight_decay = 0.0f,
        momentum = 0.0f;
  bool nesterov = false, centered = false;
  // Linear warmup over `warmup` updates, then cosine annealing, when t_max > 0.
  int warmup = 0, t_max = 0;
  float start_factor = 1.0f, eta_min = 0.0f;
  // Multiply the rate by gamma every step_size updates, when step_size > 0.
  int step_size = 0;
  float gamma = 0.1f;
  float max_grad_norm = std::numeric_limits<float>::infinity();
  // Calls per update; a run makes `updates` updates.
  int accumulation = 1;
};

// Cases the PyTorch cross-check replays; the exact checks also use them.
std::vector<Config> cases() {
  return {
      {.name = "sgd", .optimizer = "sgd", .lr = 0.1f},
      {.name = "adam", .optimizer = "adam", .lr = 0.01f},
      {.name = "sgd-warmup-cosine", .optimizer = "sgd", .lr = 0.2f, .warmup = 4, .t_max = 16,
       .start_factor = 0.25f, .eta_min = 0.02f},
      {.name = "adam-warmup-cosine", .optimizer = "adam", .lr = 0.02f, .warmup = 5,
       .t_max = 15, .start_factor = 0.1f, .eta_min = 0.002f},
      {.name = "sgd-clip", .optimizer = "sgd", .lr = 0.2f, .max_grad_norm = 0.5f},
      {.name = "adam-warmup-cosine-clip", .optimizer = "adam", .lr = 0.02f, .warmup = 5,
       .t_max = 15, .start_factor = 0.1f, .eta_min = 0.002f, .max_grad_norm = 0.5f},
      {.name = "adamw", .optimizer = "adamw", .lr = 0.01f, .weight_decay = 0.1f},
      {.name = "adamw-warmup-cosine-clip", .optimizer = "adamw", .lr = 0.02f,
       .weight_decay = 0.05f, .warmup = 5, .t_max = 15, .start_factor = 0.1f,
       .eta_min = 0.002f, .max_grad_norm = 0.5f},
      {.name = "sgd-momentum", .optimizer = "sgd", .lr = 0.05f, .momentum = 0.9f},
      {.name = "sgd-nesterov-weight-decay", .optimizer = "sgd", .lr = 0.05f,
       .weight_decay = 0.01f, .momentum = 0.9f, .nesterov = true},
      {.name = "sgd-momentum-weight-decay-warmup-cosine-clip", .optimizer = "sgd", .lr = 0.1f,
       .weight_decay = 0.01f, .momentum = 0.9f, .warmup = 4, .t_max = 16,
       .start_factor = 0.25f, .eta_min = 0.01f, .max_grad_norm = 0.4f},
      {.name = "adam-accumulate-3", .optimizer = "adam", .lr = 0.01f, .accumulation = 3},
      {.name = "sgd-momentum-clip-accumulate-2", .optimizer = "sgd", .lr = 0.05f,
       .momentum = 0.9f, .max_grad_norm = 0.4f, .accumulation = 2},
      {.name = "adamw-warmup-cosine-accumulate-4", .optimizer = "adamw", .lr = 0.02f,
       .weight_decay = 0.05f, .warmup = 5, .t_max = 15, .start_factor = 0.1f,
       .eta_min = 0.002f, .accumulation = 4},
      {.name = "sgd-momentum-step", .optimizer = "sgd", .lr = 0.1f, .momentum = 0.9f,
       .step_size = 6, .gamma = 0.5f},
      {.name = "adam-step-accumulate-2", .optimizer = "adam", .lr = 0.02f, .step_size = 5,
       .gamma = 0.3f, .accumulation = 2},
      {.name = "rmsprop", .optimizer = "rmsprop", .lr = 0.01f},
      // An eps near sqrt(v) checks where it is added, and keeps elements with
      // tiny gradients from scaling their relative error up to a step near 1.
      {.name = "rmsprop-centered-momentum-weight-decay", .optimizer = "rmsprop", .lr = 0.005f,
       .eps = 1e-3f, .weight_decay = 0.01f, .momentum = 0.9f, .centered = true},
      {.name = "rmsprop-step-clip-accumulate-2", .optimizer = "rmsprop", .lr = 0.01f,
       .step_size = 6, .gamma = 0.5f, .max_grad_norm = 0.5f, .accumulation = 2},
      // A nonzero eta_min makes per-group cosine rates differ from a scaled rate.
      {.name = "sgd-momentum-weight-decay-groups-warmup-cosine", .optimizer = "sgd", .lr = 0.1f,
       .lr2 = 0.03f, .weight_decay = 0.01f, .momentum = 0.9f, .warmup = 4, .t_max = 16,
       .start_factor = 0.25f, .eta_min = 0.01f},
      {.name = "adamw-groups-warmup-cosine-clip", .optimizer = "adamw", .lr = 0.02f,
       .lr2 = 0.005f, .weight_decay = 0.05f, .warmup = 5, .t_max = 15, .start_factor = 0.1f,
       .eta_min = 0.002f, .max_grad_norm = 0.5f},
      {.name = "rmsprop-groups-step-accumulate-2", .optimizer = "rmsprop", .lr = 0.01f,
       .lr2 = 0.003f, .step_size = 6, .gamma = 0.5f, .accumulation = 2},
  };
}

void describe(std::ostream &out, const Config &c) {
  out << std::setprecision(9) << "{\"name\":\"" << c.name << "\",\"optimizer\":\""
      << c.optimizer << "\",\"lr\":" << c.lr << ",\"lr2\":";
  if (c.lr2) out << *c.lr2;
  else out << "null";
  out << ",\"b1\":" << c.b1 << ",\"b2\":" << c.b2
      << ",\"alpha\":" << c.alpha << ",\"eps\":" << c.eps << ",\"weight_decay\":" << c.weight_decay
      << ",\"momentum\":" << c.momentum << ",\"nesterov\":" << (c.nesterov ? "true" : "false")
      << ",\"centered\":" << (c.centered ? "true" : "false")
      << ",\"warmup\":" << c.warmup << ",\"t_max\":" << c.t_max
      << ",\"start_factor\":" << c.start_factor << ",\"eta_min\":" << c.eta_min
      << ",\"step_size\":" << c.step_size << ",\"gamma\":" << c.gamma
      << ",\"max_grad_norm\":";
  if (c.max_grad_norm == std::numeric_limits<float>::infinity()) out << "null";
  else out << c.max_grad_norm;
  out << ",\"accumulation\":" << c.accumulation << ",\"updates\":" << updates << '}';
}

float learning_rate(const Config &c, float base, int step) {
  if (c.step_size > 0) return nn::step_lr(base, step, c.step_size, c.gamma);
  if (c.t_max == 0) return base;
  return step < c.warmup ? nn::linear_lr(base, step, c.warmup, c.start_factor)
                         : nn::cosine_annealing_lr(base, step - c.warmup, c.t_max, c.eta_min);
}

std::vector<float> learning_rates(const Config &c, int step) {
  std::vector<float> rates{learning_rate(c, c.lr, step)};
  if (c.lr2) rates.push_back(learning_rate(c, *c.lr2, step));
  return rates;
}

// The single-group constructor without lr2, the grouped one with it.
template <class Optimizer, class... Hyperparameters>
std::unique_ptr<Optimizer> create(const Config &c, const std::vector<TensorPtr> &parameters,
                                  Hyperparameters... hyperparameters) {
  if (!c.lr2) return std::make_unique<Optimizer>(parameters, c.lr, hyperparameters...);
  const auto half = parameters.begin() + parameters.size() / 2;
  return std::make_unique<Optimizer>(
      std::vector<std::vector<TensorPtr>>{{parameters.begin(), half}, {half, parameters.end()}},
      std::vector<float>{c.lr, *c.lr2}, hyperparameters...);
}

// Independent plain SGD with a constant rate. Custom optimizers run on host
// steps only.
class ReferenceSGD : public nn::Optimizer {
public:
  ReferenceSGD(std::vector<TensorPtr> parameters, float lr)
      : Optimizer(std::move(parameters)), lr(lr) {}
  float lr;

protected:
  std::vector<Assignment> assignments(const TensorPtr &parameter,
                                      const TensorPtr &gradient) override {
    return {{parameter, parameter - gradient * tensor(lr)}};
  }
};

std::vector<float> uniform(std::uint32_t seed, size_t count, float scale) {
  std::vector<float> result(count);
  for (float &value : result) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    value = scale * (static_cast<float>(seed >> 8) * 0x1p-23f - 1.0f);
  }
  return result;
}

struct Run {
  bool resident = false;
  // Before this call, export a host checkpoint, discard the step and compile
  // a new one, on the other path when switch_path is set.
  int checkpoint_at = -1;
  bool switch_path = false;
  // Download and record state after every call instead of only at the end.
  bool every_step = false;
  // Train linear_model() instead of the MLP.
  bool linear = false;
  // Resident only: export a checkpoint before this call, run three calls, then
  // upload_state() to discard them and continue from the checkpoint.
  int rewind_at = -1;
};

// sum(p * xp) + sum(q * xq): each gradient is its input exactly, so formula()
// can replay the optimizers on the host.
constexpr int linear_p = 5, linear_q = 3;
std::vector<float> linear_inputs(int calls) {
  return uniform(0x99u, size_t(calls) * (linear_p + linear_q), 1.0f);
}

// Named series in a fixed order; each row is one recorded call.
struct Trajectory {
  struct Series {
    std::string name;
    std::vector<int> shape;
    std::vector<std::vector<float>> rows;
  };
  std::vector<Series> series;
  int calls = 0;

  Series &at(const std::string &name, const std::vector<int> &shape) {
    for (auto &item : series)
      if (item.name == name) return item;
    return series.emplace_back(Series{name, shape, {}});
  }
};

class Trainer {
public:
  explicit Trainer(CompileOptions options) : options(std::move(options)) {}

  Trajectory train(const Config &c, const Run &run, const fs::path &data = {}) const {
    const int calls = updates * c.accumulation;
    const auto batches = uniform(0x1234567u, size_t(calls) * rows * features, 1.0f);
    std::vector<float> labels(size_t(calls) * rows);
    for (size_t i = 0; i < labels.size(); ++i)
      labels[i] = static_cast<float>((i * 7 + i / rows) % classes);
    auto x = zeros({rows, features});
    auto y = zeros({rows});
    auto w1 = tensor({features, hidden}, uniform(0x51u, features * hidden, 0.5f));
    auto b1 = tensor({hidden}, uniform(0x52u, hidden, 0.1f));
    auto w2 = tensor({hidden, classes}, uniform(0x53u, hidden * classes, 0.5f));
    auto b2 = tensor({classes}, uniform(0x54u, classes, 0.1f));
    std::vector<std::string> names{"w1", "b1", "w2", "b2"};
    std::vector<TensorPtr> parameters{w1, b1, w2, b2};
    auto loss = nn::sparse_categorical_crossentropy(matmul(relu(matmul(x, w1) + b1), w2) + b2, y);
    auto xp = zeros({linear_p}), xq = zeros({linear_q});
    const auto inputs = linear_inputs(calls);
    if (run.linear) {
      names = {"p", "q"};
      parameters = {tensor({linear_p}, uniform(0x61u, linear_p, 0.5f)),
                    tensor({linear_q}, uniform(0x62u, linear_q, 0.5f))};
      loss = sum(parameters[0] * xp) + sum(parameters[1] * xq);
    }
    if (!data.empty()) {
      write(data / "batches.f32", batches);
      write(data / "labels.f32", labels);
      for (size_t i = 0; i < parameters.size(); ++i)
        write(data / ("initial." + names[i] + ".f32"), parameters[i]->values());
    }

    std::unique_ptr<nn::Optimizer> optimizer;
    std::span<float> lrs;
    nn::Adam *adam = nullptr;
    nn::SGD *sgd = nullptr;
    nn::RMSprop *rmsprop = nullptr;
    if (c.optimizer == "sgd") {
      auto created = create<nn::SGD>(c, parameters, c.momentum, c.weight_decay, c.nesterov);
      lrs = created->lrs();
      sgd = created.get();
      optimizer = std::move(created);
    } else if (c.optimizer == "reference-sgd") {
      auto created = std::make_unique<ReferenceSGD>(parameters, c.lr);
      lrs = {&created->lr, 1};
      optimizer = std::move(created);
    } else if (c.optimizer == "adam" || c.optimizer == "adamw") {
      std::unique_ptr<nn::Adam> created;
      if (c.optimizer == "adam") created = create<nn::Adam>(c, parameters, std::pair{c.b1, c.b2}, c.eps);
      else created = create<nn::AdamW>(c, parameters, std::pair{c.b1, c.b2}, c.eps, c.weight_decay);
      lrs = created->lrs();
      adam = created.get();
      optimizer = std::move(created);
    } else if (c.optimizer == "rmsprop") {
      auto created = create<nn::RMSprop>(c, parameters, c.alpha, c.eps, c.weight_decay,
                                         c.momentum, c.centered);
      lrs = created->lrs();
      rmsprop = created.get();
      optimizer = std::move(created);
    } else throw std::invalid_argument("unknown optimizer: " + c.optimizer);
    optimizer->max_grad_norm = c.max_grad_norm;
    optimizer->accumulation_steps = c.accumulation;
    std::vector<std::pair<std::string, TensorPtr>> state;
    for (size_t i = 0; i < parameters.size(); ++i) {
      state.emplace_back(names[i], parameters[i]);
      if (sgd && !sgd->momentum_buffer().empty())
        state.emplace_back("momentum_buffer." + names[i], sgd->momentum_buffer()[i]);
      if (adam) {
        state.emplace_back("exp_avg." + names[i], adam->exp_avg()[i]);
        state.emplace_back("exp_avg_sq." + names[i], adam->exp_avg_sq()[i]);
      }
      if (rmsprop) {
        state.emplace_back("square_avg." + names[i], rmsprop->square_avg()[i]);
        if (!rmsprop->momentum_buffer().empty())
          state.emplace_back("momentum_buffer." + names[i], rmsprop->momentum_buffer()[i]);
        if (!rmsprop->grad_avg().empty())
          state.emplace_back("grad_avg." + names[i], rmsprop->grad_avg()[i]);
      }
    }

    std::optional<nn::TrainStep> host;
    std::optional<nn::ResidentTrainStep> resident;
    auto enter = [&](bool use_resident) {
      if (use_resident) resident.emplace(nn::compile_resident(*optimizer, loss, options));
      else host.emplace(optimizer->compile(loss, options));
    };
    Trajectory result;
    result.calls = calls;
    bool rewound = false;
    auto record = [&] {
      if (resident) resident->download_state();
      for (const auto &[name, value] : state) {
        auto &series = result.at(name, value->shape);
        series.rows.emplace_back(value->values().begin(), value->values().end());
      }
      if (adam) result.at("step", {}).rows.push_back({static_cast<float>(adam->steps())});
      if (c.accumulation > 1)
        result.at("microsteps", {}).rows.push_back({static_cast<float>(optimizer->microsteps())});
    };
    bool on_resident = run.resident;
    // Compiling fixes the accumulation count and creates its gradient sums.
    enter(on_resident);
    for (size_t i = 0; i < optimizer->accumulated_gradients().size(); ++i)
      state.emplace_back("grad." + names[i], optimizer->accumulated_gradients()[i]);
    for (int call = 0; call < calls; ++call) {
      if (call == run.checkpoint_at) {
        if (resident) resident->download_state();
        resident.reset();
        host.reset();
        if (run.switch_path) on_resident = !on_resident;
        enter(on_resident);
      }
      if (run.rewind_at >= 0 && !rewound && call == run.rewind_at + 3) {
        resident->upload_state();
        rewound = true;
        call = run.rewind_at;
        for (auto &series : result.series) series.rows.resize(call);
      }
      if (run.rewind_at >= 0 && !rewound && call == run.rewind_at) resident->download_state();
      const auto input = inputs.begin() + size_t(call) * (linear_p + linear_q);
      std::copy_n(input, linear_p, xp->values().begin());
      std::copy_n(input + linear_p, linear_q, xq->values().begin());
      std::copy_n(batches.begin() + size_t(call) * rows * features, rows * features,
                  x->values().begin());
      std::copy_n(labels.begin() + size_t(call) * rows, rows, y->values().begin());
      std::ranges::copy(learning_rates(c, call / c.accumulation), lrs.begin());
      const float value = resident ? (*resident)() : (*host)();
      result.at("loss", {}).rows.push_back({value});
      result.at("lr", {}).rows.push_back({lrs[0]});
      if (c.lr2) result.at("lr.1", {}).rows.push_back({lrs[1]});
      if (run.every_step) record();
    }
    if (!run.every_step) record();
    return result;
  }

  static void write(const fs::path &path, std::span<const float> values) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    // Little-endian IEEE float32, the interchange format of examples/pytorch_bench.
    for (float value : values) {
      const auto bits = std::bit_cast<std::uint32_t>(value);
      const char bytes[]{static_cast<char>(bits), static_cast<char>(bits >> 8),
                         static_cast<char>(bits >> 16), static_cast<char>(bits >> 24)};
      file.write(bytes, sizeof bytes);
    }
  }

private:
  CompileOptions options;
};

void same_bits(const Trajectory &actual, const Trajectory &expected, const std::string &what) {
  check(actual.series.size() == expected.series.size(), what + ": series count");
  for (size_t s = 0; s < actual.series.size(); ++s) {
    const auto &a = actual.series[s], &e = expected.series[s];
    check(a.name == e.name && a.shape == e.shape && a.rows.size() == e.rows.size(),
          what + ": layout of " + e.name);
    for (size_t r = 0; r < a.rows.size(); ++r) {
      check(a.rows[r].size() == e.rows[r].size(), what + ": " + e.name + " size");
      for (size_t i = 0; i < a.rows[r].size(); ++i)
        check(std::bit_cast<std::uint32_t>(a.rows[r][i]) ==
                  std::bit_cast<std::uint32_t>(e.rows[r][i]),
              what + ": " + e.name + " row " + std::to_string(r) + " element " +
                  std::to_string(i));
    }
  }
}

// torch.optim's documented update, one float32 operation at a time in the
// graph's order, on linear_model(). Strict floating point keeps it unfused.
Trajectory formula(const Config &c) {
  const int calls = updates * c.accumulation;
  const auto inputs = linear_inputs(calls);
  const std::vector<std::string> names{"p", "q"};
  std::vector<std::vector<float>> p{uniform(0x61u, linear_p, 0.5f),
                                    uniform(0x62u, linear_q, 0.5f)};
  // RMSprop keeps its square average in v and its centered average in m.
  auto m = p, v = p, b = p, sums = p;
  for (auto *moments : {&m, &v, &b, &sums})
    for (auto &values : *moments) std::fill(values.begin(), values.end(), 0.0f);
  const bool adam = c.optimizer == "adam" || c.optimizer == "adamw";
  const bool rmsprop = c.optimizer == "rmsprop";
  int t = 0;
  Trajectory result;
  result.calls = calls;
  auto record = [&](int call, const std::vector<float> &lr) {
    result.at("lr", {}).rows.push_back({lr[0]});
    if (c.lr2) result.at("lr.1", {}).rows.push_back({lr[1]});
    for (size_t k = 0; k < p.size(); ++k) {
      const std::vector<int> shape{int(p[k].size())};
      result.at(names[k], shape).rows.push_back(p[k]);
      if (!adam && c.momentum != 0.0f)
        result.at("momentum_buffer." + names[k], shape).rows.push_back(b[k]);
      if (adam) {
        result.at("exp_avg." + names[k], shape).rows.push_back(m[k]);
        result.at("exp_avg_sq." + names[k], shape).rows.push_back(v[k]);
      }
      if (rmsprop) {
        result.at("square_avg." + names[k], shape).rows.push_back(v[k]);
        if (c.centered) result.at("grad_avg." + names[k], shape).rows.push_back(m[k]);
      }
    }
    if (adam) result.at("step", {}).rows.push_back({float(t)});
    if (c.accumulation > 1) {
      for (size_t k = 0; k < p.size(); ++k)
        result.at("grad." + names[k], {int(p[k].size())}).rows.push_back(sums[k]);
      result.at("microsteps", {}).rows.push_back({float((call + 1) % c.accumulation)});
    }
  };
  for (int call = 0; call < calls; ++call) {
    const auto input = inputs.begin() + size_t(call) * (linear_p + linear_q);
    std::vector<std::vector<float>> g{{input, input + linear_p},
                                      {input + linear_p, input + linear_p + linear_q}};
    // The update sees the earlier sum plus this call's gradient.
    for (size_t k = 0; k < g.size(); ++k)
      for (size_t i = 0; i < g[k].size(); ++i) g[k][i] = sums[k][i] + g[k][i];
    const auto rates = learning_rates(c, call / c.accumulation);
    if ((call + 1) % c.accumulation != 0) {
      sums = g;
      record(call, rates);
      continue;
    }
    for (auto &values : sums) std::fill(values.begin(), values.end(), 0.0f);
    if (c.max_grad_norm != std::numeric_limits<float>::infinity()) {
      // One sum per parameter, then their sum, as the graph reduces.
      float squares = 0.0f;
      for (size_t k = 0; k < g.size(); ++k) {
        float sum = 0.0f;
        for (float value : g[k]) sum = sum + value * value;
        squares = k ? squares + sum : sum;
      }
      const float coefficient = c.max_grad_norm / (std::sqrt(squares) + 1e-6f);
      // minimum(): a NaN left operand wins, ties pick the right one.
      const float scale = std::isnan(coefficient) || coefficient < 1.0f ? coefficient : 1.0f;
      for (auto &values : g)
        for (float &value : values) value = value * scale;
    }
    if (adam) ++t;
    const float c1 = static_cast<float>(1.0 / (1.0 - std::pow(double(c.b1), t)));
    const float c2 = static_cast<float>(1.0 / (1.0 - std::pow(double(c.b2), t)));
    for (size_t k = 0; k < p.size(); ++k)
      for (size_t i = 0; i < p[k].size(); ++i) {
        // With lr2, p and q are groups 0 and 1.
        const float lr = rates[c.lr2 ? k : 0];
        // SGD and RMSprop add coupled weight decay to the gradient.
        const float d = !adam && c.weight_decay != 0.0f ? g[k][i] + p[k][i] * c.weight_decay
                                                        : g[k][i];
        if (adam) {
          m[k][i] = m[k][i] * c.b1 + g[k][i] * (1.0f - c.b1);
          v[k][i] = v[k][i] * c.b2 + g[k][i] * g[k][i] * (1.0f - c.b2);
          // AdamW decays first: p * (1 - lr * weight_decay).
          const float decayed = c.optimizer == "adamw" && c.weight_decay != 0.0f
                                    ? p[k][i] * (1.0f - lr * c.weight_decay) : p[k][i];
          p[k][i] = decayed - lr * (m[k][i] * c1) / (std::sqrt(v[k][i] * c2) + c.eps);
        } else if (rmsprop) {
          v[k][i] = v[k][i] * c.alpha + (1.0f - c.alpha) * d * d;
          float s = v[k][i];
          if (c.centered) {
            m[k][i] = m[k][i] * c.alpha + d * (1.0f - c.alpha);
            s = s - m[k][i] * m[k][i];
          }
          const float denominator = std::sqrt(s) + c.eps;
          if (c.momentum != 0.0f) {
            b[k][i] = b[k][i] * c.momentum + d / denominator;
            p[k][i] = p[k][i] - lr * b[k][i];
          } else {
            p[k][i] = p[k][i] - lr * d / denominator;
          }
        } else {
          // torch.optim.SGD: b = mu * b + d; d = b, or d + mu * b.
          float step = d;
          if (c.momentum != 0.0f) {
            b[k][i] = b[k][i] * c.momentum + d;
            step = c.nesterov ? d + b[k][i] * c.momentum : b[k][i];
          }
          p[k][i] = p[k][i] - step * lr;
        }
      }
    record(call, rates);
  }
  return result;
}

// Every series of `expected`, bit for bit; the formula has no loss series.
void same_state(const Trajectory &actual, const Trajectory &expected, const std::string &what) {
  for (const auto &e : expected.series) {
    const auto found = std::find_if(actual.series.begin(), actual.series.end(),
                                    [&](const auto &a) { return a.name == e.name; });
    check(found != actual.series.end() && found->rows.size() == e.rows.size(),
          what + ": records " + e.name);
    for (size_t r = 0; r < e.rows.size(); ++r)
      for (size_t i = 0; i < e.rows[r].size(); ++i)
        check(std::bit_cast<std::uint32_t>(found->rows[r][i]) ==
                  std::bit_cast<std::uint32_t>(e.rows[r][i]),
              what + ": " + e.name + " row " + std::to_string(r) + " element " +
                  std::to_string(i));
  }
}

void exact_formulas(const Trainer &trainer, const std::string &device) {
  for (const auto &c : cases())
    for (bool resident : {false, true})
      same_state(trainer.train(c, {.resident = resident, .every_step = true, .linear = true}),
                 formula(c), device + (resident ? " resident " : " host ") + c.name +
                                 " matches the scalar formula");
}

void exact_schedules() {
  check(nn::linear_lr(0.5f, 0, 4, 0.25f) == 0.125f, "linear_lr starts at start_factor");
  check(nn::linear_lr(0.5f, 4, 4, 0.25f) == 0.5f, "linear_lr reaches end_factor");
  check(nn::linear_lr(0.5f, 9, 4, 0.25f, 0.5f) == 0.25f, "linear_lr holds after total_steps");
  check(nn::cosine_annealing_lr(0.5f, 0, 10, 0.125f) == 0.5f, "cosine starts at base_lr");
  check(nn::cosine_annealing_lr(0.5f, 10, 10, 0.125f) == 0.125f, "cosine reaches eta_min");
  rejects<std::invalid_argument>([] { nn::linear_lr(0.5f, -1, 4); }, "negative step");
  rejects<std::invalid_argument>([] { nn::linear_lr(0.5f, 0, 4, 0.0f); }, "zero start_factor");
  rejects<std::invalid_argument>([] { nn::cosine_annealing_lr(0.5f, 0, 0); }, "zero t_max");
  check(nn::step_lr(0.5f, 0, 3, 0.5f) == 0.5f, "step_lr starts at base_lr");
  check(nn::step_lr(0.5f, 2, 3, 0.5f) == 0.5f, "step_lr holds before step_size");
  check(nn::step_lr(0.5f, 3, 3, 0.5f) == 0.25f, "step_lr drops by gamma at step_size");
  check(nn::step_lr(0.5f, 8, 3, 0.5f) == 0.125f, "step_lr drops once per step_size");
  check(nn::step_lr(0.5f, 10, 10) == 0.05f, "step_lr defaults gamma to 0.1");
  rejects<std::invalid_argument>([] { nn::step_lr(0.5f, -1, 3); }, "negative step_lr step");
  rejects<std::invalid_argument>([] { nn::step_lr(0.5f, 0, 0); }, "zero step_size");
}

bool differs(const Trajectory &a, const Trajectory &b) {
  for (size_t s = 0; s < a.series.size(); ++s)
    if (a.series[s].rows != b.series[s].rows) return true;
  return false;
}

void exact_clipping(const Trainer &trainer, const std::string &device) {
  for (const char *optimizer : {"sgd", "adam"})
    for (bool resident : {false, true}) {
      const std::string label = device + (resident ? " resident " : " host ") + optimizer;
      const Config plain{.name = "plain", .optimizer = optimizer, .lr = 0.05f};
      Config loose = plain, tight = plain;
      loose.max_grad_norm = 1e6f;
      tight.max_grad_norm = 0.05f;
      const auto expected = trainer.train(plain, {.resident = resident});
      same_bits(trainer.train(loose, {.resident = resident}), expected,
                label + " clipping far above the norm equals no clipping");
      check(differs(trainer.train(tight, {.resident = resident}), expected),
            label + " clipping below the norm changes the trajectory");
    }
  nn::SGD sgd({tensor({1}, {1.0f})}, 0.1f);
  sgd.max_grad_norm = -1.0f;
  rejects<std::invalid_argument>([&] { sgd.compile(sum(sgd.parameters()[0]), Device::cpu()); },
                                 "negative max_grad_norm");
}

void exact_adamw(const Trainer &trainer, const std::string &device) {
  for (bool resident : {false, true}) {
    const std::string label = device + (resident ? " resident" : " host");
    // An infinite rate makes lr * 0 NaN, so a zero decay must not be applied.
    for (float lr : {0.01f, std::numeric_limits<float>::infinity()}) {
      const Config adam{.name = "adam", .optimizer = "adam", .lr = lr};
      Config adamw = adam;
      adamw.optimizer = "adamw";
      // Every step: by the second, both runs are NaN throughout.
      const Run run{.resident = resident, .every_step = true};
      same_bits(trainer.train(adamw, run), trainer.train(adam, run),
                label + " AdamW with weight_decay 0 equals Adam at lr " + std::to_string(lr));
    }
  }
  rejects<std::invalid_argument>([] { nn::AdamW({tensor({1}, {1.0f})}, 0.1f, {0.9f, 0.999f}, 1e-8f, -1.0f); },
                                 "negative AdamW weight_decay");
}

void exact_sgd(const Trainer &trainer, const std::string &device) {
  const Config plain{.name = "plain", .optimizer = "sgd", .lr = 0.05f};
  Config reference = plain, heavy = plain;
  reference.optimizer = "reference-sgd";
  heavy.momentum = 0.9f;
  const auto expected = trainer.train(reference, {});
  same_bits(trainer.train(plain, {}), expected,
            device + " host SGD with momentum 0 and weight_decay 0 equals plain SGD");
  same_bits(trainer.train(plain, {.resident = true}), expected,
            device + " resident SGD with momentum 0 and weight_decay 0 equals plain SGD");
  check(differs(trainer.train(heavy, {}), expected), device + " momentum changes the trajectory");
  const std::vector<TensorPtr> p{tensor({1}, {1.0f})};
  rejects<std::invalid_argument>([&] { nn::SGD(p, 0.1f, -0.5f); }, "negative momentum");
  rejects<std::invalid_argument>([&] { nn::SGD(p, 0.1f, std::numeric_limits<float>::infinity()); },
                                 "infinite momentum");
  rejects<std::invalid_argument>([&] { nn::SGD(p, 0.1f, 0.0f, -1.0f); }, "negative SGD weight_decay");
  rejects<std::invalid_argument>([&] { nn::SGD(p, 0.1f, 0.0f, 0.0f, true); }, "Nesterov without momentum");
}

void exact_rmsprop() {
  const std::vector<TensorPtr> p{tensor({1}, {1.0f})};
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  rejects<std::invalid_argument>([&] { nn::RMSprop(p, 0.01f, -0.5f); }, "negative RMSprop alpha");
  rejects<std::invalid_argument>([&] { nn::RMSprop(p, 0.01f, nan); }, "NaN RMSprop alpha");
  rejects<std::invalid_argument>([&] { nn::RMSprop(p, 0.01f, 0.99f, -1e-8f); }, "negative RMSprop eps");
  rejects<std::invalid_argument>([&] { nn::RMSprop(p, 0.01f, 0.99f, inf); }, "infinite RMSprop eps");
  rejects<std::invalid_argument>([&] { nn::RMSprop(p, 0.01f, 0.99f, 1e-8f, -1.0f); },
                                 "negative RMSprop weight_decay");
  rejects<std::invalid_argument>([&] { nn::RMSprop(p, 0.01f, 0.99f, 1e-8f, 0.0f, -0.5f); },
                                 "negative RMSprop momentum");
  rejects<std::invalid_argument>([&] { nn::RMSprop(p, 0.01f, 0.99f, 1e-8f, 0.0f, inf); },
                                 "infinite RMSprop momentum");
}

bool constant(const Trajectory::Series &series) {
  return std::all_of(series.rows.begin(), series.rows.end(),
                     [&](const auto &row) { return row == series.rows[0]; });
}

void exact_groups(const Trainer &trainer, const std::string &device) {
  for (bool resident : {false, true}) {
    const std::string label = device + (resident ? " resident" : " host");
    const Run run{.resident = resident, .every_step = true};
    const Config one{.name = "adamw", .optimizer = "adamw", .lr = 0.01f, .weight_decay = 0.1f};
    Config two = one;
    two.lr2 = one.lr;
    same_state(trainer.train(two, run), trainer.train(one, run),
               label + " two groups at one rate equal one group");
    const Config frozen{.name = "frozen", .optimizer = "adam", .lr = 0.01f, .lr2 = 0.0f};
    for (const auto &series : trainer.train(frozen, run).series) {
      if (series.name == "w2" || series.name == "b2")
        check(constant(series), label + " a group at rate 0 keeps " + series.name);
      if (series.name == "w1" || series.name.starts_with("exp_avg."))
        check(!constant(series), label + " " + series.name + " advances beside a group at rate 0");
    }
  }
  const std::vector<TensorPtr> a{tensor({1}, {1.0f})}, b{tensor({1}, {2.0f})};
  const std::vector<std::vector<TensorPtr>> groups{a, b};
  auto aliases = [](auto &&optimizer, const std::string &name) {
    check(optimizer.lrs().size() == 2 && &optimizer.lr == &optimizer.lrs()[0],
          name + " lr is lrs()[0]");
    optimizer.lr = 0.5f;
    check(optimizer.lrs()[0] == 0.5f && optimizer.lrs()[1] == 0.2f,
          name + " writing lr leaves group 1");
  };
  aliases(nn::SGD(groups, {0.1f, 0.2f}), "SGD");
  aliases(nn::Adam(groups, {0.1f, 0.2f}), "Adam");
  aliases(nn::AdamW(groups, {0.1f, 0.2f}), "AdamW");
  aliases(nn::RMSprop(groups, {0.1f, 0.2f}), "RMSprop");
  rejects<std::invalid_argument>([&] { nn::SGD(groups, {0.1f}); }, "two groups with one rate");
  rejects<std::invalid_argument>([&] { nn::SGD(std::vector<std::vector<TensorPtr>>{a}, {0.1f, 0.2f}); },
                                 "one group with two rates");
  rejects<std::invalid_argument>(
      [&] { nn::SGD(std::vector<std::vector<TensorPtr>>{}, std::vector<float>{}); }, "no groups");
  rejects<std::invalid_argument>([&] { nn::SGD({a, a}, {0.1f, 0.2f}); }, "a tensor in two groups");
}

void exact_accumulation(const Trainer &trainer, const std::string &device) {
  for (bool resident : {false, true}) {
    const std::string label = device + (resident ? " resident" : " host");
    const Config adam{.name = "adam", .optimizer = "adam", .lr = 0.01f};
    Config thrice = adam;
    thrice.accumulation = 3;
    const auto run = trainer.train(thrice, {.resident = resident, .every_step = true});
    for (const auto &series : run.series) {
      if (series.name == "loss" || series.name == "lr") continue;
      if (series.name.starts_with("grad.") || series.name == "microsteps") {
        check(series.rows[0] != series.rows[1] && series.rows[1] != series.rows[2],
              label + " " + series.name + " advances on every microstep");
        continue;
      }
      check(series.rows[0] == series.rows[1], label + " " + series.name +
                                                 " unchanged by a call that only accumulates");
      check(series.rows[1] != series.rows[2], label + " " + series.name + " changes on the update");
    }
    for (const auto &series : run.series)
      if (series.name == "step")
        check(series.rows[1][0] == 0.0f && series.rows[2][0] == 1.0f,
              label + " Adam's step advances only on the update");
  }
  // One microstep is the default and compiles a normal step: no gradient sums,
  // no update selection and the same step inputs.
  for (bool one : {false, true}) {
    auto p = tensor({2}, {0.5f, -1.0f});
    nn::Adam adam({p}, 0.01f);
    if (one) adam.accumulation_steps = 1;
    const auto recipe = nn::detail::prepare_recipe(adam, sum(p * p), false);
    check(recipe.updates.size() == 3 && recipe.step_inputs.size() == 3 &&
              adam.accumulated_gradients().empty(),
          "accumulation over 1 microstep compiles a normal step");
  }
  const std::vector<TensorPtr> p{tensor({1}, {1.0f})};
  nn::SGD sgd(p, 0.1f);
  sgd.max_grad_norm = -1.0f;
  sgd.accumulation_steps = 4;
  rejects<std::invalid_argument>([&] { sgd.compile(sum(p[0]), Device::cpu()); }, "invalid clip");
  sgd.max_grad_norm = std::numeric_limits<float>::infinity();
  sgd.accumulation_steps = 0;
  rejects<std::invalid_argument>([&] { sgd.compile(sum(p[0]), Device::cpu()); }, "zero accumulation_steps");
  sgd.accumulation_steps = 2;
  auto step = sgd.compile(sum(p[0]), Device::cpu());
  sgd.accumulation_steps = 3;
  rejects<std::logic_error>([&] { sgd.compile(sum(p[0]), Device::cpu()); },
                            "accumulation_steps changed after the first compile");
  // A compile that fails after the recipe is built must not fix the count.
  CompileOptions broken{Device::cpu()};
  broken.native.compiler = "intellect-missing-compiler-for-optimizer-tests.exe";
  for (bool resident : {false, true}) {
    const std::vector<TensorPtr> q{tensor({1}, {1.0f})};
    nn::SGD retried(q, 0.1f);
    retried.accumulation_steps = 2;
    rejects([&] {
      if (resident) nn::compile_resident(retried, sum(q[0]), broken);
      else retried.compile(sum(q[0]), broken);
    }, std::string(resident ? "resident" : "host") + " compile with a missing compiler");
    retried.accumulation_steps = 1;
    auto recovered = retried.compile(sum(q[0]), Device::cpu());
    recovered();
    check(retried.microsteps() == 0 && retried.accumulated_gradients().empty() &&
              q[0]->values()[0] == 0.9f,
          std::string(resident ? "resident" : "host") +
              " failed compile leaves accumulation_steps free to change");
  }
  ReferenceSGD custom(p, 0.1f);
  custom.accumulation_steps = 2;
  rejects<std::invalid_argument>([&] { custom.compile(sum(p[0]), Device::cpu()); },
                                 "accumulation on a custom optimizer");
}

void exact(const Trainer &trainer, const std::string &device) {
  for (const auto &c : cases()) {
    const auto host = trainer.train(c, {});
    same_bits(trainer.train(c, {.resident = true}), host,
              device + " " + c.name + " resident equals host");
    same_bits(trainer.train(c, {.checkpoint_at = 7}), host,
              device + " host " + c.name + " checkpoint resume");
    same_bits(trainer.train(c, {.resident = true, .checkpoint_at = 7}), host,
              device + " resident " + c.name + " checkpoint resume");
    same_bits(trainer.train(c, {.checkpoint_at = 7, .switch_path = true}), host,
              device + " " + c.name + " host to resident through a checkpoint");
    same_bits(trainer.train(c, {.resident = true, .checkpoint_at = 7, .switch_path = true}), host,
              device + " " + c.name + " resident to host through a checkpoint");
    same_bits(trainer.train(c, {.resident = true, .rewind_at = 7}), host,
              device + " resident " + c.name + " upload_state discards later steps");
  }
}

int trajectory(const Trainer &trainer, const std::string &name, bool resident, int checkpoint_at,
               const fs::path &out, const std::string &device) {
  const auto all = cases();
  const auto found = std::find_if(all.begin(), all.end(),
                                  [&](const Config &c) { return c.name == name; });
  if (found == all.end()) throw std::invalid_argument("unknown case: " + name);
  fs::create_directories(out);
  const auto result = trainer.train(
      *found, {.resident = resident, .checkpoint_at = checkpoint_at, .switch_path = true,
               .every_step = true},
      out);
  std::cout << "{\"config\":";
  describe(std::cout, *found);
  std::cout << ",\"device\":\"" << device << "\",\"path\":\"" << (resident ? "resident" : "host")
            << "\",\"checkpoint_at\":" << checkpoint_at << ",\"calls\":" << result.calls
            << ",\"rows\":" << rows << ",\"features\":" << features << ",\"series\":[";
  for (size_t s = 0; s < result.series.size(); ++s) {
    const auto &series = result.series[s];
    std::vector<float> flat;
    for (const auto &row : series.rows) flat.insert(flat.end(), row.begin(), row.end());
    Trainer::write(out / (series.name + ".f32"), flat);
    std::cout << (s ? "," : "") << "{\"name\":\"" << series.name << "\",\"shape\":[";
    for (size_t d = 0; d < series.shape.size(); ++d)
      std::cout << (d ? "," : "") << series.shape[d];
    std::cout << "],\"rows\":" << series.rows.size() << '}';
  }
  std::cout << "]}" << std::endl;
  return 0;
}
} // namespace

int main(int argc, char **argv) {
  try {
    fs::path root, out;
    std::string compiler, selected, path = "host";
    bool cuda = false, required = false, list = false;
    int checkpoint_at = 7;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--work-root" && i + 1 < argc) root = argv[++i];
      else if (arg == "--cc" && i + 1 < argc) compiler = argv[++i];
      else if (arg == "--trajectory" && i + 1 < argc) selected = argv[++i];
      else if (arg == "--path" && i + 1 < argc) path = argv[++i];
      else if (arg == "--checkpoint-at" && i + 1 < argc) checkpoint_at = std::stoi(argv[++i]);
      else if (arg == "--out" && i + 1 < argc) out = argv[++i];
      else if (arg == "--cuda") cuda = true;
      else if (arg == "--require") required = true;
      else if (arg == "--list") list = true;
      else throw std::invalid_argument("unknown/incomplete argument: " + arg);
    }
    if (list) {
      const auto all = cases();
      std::cout << '[';
      for (size_t i = 0; i < all.size(); ++i) {
        if (i) std::cout << ',';
        describe(std::cout, all[i]);
      }
      std::cout << ']' << std::endl;
      return 0;
    }
    check(path == "host" || path == "resident", "--path is host or resident");
    CompileOptions options{cuda ? Device::cuda() : Device::cpu()};
    if (cuda) {
      const auto available = CudaJitKernel::availability();
      if (!available.available) {
        std::cout << available.reason << '\n';
        return required ? 1 : 77;
      }
    } else {
      check(!root.empty() && !compiler.empty(), "CPU runs need --work-root and --cc");
      root = fs::absolute(root);
      options.native.compiler = compiler;
      options.native.work_root = root / "jit";
    }
    const std::string device = cuda ? "cuda" : "cpu";
    const Trainer trainer(options);
    if (!selected.empty()) {
      check(!out.empty(), "--trajectory needs --out");
      return trajectory(trainer, selected, path == "resident", checkpoint_at, out, device);
    }
    if (!cuda) {
      fs::remove_all(root);
      fs::create_directories(root);
    }
    exact_schedules();
    exact(trainer, device);
    exact_formulas(trainer, device);
    exact_clipping(trainer, device);
    exact_adamw(trainer, device);
    exact_sgd(trainer, device);
    exact_rmsprop();
    exact_groups(trainer, device);
    exact_accumulation(trainer, device);
    if (!cuda) fs::remove_all(root);
    std::cout << "Optimizer trajectories: " << checks << " exact checks passed (" << device << ")\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "Optimizer trajectory failure after " << checks << " checks: " << error.what()
              << '\n';
    return 1;
  }
}
