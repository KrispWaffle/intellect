#include "frontend/resident_training.hpp"
#include "support/reference.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using nn::TensorPtr;
int checks = 0;
CompileOptions options;
bool cuda = false;

void check(bool condition, const std::string &name) {
  ++checks;
  if (!condition)
    throw std::runtime_error(name);
}
template <class F> void rejects(F &&body, const std::string &name) {
  try {
    body();
  } catch (const std::exception &) {
    ++checks;
    return;
  }
  check(false, name + " did not reject");
}
bool same(float a, float b, float tolerance = 0) {
  if (std::isnan(a) || std::isnan(b))
    return std::isnan(a) && std::isnan(b);
  if (!tolerance || !std::isfinite(a) || !std::isfinite(b))
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
  return std::fabs(a - b) <= tolerance * std::max(1.0f, std::fabs(b));
}
void compare(std::span<const float> a, std::span<const float> b,
             const std::string &name, float tolerance = 0) {
  check(a.size() == b.size(), name + " size");
  for (size_t i = 0; i < a.size(); ++i)
    check(same(a[i], b[i], tolerance), name + " element " + std::to_string(i));
}
std::vector<float> copy(const TensorPtr &value) {
  return {value->values().begin(), value->values().end()};
}
void assign(const TensorPtr &value, const std::vector<float> &data) {
  std::copy(data.begin(), data.end(), value->values().begin());
}

struct Model {
  TensorPtr x = tensor({2, 2}, {0.5f, -0.25f, 1.0f, 0.75f});
  TensorPtr w = tensor({2, 2}, {0.3f, -0.6f, 0.2f, 0.4f});
  TensorPtr b = tensor({2}, {0.1f, -0.2f});
  TensorPtr target = tensor({2, 2}, {0.4f, 0.2f, -0.1f, 0.3f});
  TensorPtr forward = matmul(x, w) + b;
  TensorPtr residual = forward - target;
  TensorPtr loss = sum(residual * residual);
};

void parity(bool adam) {
  Model a, b;
  std::unique_ptr<nn::Optimizer> resident_optimizer, host_optimizer;
  if (adam) {
    resident_optimizer = std::make_unique<nn::Adam>(std::vector{a.w, a.b}, 0.03f);
    host_optimizer = std::make_unique<nn::Adam>(std::vector{b.w, b.b}, 0.03f);
  } else {
    resident_optimizer = std::make_unique<nn::SGD>(std::vector{a.w, a.b}, 0.03f);
    host_optimizer = std::make_unique<nn::SGD>(std::vector{b.w, b.b}, 0.03f);
  }
  auto host = host_optimizer->compile(b.loss, options);
  auto resident = nn::compile_resident(*resident_optimizer, a.loss, options);
  const auto initial_w = copy(a.w), initial_b = copy(a.b);
  check(resident.info().outputs == (adam ? 7u : 3u), "the loss and every update present");
  check(resident.info().state_tensors == (adam ? 6u : 2u), "state targets retained");
  check(resident.info().stages > 0 && resident.info().values > 0, "program summary");
  check(resident.device() == options.device.value(), "selected device");
  for (int step = 0; step < 5; ++step) {
    a.x->values()[0] = b.x->values()[0] = 0.5f + 0.025f * step;
    a.target->values()[3] = b.target->values()[3] = 0.3f - 0.01f * step;
    const float got = resident(), expected = host();
    check(same(got, expected, cuda ? 2e-6f : 0), "pre-update loss parity");
    compare(a.w->values(), initial_w, "state stays resident before download");
    compare(a.b->values(), initial_b, "bias stays resident before download");
  }
  resident.download_state();
  compare(a.w->values(), b.w->values(), "parameter parity", cuda ? 2e-6f : 0);
  compare(a.b->values(), b.b->values(), "bias parity", cuda ? 2e-6f : 0);
  if (adam)
    check(static_cast<nn::Adam &>(*resident_optimizer).steps() == 5,
          "Adam commits exactly five steps");
  if (cuda) {
    const auto &graphs = resident.cuda_graphs();
    if (options.cuda.graphs) {
      check(graphs.captures == 2, "two parity graphs captured");
      check(graphs.replays == 5, "whole program replayed five times");
    } else {
      check(graphs.captures == 0 && graphs.replays == 0, "direct path has no graphs");
    }
    const auto &timing = resident.cuda_timings();
    check(timing.execution_ms >= 0, "CUDA program timing");
    if (options.cuda.stage_timing)
      check(!timing.stage_ms.empty(), "CUDA per-stage timing present");
  } else {
    rejects([&] { resident.cuda_timings(); }, "CPU timing query");
    rejects([&] { resident.cuda_graphs(); }, "CPU graph query");
  }
}

// An embedding's gradient is a scatter-add (#41), which CUDA runs one thread
// per table row and the CPU by id position. Resident steps, replayed as a CUDA
// graph with --graphs, match host steps bit for bit, repeated ids included.
void embedding_training() {
  std::vector<float> initial(20);
  for (size_t i = 0; i < initial.size(); ++i)
    initial[i] = i % 7 == 3 ? -0.0f : 0.25f * static_cast<float>(i) - 2.0f;
  struct Embedding {
    TensorPtr table, ids = tensor({6}, {3, 1, 3, 0, 3, 4}), target;
    TensorPtr loss;
    Embedding(const std::vector<float> &values)
        : table(tensor({5, 4}, values)), target(tensor({6, 4}, std::vector<float>(24, 0.5f))) {
      auto residual = gather(table, ids) - target;
      loss = sum(residual * residual);
    }
  } a(initial), b(initial);
  nn::SGD resident_optimizer({a.table}, 0.05f), host_optimizer({b.table}, 0.05f);
  auto host = host_optimizer.compile(b.loss, options);
  auto resident = nn::compile_resident(resident_optimizer, a.loss, options);
  for (int step = 0; step < 4; ++step) {
    a.target->values()[step] = b.target->values()[step] = 0.125f * static_cast<float>(step);
    check(same(resident(), host()), "embedding loss parity");
  }
  resident.download_state();
  compare(a.table->values(), b.table->values(), "embedding table parity");
  check(copy(a.table) != initial, "embedding training moved the table");
  if (cuda && options.cuda.graphs)
    check(resident.cuda_graphs().replays == 4, "embedding program replayed four times");
}

void scheduled_training(ScheduleMode schedule, bool adam) {
  // Both the scalar loss and each broadcast parameter gradient reduce at least
  // 32 terms, so CUDA Default exercises tree reductions in forward and backward
  // work. CPU Default splits the loss's sum; the gradients sum over rows, not
  // trailing axes, so they stay sequential.
  constexpr int rows = 33, columns = 65;
  auto x = zeros({rows, columns}), target = zeros({rows, columns});
  auto p = zeros({columns}), q = zeros({columns});
  for (size_t i = 0; i < x->values().size(); ++i) {
    x->values()[i] = static_cast<float>(static_cast<int>(i % 29) - 14) / 16.0f;
    target->values()[i] = static_cast<float>(i % 13) / 32.0f;
  }
  for (int i = 0; i < columns; ++i)
    p->values()[i] = q->values()[i] = 0.25f + static_cast<float>(i % 7) / 16.0f;
  auto residual = p * x - target, reference_residual = q * x - target;
  auto loss = mean(residual * residual);
  auto reference_loss = mean(reference_residual * reference_residual);
  std::unique_ptr<nn::Optimizer> optimizer, reference;
  if (adam) {
    optimizer = std::make_unique<nn::Adam>(std::vector{p}, 0.01f);
    reference = std::make_unique<nn::Adam>(std::vector{q}, 0.01f);
  } else {
    optimizer = std::make_unique<nn::SGD>(std::vector{p}, 0.01f);
    reference = std::make_unique<nn::SGD>(std::vector{q}, 0.01f);
  }
  auto selected = options;
  selected.graph.emplace();
  selected.graph->schedule = schedule;
  auto baseline = options;
  baseline.graph.emplace();
  baseline.graph->schedule = ScheduleMode::Baseline;
  auto expected = reference->compile(reference_loss, baseline);
  auto actual = nn::compile_resident(*optimizer, loss, selected);
  // The loss is a mean of 2,145 squares and stays below 0.105, so two orders
  // of its sum differ by at most 2 n u of it, 2.7e-5 (u = 2^-24).
  const float loss_tolerance = schedule == ScheduleMode::Baseline ? 0 : 3e-5f;
  // Each gradient sums 33 terms of both signs and stays above 1.5e-3 through
  // the five steps here, so another order moves it by a fraction r of at
  // most 1.2e-5 (2 n u of the sum of magnitudes). An Adam step then moves a
  // parameter by about 2 r lr, 1.2e-6 over the five steps, and an SGD step
  // by far less; 3e-6 leaves room for the parameters' own drift.
  const float state_tolerance = schedule == ScheduleMode::Baseline ? 0 : 3e-6f;
  const auto initial = copy(p);
  for (int step = 0; step < 4; ++step) {
    x->values()[0] = 0.125f * static_cast<float>(step + 1);
    check(same(actual(), expected(), loss_tolerance), "scheduled training loss matches Baseline");
    compare(p->values(), initial, "scheduled state remains resident");
  }
  actual.download_state();
  compare(p->values(), q->values(), "scheduled optimizer updates match Baseline", state_tolerance);
  if (adam)
    check(static_cast<nn::Adam &>(*optimizer).steps() == 4, "scheduled Adam advances four steps");
  if (cuda && options.cuda.graphs) {
    check(actual.cuda_graphs().captures == 2 && actual.cuda_graphs().replays == 4,
          "scheduled training replays both state parities");
  }
  // A checkpoint/restart must retain the selected schedule and the optimizer
  // moments when a previously compiled program is reused.
  p->values()[0] = q->values()[0] = -0.25f;
  actual.upload_state();
  check(same(actual(), expected(), loss_tolerance), "scheduled training resumes checkpoint");
  actual.download_state();
  compare(p->values(), q->values(), "scheduled checkpoint update parity", state_tolerance);
}

// Each step call draws a new dropout mask that its loss and gradient share,
// and every schedule draws the same masks on the host and resident paths. The
// terms are integers, so the loss is exact in any summation order.
void dropout_masks() {
  constexpr int count = 64 * 64;
  std::vector<std::vector<float>> first;
  for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default})
    for (bool resident : {false, true}) {
      const std::string what = std::string(resident ? "resident" : "host") + " dropout, schedule " +
                               std::to_string(static_cast<int>(schedule));
      nn::manual_seed(31);
      std::vector<float> expected(count);
      for (int i = 0; i < count; ++i)
        expected[i] = static_cast<float>(i % 13 + 1);
      const auto w = tensor({64, 64}, expected);
      const auto loss = sum(nn::dropout(w, 0.5f));
      const auto draws = host_draws(loss);
      check(draws.size() == 1, what + ": the loss reads one draw");
      nn::SGD sgd({w}, 1.0f);
      auto selected = options;
      selected.graph.emplace();
      selected.graph->schedule = schedule;
      std::vector<std::vector<float>> masks;
      auto train = [&](auto &step, auto &&download) {
        for (int call = 0; call < 3; ++call) {
          const float value = step();
          download();
          const auto mask = host_dropout_mask(*draws[0], 0.5f);
          float total = 0;
          for (int i = 0; i < count; ++i) {
            total += expected[i] * mask[i];
            expected[i] -= mask[i];
          }
          const std::string at = what + ", call " + std::to_string(call);
          check(same(value, total), at + ": the loss reads the stateless_uniform mask");
          compare(w->values(), expected, at + ": the gradient reads the loss's mask");
          check(masks.empty() || mask != masks.back(), at + ": the call draws a new mask");
          masks.push_back(mask);
        }
      };
      if (resident) {
        auto step = nn::compile_resident(sgd, loss, selected);
        train(step, [&] { step.download_state(); });
      } else {
        auto step = sgd.compile(loss, selected);
        train(step, [] {});
      }
      if (first.empty())
        first = masks;
      check(masks == first, what + ": draws Baseline's host masks");
    }
}

void checkpoints_and_lease() {
  auto p = tensor({2}, {0.4f, -0.3f});
  auto q = tensor({2}, {0.4f, -0.3f});
  auto x = tensor({2}, {0.5f, -1.0f});
  auto loss = sum(p * p * x);
  nn::Adam optimizer({p}, 0.025f), reference({q}, 0.025f);
  auto host = optimizer.compile(loss, options);
  auto expected = reference.compile(sum(q * q * x), options);
  {
    auto resident = nn::compile_resident(optimizer, loss, options);
    rejects([&] { host(); }, "host step excluded during lease");
    rejects([&] { nn::compile_resident(optimizer, loss, options); },
            "second resident lease excluded");
    for (int i = 0; i < 2; ++i)
      check(same(resident(), expected(), cuda ? 2e-6f : 0), "checkpoint setup");
    resident.download_state();
    compare(p->values(), q->values(), "checkpoint parameter parity", cuda ? 2e-6f : 0);
    check(optimizer.steps() == 2, "checkpoint scalar step");
    resident();
    resident();
    check(optimizer.steps() == 4, "resident tentative steps visible");
    // Host edits and upload restore both moment checkpoint and step metadata.
    assign(p, {0.7f, -0.1f});
    assign(q, {0.7f, -0.1f});
    resident.upload_state();
    check(optimizer.steps() == 2, "upload restores checkpoint step");
    check(same(resident(), expected(), cuda ? 2e-6f : 0), "upload restart parity");
    resident.download_state();
    compare(p->values(), q->values(), "upload restart state", cuda ? 2e-6f : 0);
    resident();
    check(optimizer.steps() == 4, "unexported fourth step");
  }
  check(optimizer.steps() == 3, "destructor restores exported checkpoint count");
  compare(p->values(), q->values(), "destructor keeps exported host targets", cuda ? 2e-6f : 0);
  check(same(host(), expected(), cuda ? 2e-6f : 0), "host resumes coherent checkpoint");
  compare(p->values(), q->values(), "host resume state", cuda ? 2e-6f : 0);
}

void lifetime_and_moves() {
  auto p = tensor({2}, {1, 2});
  std::optional<nn::ResidentTrainStep> retained;
  {
    nn::SGD optimizer({p}, 0.1f);
    retained.emplace(nn::compile_resident(optimizer, sum(p * p), options));
  }
  check(same((*retained)(), 5.0f), "session survives optimizer destruction");
  retained->download_state();
  compare(p->values(), std::vector<float>{0.8f, 1.6f}, "owned optimizer update");
  auto moved = std::move(*retained);
  rejects([&] { (*retained)(); }, "moved-from execution");
  rejects([&] { retained->upload_state(); }, "moved-from upload");
  rejects([&] { retained->info(); }, "moved-from inspection");
  check(same(moved(), 3.2f, 1e-6f), "moved session executes");
  moved.download_state();
  compare(p->values(), std::vector<float>{0.64f, 1.28f}, "moved session state", 1e-6f);
}

void rejection_recovery() {
  auto p = tensor({2}, {1, 2});
  auto x = tensor({2}, {3, 4});
  nn::Adam optimizer({p}, 0.01f);
  auto resident = nn::compile_resident(optimizer, sum(p * x), options);
  const auto initial = copy(p);
  x->shape = {1};
  rejects([&] { resident(); }, "changed batch shape");
  check(optimizer.steps() == 0, "rejected batch does not advance step");
  compare(p->values(), initial, "rejected batch keeps host state");
  x->shape = {2};
  p->shape = {1};
  rejects([&] { resident(); }, "changed parameter shape");
  rejects([&] { resident.download_state(); }, "changed readback target");
  rejects([&] { resident.upload_state(); }, "changed upload target");
  p->shape = {2};
  check(same(resident(), 11.0f), "execution recovers after malformed inputs");
  check(optimizer.steps() == 1, "only recovered step commits");
  resident.download_state();
  compare(p->values(), std::vector<float>{0.99f, 1.99f}, "recovery parameters", 1e-6f);
}

void failed_compile_releases_lease() {
  auto p = tensor({2}, {1, 2});
  auto q = tensor({2}, {3, 4});
  nn::SGD optimizer({p, q}, 0.1f);
  q->shape = {1};
  rejects([&] { nn::compile_resident(optimizer, sum(p * q), options); },
          "target without storage for its shape rejected");
  q->shape = {2};
  rejects([&] { nn::compile_resident(optimizer, sum(p * q), Device::webgpu()); },
          "WebGPU rejected, though resident WebGPU functions exist");
  auto valid = nn::compile_resident(optimizer, sum(p * q), options);
  check(same(valid(), 11.0f), "compile failure releases lease");
  valid.download_state();
  compare(p->values(), std::vector<float>{0.7f, 1.6f}, "all updates read old p");
  compare(q->values(), std::vector<float>{2.9f, 3.8f}, "all updates read old q");
}

void optimized_and_empty() {
  auto scalar = tensor(std::vector<int>{}, std::vector<float>{2.0f});
  nn::SGD scalar_optimizer({scalar}, 0.0f);
  auto scalar_identity = nn::compile_resident(scalar_optimizer, scalar, options);
  for (int i = 0; i < 3; ++i)
    check(same(scalar_identity(), 2.0f), "direct-input loss and folded identity update");
  scalar_identity.download_state();
  check(same(scalar->values()[0], 2.0f), "identity assignment needs no swap");

  auto p = tensor({2}, {1, 2});
  nn::SGD zero_lr({p}, 0.0f);
  auto identity = nn::compile_resident(zero_lr, sum(p * p), options);
  for (int i = 0; i < 3; ++i)
    check(same(identity(), 5.0f), "identity update remains usable");
  identity.download_state();
  compare(p->values(), std::vector<float>{1, 2}, "identity update preserves state");

  auto unused_a = tensor({2}, {2, 3}), unused_b = tensor({2}, {4, 5});
  auto batch = tensor({2}, {0.5f, 0.25f});
  nn::Adam zeros_optimizer({unused_a, unused_b}, 0.1f, {0.0f, 0.0f});
  auto shared = nn::compile_resident(zeros_optimizer, sum(batch), options);
  check(same(shared(), 0.75f), "optimized shared zero moment results");
  check(same(shared(), 0.75f), "shared results survive parity swap");
  shared.download_state();
  compare(unused_a->values(), std::vector<float>{2, 3}, "unused a preserved");
  compare(unused_b->values(), std::vector<float>{4, 5}, "unused b preserved");
  check(zeros_optimizer.steps() == 2, "unused parameters still count steps");

  auto empty = zeros({0});
  nn::SGD empty_optimizer({empty}, 0.1f);
  auto empty_step = nn::compile_resident(empty_optimizer, sum(empty), options);
  check(same(empty_step(), 0.0f), "empty parameter training");
  empty_step.download_state();
  check(empty->values().empty(), "empty readback");

  nn::SGD no_parameters({});
  auto loss_only = nn::compile_resident(no_parameters, sum(batch), options);
  check(same(loss_only(), 0.75f), "no-parameter loss");
  batch->values()[0] = 1.0f;
  check(same(loss_only(), 1.25f), "no-parameter live input");
  check(loss_only.info().state_tensors == 0, "empty state summary");
  loss_only.download_state();

  nn::Adam empty_adam({});
  {
    auto constant_loss = nn::compile_resident(empty_adam, tensor(3.0f), options);
    check(same(constant_loss(), 3.0f), "no-input Adam constant loss");
    check(empty_adam.steps() == 1, "no-parameter Adam commits step count");
    constant_loss.download_state();
    constant_loss();
    check(empty_adam.steps() == 2, "no-parameter Adam advances without state buffers");
  }
  check(empty_adam.steps() == 1, "no-parameter Adam restores exported count");
}

void numerical() {
  const float tiny = std::numeric_limits<float>::denorm_min();
  auto p = tensor({4}, {4097.0f, 1.0000001192092896f, -0.0f, tiny});
  auto q = tensor({4}, copy(p));
  auto x = tensor({4}, {4097.0f, 0.9999999403953552f, -0.0f, 1.0f});
  auto constant = tensor({4}, {-16785408.0f, -1.0f, 0.0f, tiny});
  nn::SGD a({p}, 0.03125f), b({q}, 0.03125f);
  auto actual = nn::compile_resident(a, sum(p * x + constant), options);
  auto expected = b.compile(sum(q * x + constant), options);
  for (int i = 0; i < 3; ++i)
    check(same(actual(), expected()), "strict cancellation/subnormal loss");
  actual.download_state();
  compare(p->values(), q->values(), "strict cancellation/subnormal update");

  auto np = tensor({2}, {std::numeric_limits<float>::infinity(),
                         std::numeric_limits<float>::quiet_NaN()});
  auto nq = tensor({2}, copy(np));
  nn::SGD na({np}, 0.125f), nb({nq}, 0.125f);
  auto ar = nn::compile_resident(na, sum(np * np), options);
  auto br = nb.compile(sum(nq * nq), options);
  check(same(ar(), br()), "NaN/Inf loss classification");
  ar.download_state();
  compare(np->values(), nq->values(), "NaN/Inf update classification");
}

void unsupported() {
  auto p = tensor({2}, {1, 2});
  nn::SGD optimizer({p}, 0.1f);
  rejects([&] { nn::compile_resident(optimizer, nullptr, options); }, "null loss");
  rejects([&] { nn::compile_resident(optimizer, p, options); }, "nonscalar loss");
  auto bad = options;
  bad.graph = GraphCompileOptions{};
  bad.graph->schedule = static_cast<ScheduleMode>(-1);
  rejects([&] { nn::compile_resident(optimizer, sum(p), bad); }, "unknown schedule");
  struct Derived : nn::SGD { using nn::SGD::SGD; } derived({p}, 0.1f);
  rejects([&] { nn::compile_resident(derived, sum(p), options); }, "custom optimizer session");
  if (!cuda) {
    bad = options;
    bad.backend = Backend::LLVM;
    rejects([&] { nn::compile_resident(optimizer, sum(p), bad); }, "unsupported backend");
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    std::filesystem::path root;
    std::string compiler;
    bool required = false, graphs = false, timing = false;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--work-root" && i + 1 < argc) root = argv[++i];
      else if (arg == "--cc" && i + 1 < argc) compiler = argv[++i];
      else if (arg == "--cuda") cuda = true;
      else if (arg == "--graphs") graphs = true;
      else if (arg == "--stage-timing") timing = true;
      else if (arg == "--require") required = true;
      else throw std::runtime_error("unknown argument: " + arg);
    }
    if (cuda) {
      const auto available = CudaJitKernel::availability();
      if (!available.available) {
        std::printf("%s\n", available.reason.c_str());
        return required ? 1 : 77;
      }
      options = CompileOptions{Device::cuda()};
      options.cuda.graphs = graphs;
      options.cuda.stage_timing = timing;
    } else {
      if (graphs || timing)
        throw std::runtime_error("CUDA flags require --cuda");
      if (root.empty())
        throw std::runtime_error("CPU tests require --work-root");
      std::filesystem::create_directories(root);
      options = CompileOptions{Device::cpu()};
      options.native.work_root = root;
      options.native.compiler = compiler;
    }
    parity(false);
    parity(true);
    scheduled_training(ScheduleMode::Default, false);
    scheduled_training(ScheduleMode::Default, true);
    embedding_training();
    dropout_masks();
    checkpoints_and_lease();
    lifetime_and_moves();
    rejection_recovery();
    failed_compile_releases_lease();
    optimized_and_empty();
    numerical();
    unsupported();
    std::printf("Resident training: %d checks passed (%s%s)\n", checks,
                cuda ? "CUDA" : "CPU", graphs ? ", graphs" : "");
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "Resident training failed after %d checks: %s\n",
                 checks, error.what());
    return 1;
  }
}
