#include "intellect.hpp"
#ifndef FUNCTION_HPP
#error "intellect.hpp must provide the function JIT"
#endif
#include "support/check.hpp"
#include "support/poison.hpp"
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace fs = std::filesystem;

static_assert(!std::is_copy_constructible_v<CompiledFunction> &&
              !std::is_copy_assignable_v<CompiledFunction>);
static_assert(std::is_nothrow_move_constructible_v<CompiledFunction> &&
              std::is_nothrow_move_assignable_v<CompiledFunction>);
static_assert(std::is_convertible_v<Device, FunctionOptions> &&
              std::is_convertible_v<CompileOptions, FunctionOptions>);
static_assert(std::is_same_v<decltype(jit(std::declval<CompiledFunction::Function>(), Device::cpu())),
                             CompiledFunction>);

namespace {
struct Config {
  fs::path root;
  std::string cc;
} config;

FunctionOptions cpu() {
  FunctionOptions o;
  o.compile = Device::cpu();
  o.compile.native.compiler = config.cc;
  o.compile.native.work_root = config.root;
  return o;
}

std::vector<float> values(const std::shared_ptr<Tensor> &t) {
  auto v = t->values();
  return {v.begin(), v.end()};
}

void equal_bits(const std::vector<float> &a, const std::vector<float> &b, const std::string &name) {
  check(a.size() == b.size(), name + " size");
  for (size_t i = 0; i < a.size(); ++i)
    check((std::isnan(a[i]) && std::isnan(b[i])) ||
          std::bit_cast<uint32_t>(a[i]) == std::bit_cast<uint32_t>(b[i]),
          name + " element " + std::to_string(i));
}

template <class F> std::string invalid(F f, const std::string &what) {
  return rejects_exactly<std::invalid_argument>(f, what, "function jit:");
}

// Replays read new inputs and live parameters without calling fn again.
void replay() {
  auto w = tensor({3}, {10, 20, 30});
  size_t calls = 0;
  auto f = jit([&](const TensorList &in) -> TensorList {
    ++calls;
    return {in.at(0) * in.at(1) + w};
  }, cpu());
  check(f.traces() == 0 && f.specializations() == 0, "nothing traced before the first call");
  auto out = f({tensor({3}, {1, 2, 3}), tensor({3}, {2, 2, 2})});
  check(out.size() == 1 && out[0]->shape == std::vector<int>{3} && out[0]->op == Op::ARRAY, "output tensor");
  equal_bits(values(out[0]), {12, 24, 36}, "first call");
  equal_bits(values(f({tensor({3}, {4, 5, 6}), tensor({3}, {-1, 0, 1})})[0]), {6, 20, 36}, "new inputs");
  w->values()[0] = 100;
  equal_bits(values(f({tensor({3}, {4, 5, 6}), tensor({3}, {-1, 0, 1})})[0]), {96, 20, 36}, "live parameter");
  check(calls == 1 && f.traces() == 1 && f.specializations() == 1, "one trace for one signature");
  auto plan = f.kernels({{3}, {3}});
  check(plan && plan->size() == 1 && plan->front().device() == Device::cpu(), "inspect the cached plan");
  check(!f.kernels({{4}, {4}}), "no plan for unseen shapes");

  // Replays bind the caller's tensors only for the duration of the call.
  auto x = tensor({3}, {1, 1, 1}), y = tensor({3}, {1, 1, 1});
  auto before = x.use_count();
  f({x, y});
  check(x.use_count() == before, "inputs are not retained after a call");
  // One tensor may fill several parameters.
  equal_bits(values(f({x, x})[0]), {101, 21, 31}, "repeated input");
  check(calls == 1, "repeated input reuses the plan");
}

// The docs/api.md example, verbatim apart from the native options.
void documented() {
  auto w = tensor({3}, {0.5f, 1.0f, 2.0f});
  auto f = jit([&](const TensorList &in) -> TensorList {
    auto y = in.at(0) * w + in.at(1);
    return {y, sum(y)};
  }, cpu());
  auto out = f({tensor({3}, {1, 2, 3}), tensor({3}, {1, 1, 1})});
  equal_bits(values(out[0]), {1.5f, 3, 7}, "documented first y");
  equal_bits(values(out[1]), {11.5f}, "documented first sum");
  out = f({tensor({3}, {4, 5, 6}), tensor({3}, {0, 0, 0})});
  equal_bits(values(out[0]), {2, 5, 12}, "documented replay");
  out = f({tensor({2, 3}, std::vector<float>(6, 1.0f)), tensor({3}, {0, 0, 0})});
  equal_bits(values(out[0]), {0.5f, 1, 2, 0.5f, 1, 2}, "documented broadcast");
  check(f.traces() == 2 && f.specializations() == 2, "documented trace counts");
}

// New input shapes trace and compile again; old plans stay cached.
void specialize() {
  size_t calls = 0;
  auto f = jit([&](const TensorList &in) -> TensorList {
    ++calls;
    return {sum(in.at(0) * tensor(2.0f))};
  }, cpu());
  equal_bits(values(f({tensor({2}, {1, 2})})[0]), {6}, "shape [2]");
  equal_bits(values(f({tensor({3}, {1, 2, 3})})[0]), {12}, "shape [3]");
  equal_bits(values(f({tensor({1, 3}, {1, 1, 1})})[0]), {6}, "shape [1,3]");
  equal_bits(values(f({tensor({2}, {5, 5})})[0]), {20}, "cached [2]");
  check(calls == 3 && f.specializations() == 3, "one trace per signature");

  // Least recently called plan is evicted first.
  auto g = cpu();
  g.max_specializations = 2;
  size_t traced = 0;
  auto h = jit([&](const TensorList &in) -> TensorList { ++traced; return {in.at(0) + tensor(1.0f)}; }, g);
  h({tensor({1}, {0})});
  h({tensor({2}, {0, 0})});
  h({tensor({1}, {0})});
  h({tensor({3}, {0, 0, 0})});
  check(traced == 3 && h.specializations() == 2, "bounded cache");
  check(h.kernels({{1}}) && h.kernels({{3}}) && !h.kernels({{2}}), "least recently called plan evicted");
  equal_bits(values(h({tensor({2}, {4, 5})})[0]), {5, 6}, "evicted plan retraces");
  check(traced == 4, "retrace after eviction");
  h.clear();
  check(h.specializations() == 0, "clear drops plans");
  h({tensor({1}, {0})});
  check(traced == 5, "trace after clear");
}

void matmul_selection_boundary() {
  auto selected = cpu(), reference = cpu();
  selected.compile.graph = GraphCompileOptions{};
  selected.compile.graph->schedule = ScheduleMode::Default;
  reference.compile.graph = GraphCompileOptions{};
  reference.compile.graph->schedule = ScheduleMode::Baseline;
  auto expression = [](const TensorList &in) -> TensorList {
    return {matmul(in.at(0), in.at(1))};
  };
  auto f = jit(expression, selected), baseline = jit(expression, reference);
  int iteration = 0;
  for (int n : {7, 8, 7, 8}) {
    auto a = zeros({8, 64}), b = zeros({64, n});
    for (size_t i = 0; i < a->values().size(); ++i)
      a->values()[i] = static_cast<float>(static_cast<int>((i + iteration) % 17) - 8) / 7.0f;
    for (size_t i = 0; i < b->values().size(); ++i)
      b->values()[i] = static_cast<float>(static_cast<int>((i + iteration) % 13) - 6) / 11.0f;
    equal_bits(values(f({a, b}).at(0)), values(baseline({a, b}).at(0)),
               "matmul boundary replay " + std::to_string(iteration));
    const auto *kernels = f.kernels({{8, 64}, {64, n}});
    check(kernels && kernels->size() == 1, "matmul specialization has one kernel");
    const auto &plan = kernels->front().generated().plan;
    check(plan.stages.size() == 1, "matmul specialization has one stage");
    const int width = n == 7 ? 0 : 4;
    check(plan.stages[0].schedule.kind == (width ? ScheduleKind::CpuOutputBlock : ScheduleKind::Scalar) &&
              plan.stages[0].schedule.output_block == width,
          "matmul specialization crosses the automatic block boundary");
    const size_t count = iteration == 0 ? 1 : 2;
    check(f.traces() == count && f.specializations() == count,
          "only new matmul shapes trace and compile");
    ++iteration;
  }
}

// Several outputs, constants frozen at trace time, identity and unused inputs.
void outputs() {
  float scale = 2.0f;
  auto f = jit([&](const TensorList &in) -> TensorList {
    auto x = in.at(0);
    return {x * tensor(scale), sum(x), x, matmul(x, transpose(x))};
  }, cpu());
  auto out = f({tensor({2, 2}, {1, 2, 3, 4}), tensor({5}, {0, 0, 0, 0, 0})});
  check(out.size() == 4, "four outputs");
  check(out[0]->shape == std::vector<int>{2, 2} && out[1]->shape.empty() &&
        out[2]->shape == std::vector<int>{2, 2} && out[3]->shape == std::vector<int>{2, 2}, "output shapes");
  equal_bits(values(out[0]), {2, 4, 6, 8}, "scaled");
  equal_bits(values(out[1]), {10}, "sum");
  equal_bits(values(out[2]), {1, 2, 3, 4}, "identity");
  equal_bits(values(out[3]), {5, 11, 11, 25}, "x @ x^T");
  scale = 3.0f;
  out = f({tensor({2, 2}, {1, 1, 1, 1}), tensor({5}, {0, 0, 0, 0, 0})});
  equal_bits(values(out[0]), {2, 2, 2, 2}, "host constants are frozen into the trace");
  check(f.kernels({{2, 2}, {5}})->size() == 4, "one kernel per output");
}

// Gradients built inside the function compile into the plan like any output.
void gradients_in_plan() {
  auto w = tensor({2, 1}, {0.5f, -1.0f});
  auto f = jit([&](const TensorList &in) -> TensorList {
    auto err = matmul(in.at(0), w) - in.at(1);
    auto loss = mean(err * err);
    return {loss, gradients(loss, {w}).at(0)};
  }, cpu());
  auto x = tensor({2, 2}, {1, 2, 3, 4}), y = tensor({2, 1}, {1, 0});
  auto out = f({x, y});
  auto err = matmul(x, w) - y;
  auto loss = mean(err * err);
  auto grad = gradients(loss, {w}).at(0);
  equal_bits(values(out[0]), Kernel::compile(loss, cpu().compile).run(), "jit loss");
  equal_bits(values(out[1]), Kernel::compile(grad, cpu().compile).run(), "jit gradient");
}

void into() {
  auto w = tensor({2}, {1, 1});
  auto f = jit([&](const TensorList &in) -> TensorList { return {in.at(0) + w, in.at(0) * w}; }, cpu());
  auto x = tensor({2}, {3, 4});
  auto a = zeros({2}), b = zeros({2});
  f.call_into({x}, {a, b});
  equal_bits(values(a), {4, 5}, "call_into first");
  equal_bits(values(b), {3, 4}, "call_into second");
  auto *storage = a->values().data();
  x->values()[0] = 10;
  f.call_into({x}, {a, b});
  check(a->values().data() == storage, "call_into reuses output storage");
  equal_bits(values(a), {11, 5}, "call_into replay");

  invalid([&] { f.call_into({x}, {a}); }, "too few outputs");
  invalid([&] { f.call_into({x}, {a, zeros({3})}); }, "output shape");
  invalid([&] { f.call_into({x}, {a, nullptr}); }, "null output");
  invalid([&] { f.call_into({x}, {a, a}); }, "duplicate output");
  invalid([&] { f.call_into({x}, {a, x + w}); }, "lazy output");
  invalid([&] { f.call_into({x}, {x, b}); }, "output aliases an input");
  invalid([&] { f.call_into({x}, {a, w}); }, "output aliases a closed-over parameter");
  // A failed call leaves the plan usable and the inputs unchanged.
  equal_bits(values(x), {10, 4}, "rejected call leaves inputs");
  f.call_into({x}, {a, b});
  equal_bits(values(b), {10, 4}, "plan still runs after rejections");
}

void rejected() {
  invalid([] { CompiledFunction(nullptr, cpu()); }, "empty function");
  auto zero = cpu();
  zero.max_specializations = 0;
  invalid([&] { jit([](const TensorList &in) { return in; }, zero); }, "zero specializations");

  auto f = jit([](const TensorList &in) -> TensorList { return {in.at(0) + tensor(1.0f)}; }, cpu());
  auto x = tensor({2}, {1, 2});
  invalid([&] { f({nullptr}); }, "null input");
  invalid([&] { f({x + x}); }, "lazy input");
  auto strided = tensor({2}, {1, 2});
  strided->strides = {2};
  invalid([&] { f({strided}); }, "non-contiguous input");
  check(f.traces() == 0, "invalid inputs never trace");

  auto none = jit([](const TensorList &) { return TensorList{}; }, cpu());
  invalid([&] { none({x}); }, "no outputs");
  auto null = jit([](const TensorList &) { return TensorList{nullptr}; }, cpu());
  invalid([&] { null({x}); }, "null output from the function");
  check(null.specializations() == 0, "failed traces are not cached");

  size_t calls = 0;
  auto throwing = jit([&](const TensorList &in) -> TensorList {
    if (++calls == 1) throw std::runtime_error("trace failure");
    return {in.at(0)};
  }, cpu());
  rejects_exactly<std::runtime_error>([&] { throwing({x}); }, "function errors propagate", "trace failure");
  check(throwing.specializations() == 0, "no plan after a failed trace");
  equal_bits(values(throwing({x})[0]), {1, 2}, "retrace after a failed trace");
  // Signatures include the input count; fn decides whether another arity works.
  rejects_exactly<std::out_of_range>([&] { throwing({}); }, "missing argument");

  auto moved = std::move(f);
  equal_bits(values(moved({x})[0]), {2, 3}, "moved-to function");
  rejects_exactly<std::logic_error>([&] { f({x}); }, "moved-from call", "function jit:");
  rejects_exactly<std::logic_error>([&] { f.traces(); }, "moved-from traces", "function jit:");
}

// CUDA is a construction-time choice; checking it does not touch the driver.
void cuda_construction() {
  auto identity = [](const TensorList &in) { return in; };
  FunctionOptions tuned{Device::cuda(0)};
  tuned.compile.cuda.tune.enabled = true;
  invalid([&] { jit(identity, tuned); }, "CUDA function tuning");
  FunctionOptions copies{Device::cuda(0)};
  copies.compile.cuda.reuse_device_buffers = false;
  invalid([&] { jit(identity, copies); }, "CUDA function without persistent buffers");
  FunctionOptions timed{Device::cuda(0)};
  timed.compile.cuda.graphs = timed.compile.cuda.stage_timing = true;
  invalid([&] { jit(identity, timed); }, "CUDA function graphs with stage timing");

  auto gpu = jit(identity, Device::cuda(0));
  rejects_exactly<std::logic_error>([&] { gpu.kernels({{2}}); }, "CUDA function kernels",
                                    "function jit:");
  check(!gpu.cuda_graphs({{2}}) && !gpu.cuda_timings({{2}}), "no CUDA program for unseen shapes");
  auto host = jit(identity, cpu());
  rejects_exactly<std::logic_error>([&] { host.cuda_graphs({{2}}); }, "CPU function CUDA graphs",
                                    "function jit:");
  rejects_exactly<std::logic_error>([&] { host.cuda_timings({{2}}); }, "CPU function CUDA timings",
                                    "function jit:");
}

FunctionOptions reuse_cpu() {
  auto options = cpu();
  options.reuse_outputs = true;
  return options;
}

void equal_outputs(const TensorList &a, const TensorList &b, const std::string &name) {
  check(a.size() == b.size(), name + " output count");
  for (size_t i = 0; i < a.size(); ++i) {
    check(a[i]->shape == b[i]->shape, name + " output shape");
    equal_bits(values(a[i]), values(b[i]), name + " output " + std::to_string(i));
  }
}

std::vector<const Tensor *> reads(const Kernel &kernel) {
  std::vector<const Tensor *> result;
  for (const auto &binding : kernel.generated().bindings)
    if (binding.role == BufferRole::Input) result.push_back(binding.input.get());
  return result;
}

// Only the dependency placeholder, not the producer's original inputs, feeds
// a reused reduction. This checks that equal results did not hide a fallback.
void reused_reduction(const Kernel &producer, const Kernel &consumer,
                      const std::string &name) {
  const auto inputs = reads(consumer);
  check(inputs.size() == 1, name + " has one input");
  for (const Tensor *input : reads(producer))
    check(input != inputs[0], name + " does not recompute the producer");
}

void reuse_replay() {
  check(!cpu().reuse_outputs, "output reuse is opt-in");
  auto w = tensor({3}, {0.5f, 1.0f, 2.0f});
  TensorList traced;
  auto expression = [&](const TensorList &in) -> TensorList {
    auto y = in.at(0) * w + in.at(1);
    auto row = sum(y, {1});
    return {y, sum(y), row, mean(y), sum(row)};
  };
  auto baseline = jit(expression, cpu());
  auto reused = jit([&](const TensorList &in) { return traced = expression(in); }, reuse_cpu());
  auto x = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
  auto bias = tensor({3}, {1, -1, 2});
  const auto x_owners = x.use_count(), bias_owners = bias.use_count();
  auto expected = baseline({x, bias});
  auto actual = reused({x, bias});
  equal_outputs(actual, expected, "reuse first call");
  equal_bits(values(actual[0]), {1.5f, 1, 8, 3, 4, 14}, "reuse expected producer");
  const auto *plan = reused.kernels({{2, 3}, {3}});
  check(plan && plan->size() == 5, "reuse preserves one kernel per output");
  for (size_t i : {1u, 2u, 3u}) reused_reduction((*plan)[0], (*plan)[i], "direct consumer");
  reused_reduction((*plan)[2], (*plan)[4], "chained reduction");
  check(reads((*baseline.kernels({{2, 3}, {3}}))[1]).size() == 3,
        "default reduction retains all producer inputs");
  check(traced[0]->op == Op::ADD && traced[1]->src.at(0) == traced[0] &&
        traced[2]->src.at(0) == traced[0] && traced[4]->src.at(0) == traced[2],
        "reuse leaves the caller's graph intact");
  auto original = traced[1];
  equal_bits(run_poisoned(Kernel::compile(original, cpu().compile), "original graph"), {0},
             "original graph still compiles with its zero trace inputs");

  x->values()[0] = -10;
  w->values()[1] = 3;
  bias->values()[2] = -4;
  expected = baseline({x, bias});
  reused.call_into({x, bias}, actual);
  equal_outputs(actual, expected, "reuse reads changed inputs and parameters");
  check(reused.traces() == 1 && baseline.traces() == 1, "reuse replays without retracing");
  check(x.use_count() == x_owners && bias.use_count() == bias_owners,
        "reuse does not retain caller inputs");
  for (const auto &out : actual) check(out.use_count() == 1, "reuse does not retain caller outputs");
  std::weak_ptr<Tensor> lifetime = actual[0];
  actual.clear();
  check(lifetime.expired(), "reused producer storage is released after the call");
}

void reuse_fallbacks() {
  auto expression = [](const TensorList &in) -> TensorList {
    auto x = in.at(0), y = x * tensor(3.0f);
    auto different = x * tensor(3.0f);
    auto constant = expand(tensor(4.0f), {3});
    return {sum(y), y, sum(different), y + tensor(1.0f), y,
            sum(y, {}), x, sum(x), constant, sum(constant)};
  };
  auto baseline = jit(expression, cpu());
  auto reused = jit(expression, reuse_cpu());
  auto x = tensor({3}, {1, -2, 4});
  equal_outputs(reused({x}), baseline({x}), "noneligible outputs");
  const auto &plan = *reused.kernels({{3}});
  const auto original = reads(plan[1]);
  for (size_t i : {0u, 2u, 3u, 4u, 5u, 6u, 7u})
    check(reads(plan[i]) == original, "noneligible output retains original input " + std::to_string(i));
  check(reads(plan[8]).empty() && reads(plan[9]).empty(),
        "input-free producer is not materialized for reuse");

  // Backend selection remains explicit; the opt-in flag leaves ASM unchanged.
#if defined(__x86_64__) || defined(_M_X64)
  auto asm_options = reuse_cpu();
  asm_options.compile.backend = Backend::ASM;
  auto assembly = jit([](const TensorList &in) -> TensorList {
    auto y = in.at(0) * tensor(3.0f);
    return {y, sum(y)};
  }, asm_options);
  auto out = assembly({x});
  equal_bits(values(out[1]), {9}, "ASM fallback result");
  const auto &asm_plan = *assembly.kernels({{3}});
  check(reads(asm_plan[0]) == reads(asm_plan[1]), "ASM fallback keeps independent compilation");
#endif
}

// Temporary storage aliases are restored even if an assertion throws: each
// Tensor still owns and deletes only its original allocation.
struct AliasStorage {
  Tensor &tensor;
  std::variant<float *, float> saved;
  AliasStorage(Tensor &t, float *data) : tensor(t), saved(t.data) { tensor.data = data; }
  ~AliasStorage() { tensor.data = saved; }
};

void reuse_failures() {
  auto w = tensor({2}, {10, 20});
  auto f = jit([&](const TensorList &in) -> TensorList {
    auto y = in.at(0) * tensor(2.0f);
    return {y, sum(y), w + tensor(1.0f)};
  }, reuse_cpu());
  auto x = tensor({2}, {3, 4}), a = zeros({2}), s = zeros({}), b = zeros({2});
  f.call_into({x}, {a, s, b});
  reused_reduction(f.kernels({{2}})->at(0), f.kernels({{2}})->at(1), "failure fixture reuse");
  a->values()[0] = -101; a->values()[1] = -102;
  s->values()[0] = -103;
  b->values()[0] = -104; b->values()[1] = -105;
  invalid([&] { f.call_into({x}, {x, s, b}); }, "reuse output aliases input");
  invalid([&] { f.call_into({x}, {w, s, b}); }, "reuse output aliases a later captured read");
  invalid([&] { f.call_into({x}, {a, s, a}); }, "reuse duplicate outputs");
  {
    AliasStorage alias(*s, a->values().data() + 1);
    invalid([&] { f.call_into({x}, {a, s, b}); }, "reuse partial output overlap");
  }
  {
    AliasStorage alias(*s, x->values().data() + 1);
    invalid([&] { f.call_into({x}, {a, s, b}); }, "reuse partial input overlap");
  }
  {
    AliasStorage alias(*s, w->values().data() + 1);
    invalid([&] { f.call_into({x}, {a, s, b}); }, "reuse partial captured overlap");
  }
  equal_bits(values(x), {3, 4}, "reuse alias rejections preserve input");
  equal_bits(values(w), {10, 20}, "reuse alias rejections preserve captured input");
  equal_bits(values(a), {-101, -102}, "reuse alias rejections precede producer writes");
  equal_bits(values(s), {-103}, "reuse alias rejections precede reduction writes");
  equal_bits(values(b), {-104, -105}, "reuse alias rejections precede later writes");

  // A malformed output span fails after the reduction binds its producer.
  // The guard must release that active dependency on the exceptional path.
  s->numel = 0;
  rejects_exactly<std::invalid_argument>([&] { f.call_into({x}, {a, s, b}); },
                                        "reuse active dependency failure", "jit:");
  s->numel = 1;
  check(x.use_count() == 1 && a.use_count() == 1,
        "active dependency failure releases dynamic bindings");
  f.call_into({x}, {a, s, b});
  equal_bits(values(s), {14}, "reuse recovers after active dependency failure");

  // Contiguous storage preflight succeeds, but the last kernel rejects a
  // changed captured shape after the reused reduction has already executed.
  w->shape = {1, 2}; w->strides = {2, 1};
  x->values()[0] = 8;
  rejects_exactly<std::invalid_argument>([&] { f.call_into({x}, {a, s, b}); },
                                        "reuse late execution failure", "jit:");
  w->shape = {2}; w->strides = {1};
  equal_bits(values(a), {16, 8}, "producer ran before late failure");
  equal_bits(values(s), {24}, "reused reduction ran before late failure");
  check(x.use_count() == 1 && a.use_count() == 1 && s.use_count() == 1 && b.use_count() == 1,
        "late failure releases dynamic bindings");
  f.call_into({x}, {a, s, b});
  equal_bits(values(b), {11, 21}, "reuse recovers after execution failure");

  size_t attempts = 0;
  auto failed_trace = jit([&](const TensorList &in) -> TensorList {
    auto y = in.at(0) * tensor(2.0f);
    if (++attempts == 1) return {y, sum(y), nullptr};
    return {y, sum(y)};
  }, reuse_cpu());
  invalid([&] { failed_trace({x}); }, "reuse incomplete trace");
  check(failed_trace.specializations() == 0, "failed reuse plan is not cached");
  equal_bits(values(failed_trace({x})[1]), {24}, "reuse retraces after failure");
}

void reuse_specialize() {
  auto options = reuse_cpu();
  options.max_specializations = 2;
  auto f = jit([](const TensorList &in) -> TensorList {
    auto y = in.at(0) * tensor(3.0f);
    return {y, sum(y)};
  }, options);
  for (int n : {1, 2, 1, 3}) {
    auto out = f({tensor({n}, std::vector<float>(n, 2.0f))});
    equal_bits(values(out[1]), {6.0f * n}, "reuse specialized reduction");
    reused_reduction(f.kernels({{n}})->at(0), f.kernels({{n}})->at(1), "specialized reuse");
  }
  check(f.traces() == 3 && f.specializations() == 2 && !f.kernels({{2}}),
        "reuse keeps LRU specialization semantics");
  equal_bits(values(f({tensor({2}, {4, 5})})[1]), {27}, "reuse evicted shape retraces");
  check(f.traces() == 4, "reuse retrace count");
  f.clear();
  check(f.specializations() == 0, "reuse clear drops dependencies");
  equal_bits(values(f({tensor({1}, {7})})[1]), {21}, "reuse works after clear");
}

void reuse_numerics() {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float tiny = std::numeric_limits<float>::denorm_min();
  auto a = tensor({3, 4}, {std::bit_cast<float>(uint32_t{0x3f800001}), 1e20f, -1e20f, tiny,
                          -0.0f, 0.0f, -tiny, tiny, inf, -inf, nan, 1.0f});
  auto b = tensor({3, 4}, {std::bit_cast<float>(uint32_t{0x3f7ffffe}), 1, 1, 1,
                          1, 1, 0.5f, 0.5f, 1, 1, 1, 0});
  auto c = tensor({3, 4}, {-1, 0, 0, 0, -0.0f, -0.0f, -0.0f, -0.0f, 0, 0, 0, -0.0f});
  auto expression = [](const TensorList &in) -> TensorList {
    auto y = in.at(0) * in.at(1) + in.at(2);
    return {y, sum(y, {1}), mean(y, {1}), (min)(y, {1}), (max)(y, {1})};
  };
  auto matrix_expression = [](const TensorList &in) -> TensorList {
    auto y = transpose(matmul(in.at(0), in.at(1)));
    return {y, sum(y, {1}), sum(y)};
  };
  TensorList matrix_inputs{tensor({2, 3}, {1.0f / 3, 1.0f / 7, 1.0f / 11, -1, 2, 3}),
                           tensor({3, 2}, {3, 1, 7, -1, -11, 2})};
  for (bool optimize : {false, true})
    for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      auto plain = cpu(), reuse = reuse_cpu();
      GraphCompileOptions graph; graph.optimize = optimize; graph.schedule = schedule;
      plain.compile.graph = graph; reuse.compile.graph = graph;
      auto baseline = jit(expression, plain), f = jit(expression, reuse);
      auto result = f({a, b, c});
      equal_outputs(result, baseline({a, b, c}), "reuse strict numerical edges");
      check(std::bit_cast<uint32_t>(result[0]->values()[0]) == 0,
            "reuse keeps multiply/add uncontracted");
      check(std::signbit(result[0]->values()[4]), "reuse preserves negative zero");
      auto matrix_baseline = jit(matrix_expression, plain), matrix = jit(matrix_expression, reuse);
      equal_outputs(matrix(matrix_inputs), matrix_baseline(matrix_inputs),
                    "reuse materialized transpose and matmul");
    }
  auto empty_expression = [](const TensorList &in) -> TensorList {
    auto y = exp(in.at(0));
    return {y, sum(y), mean(y)};
  };
  auto empty_baseline = jit(empty_expression, cpu()), empty = jit(empty_expression, reuse_cpu());
  equal_outputs(empty({zeros({0, 3})}), empty_baseline({zeros({0, 3})}), "reuse empty producer");
}
} // namespace

int main(int argc, char **argv) {
  try {
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (i + 1 < argc && a == "--work-root") config.root = argv[++i];
      else if (i + 1 < argc && a == "--cc") config.cc = argv[++i];
      else throw std::runtime_error("unknown/incomplete argument: " + a);
    }
    check(!config.root.empty() && !config.cc.empty(), "required test arguments");
    config.root = fs::absolute(config.root);
    fs::remove_all(config.root);
    fs::create_directories(config.root);
    replay();
    documented();
    specialize();
    matmul_selection_boundary();
    outputs();
    gradients_in_plan();
    into();
    rejected();
    cuda_construction();
    reuse_replay();
    reuse_fallbacks();
    reuse_failures();
    reuse_specialize();
    reuse_numerics();
    check(fs::is_empty(config.root), "kernels clean up their artifacts");
    fs::remove_all(config.root);
    std::cout << "Function JIT: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Function JIT failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
