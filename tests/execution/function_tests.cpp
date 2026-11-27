#include "intellect.hpp"
#ifndef FUNCTION_HPP
#error "intellect.hpp must provide the function JIT"
#endif
#include "runtime/capture_hooks.hpp"
#include "support/check.hpp"
#include "support/equal_bits.hpp"
#include "support/poison.hpp"
#include "support/reference.hpp"
#include "support/state_scatter_cases.hpp"
#include <algorithm>
#include <thread>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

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

FunctionOptions cpu(Backend backend = Backend::C) {
  FunctionOptions o;
  o.compile = Device::cpu();
  o.compile.backend = backend;
  o.compile.native.compiler = config.cc;
  o.compile.native.work_root = config.root;
  return o;
}

std::vector<float> values(const std::shared_ptr<Tensor> &t) {
  auto v = t->values();
  return {v.begin(), v.end()};
}


template <class F> std::string invalid(F f, const std::string &what) {
  return rejects_exactly<std::invalid_argument>(f, what, "function jit:");
}

class Compiled {
public:
  Compiled() : previous(source_capture::on_compile) {
    kernels().clear();
    source_capture::on_compile = [](const GeneratedKernel &kernel) -> std::uint64_t {
      kernels().push_back(kernel);
      return kernels().size();
    };
  }
  ~Compiled() {
    source_capture::on_compile = previous;
    kernels().clear();
  }
  Compiled(const Compiled &) = delete;
  Compiled &operator=(const Compiled &) = delete;
  static std::vector<GeneratedKernel> &kernels() {
    static std::vector<GeneratedKernel> compiled;
    return compiled;
  }

private:
  std::uint64_t (*previous)(const GeneratedKernel &);
};

bool reads(const GeneratedKernel &kernel, const std::shared_ptr<Tensor> &tensor) {
  for (const auto &binding : kernel.bindings)
    if (binding.role == BufferRole::Input && binding.input == tensor) return true;
  return false;
}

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

  auto x = tensor({3}, {1, 1, 1}), y = tensor({3}, {1, 1, 1});
  auto before = x.use_count();
  f({x, y});
  check(x.use_count() == before, "inputs are not retained after a call");
  equal_bits(values(f({x, x})[0]), {101, 21, 31}, "repeated input");
  check(calls == 1, "repeated input reuses the plan");
}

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

  auto g = cpu();
  g.max_specializations = 2;
  size_t traced = 0;
  auto h = jit([&](const TensorList &in) -> TensorList { ++traced; return {in.at(0) + tensor(1.0f)}; }, g);
  h({tensor({1}, {0})});
  h({tensor({2}, {0, 0})});
  h({tensor({1}, {0})});
  h({tensor({3}, {0, 0, 0})});
  check(traced == 3 && h.specializations() == 2, "bounded cache");
  h({tensor({1}, {0})});
  h({tensor({3}, {0, 0, 0})});
  check(traced == 3, "the two most recent plans stay cached");
  equal_bits(values(h({tensor({2}, {4, 5})})[0]), {5, 6}, "evicted plan retraces");
  check(traced == 4, "least recently called plan was evicted");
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
  Compiled compiled;
  int iteration = 0;
  for (int n : {3, 4, 3, 4}) {
    auto a = zeros({1, 16}), b = zeros({16, n});
    for (size_t i = 0; i < a->values().size(); ++i)
      a->values()[i] = static_cast<float>(static_cast<int>((i + iteration) % 17) - 8) / 7.0f;
    for (size_t i = 0; i < b->values().size(); ++i)
      b->values()[i] = static_cast<float>(static_cast<int>((i + iteration) % 13) - 6) / 11.0f;
    const size_t before = compiled.kernels().size();
    auto product = values(f({a, b}).at(0));
    const bool fresh = iteration < 2;
    check(compiled.kernels().size() == before + (fresh ? 1 : 0),
          "a new matmul specialization compiles one stage");
    if (fresh) {
      const auto &plan = compiled.kernels().back().plan;
      check(plan.stages.size() == 1, "matmul specialization has one stage");
      const int width = n == 3 ? 0 : 4;
      check(plan.stages[0].schedule == (width ? unroll_flat(width) : StageSchedule{}),
            "matmul specialization crosses the automatic block boundary");
    }
    equal_bits(product, values(baseline({a, b}).at(0)),
               "matmul boundary replay " + std::to_string(iteration));
    const size_t count = iteration == 0 ? 1 : 2;
    check(f.traces() == count && f.specializations() == count,
          "only new matmul shapes trace and compile");
    ++iteration;
  }
}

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
}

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
  auto placeholder = std::make_shared<Tensor>(Op::ARRAY, std::vector<int>{2});
  invalid([&] { f({placeholder}); }, "input without storage");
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
  rejects_exactly<std::out_of_range>([&] { throwing({}); }, "missing argument");

  auto moved = std::move(f);
  equal_bits(values(moved({x})[0]), {2, 3}, "moved-to function");
  rejects_exactly<std::logic_error>([&] { f({x}); }, "moved-from call", "function jit:");
  rejects_exactly<std::logic_error>([&] { f.traces(); }, "moved-from traces", "function jit:");
}

void cuda_construction() {
  auto identity = [](const TensorList &in) { return in; };
  FunctionOptions copies{Device::cuda(0)};
  copies.compile.cuda.reuse_device_buffers = false;
  invalid([&] { jit(identity, copies); }, "CUDA function without persistent buffers");
  FunctionOptions timed{Device::cuda(0)};
  timed.compile.cuda.graphs = timed.compile.cuda.stage_timing = true;
  invalid([&] { jit(identity, timed); }, "CUDA function graphs with stage timing");
  for (FunctionOptions elsewhere : {cpu(), FunctionOptions{Device::cuda(0)}}) {
    elsewhere.compile.nerve.stage_timing = true;
    invalid([&] { jit(identity, elsewhere); }, "Nerve stage timing on another device");
  }

  auto gpu = jit(identity, Device::cuda(0));
  rejects_exactly<std::logic_error>([&] { gpu.kernels({{2}}); }, "CUDA function kernels",
                                    "function jit:");
  check(!gpu.cuda_graphs({{2}}) && !gpu.cuda_timings({{2}}), "no CUDA program for unseen shapes");
  rejects_exactly<std::logic_error>([&] { gpu.nerve_timings({{2}}); }, "CUDA function Nerve timings",
                                    "function jit:");
  auto host = jit(identity, cpu());
  rejects_exactly<std::logic_error>([&] { host.kernels({{2}}); }, "C function kernels",
                                    "function jit:");
  rejects_exactly<std::logic_error>([&] { host.cuda_graphs({{2}}); }, "CPU function CUDA graphs",
                                    "function jit:");
  rejects_exactly<std::logic_error>([&] { host.cuda_timings({{2}}); }, "CPU function CUDA timings",
                                    "function jit:");
  rejects_exactly<std::logic_error>([&] { host.nerve_timings({{2}}); }, "CPU function Nerve timings",
                                    "function jit:");
}

std::vector<std::vector<float>> separately(const CompiledFunction::Function &fn,
                                           const TensorList &inputs, const FunctionOptions &options) {
  std::vector<std::vector<float>> result;
  for (const auto &output : fn(inputs))
    result.push_back(run_poisoned(Kernel::compile(output, options.compile), "separate output"));
  return result;
}

void equal_outputs(const TensorList &actual, const std::vector<std::vector<float>> &expected,
                   const std::string &name) {
  check(actual.size() == expected.size(), name + " output count");
  for (size_t i = 0; i < actual.size(); ++i)
    equal_bits(values(actual[i]), expected[i], name + " output " + std::to_string(i));
}

HostTensor host(const std::shared_ptr<Tensor> &t) { return {t->shape, values(t)}; }

// C and LLVM run a function as one program, so a value two outputs share is
// computed once.
void shared_subexpression(Backend backend) {
  auto w = tensor({3, 4}, {0.5f, -1, 2, 0.25f, 1.5f, 3, -0.5f, 1, -2, 0.75f, 1, -1.25f});
  auto b = tensor({4}, {0.1f, -0.2f, 0.3f, 1});
  Compiled compiled;
  auto f = jit([&](const TensorList &in) -> TensorList {
    auto y = matmul(in.at(0), w) + b;
    return {y, sum(y, {1}), y * y, y, in.at(0), w};
  }, cpu(backend));
  auto x = tensor({2, 3}, {1, 2, -3, 0.5f, -4, 6});
  TensorList outputs{zeros({2, 4}), zeros({2}), zeros({2, 4}), zeros({2, 4}), zeros({2, 3}), zeros({3, 4})};
  const auto x_owners = x.use_count();
  for (int call = 0; call < 3; ++call) {
    const std::string name = std::string(backend == Backend::C ? "C" : "LLVM") + " shared subexpression call " + std::to_string(call);
    x->values()[0] = static_cast<float>(call) - 1.5f;
    w->values()[1] = 0.5f * static_cast<float>(call);
    for (const auto &out : outputs)
      std::fill(out->values().begin(), out->values().end(), std::nanf(""));
    f.call_into({x}, outputs);
    const auto y = host_binary('+', host_matmul(host(x), host(w)), host(b));
    equal_bits(values(outputs[0]), y.values, name + " y");
    equal_bits(values(outputs[1]), host_reduce(y, ReduceKind::Sum, {1}, false).values, name + " row sums");
    equal_bits(values(outputs[2]), host_binary('*', y, y).values, name + " square");
    equal_bits(values(outputs[3]), y.values, name + " repeated y");
    equal_bits(values(outputs[4]), values(x), name + " input passthrough");
    equal_bits(values(outputs[5]), values(w), name + " captured passthrough");
  }
  check(f.traces() == 1, "the shared function traced once");
  size_t readers = 0;
  for (const auto &kernel : compiled.kernels())
    readers += reads(kernel, b);
  check(readers == 1, "one stage reads b, so y runs once per call");
  check(x.use_count() == x_owners, "the plan does not retain its input");
  rejects<std::logic_error>([&] { f.kernels({{2, 3}}); }, "a program has no per-output kernels");
}

// An LLVM program shares a file per CPU among its stages, each declaration
// of a math function once in it, so a program of more than two stages a CPU,
// each calling tanhf (exp is an intrinsic, which clang lets a file declare
// twice), must compile, without the module cache, and give each output the
// bits of that output compiled as a kernel of its own, with the cache.
void llvm_program_files() {
  const int outputs = 2 * int(std::max(1u, std::thread::hardware_concurrency())) + 1;
  auto options = cpu(Backend::LLVM);
  options.compile.native.compile_cache_directory.clear();
  auto x = tensor({4}, {0.5f, -1.25f, 2, 0.125f});
  auto build = [](const std::shared_ptr<Tensor> &in, int i) { return tanh(in * tensor(0.01f * float(i + 1))); };
  auto f = jit([&](const TensorList &in) {
    TensorList all;
    for (int i = 0; i < outputs; ++i) all.push_back(build(in.at(0), i));
    return all;
  }, options);
  const auto results = f({x});
  check(results.size() == size_t(outputs), "LLVM program of two stages a CPU: every output");
  const CompileOptions reference = cpu(Backend::LLVM).compile;
  for (int i = 0; i < outputs; ++i)
    equal_bits(values(results[i]), Kernel::compile(build(x, i), reference).run(),
               "LLVM program of two stages a CPU: output " + std::to_string(i) + " has its own kernel's bits");
}

void per_output_kernels() {
#if defined(__x86_64__) || defined(_M_X64)
  auto options = cpu();
  options.compile.backend = Backend::ASM;
  TensorList traced;
  auto assembly = jit([&](const TensorList &in) -> TensorList {
    traced = in;
    auto y = in.at(0) * tensor(3.0f);
    return {y, sum(y)};
  }, options);
  auto out = assembly({tensor({3}, {1, -2, 4})});
  equal_bits(values(out[0]), {3, -6, 12}, "ASM product");
  equal_bits(values(out[1]), {9}, "ASM sum");
  const auto *plan = assembly.kernels({{3}});
  check(plan && plan->size() == 2, "ASM compiles a kernel per output");
  check(reads((*plan)[0].generated(), traced.at(0)) && reads((*plan)[1].generated(), traced.at(0)),
        "the ASM sum recomputes the product from the input");
  check(!assembly.kernels({{4}}), "no ASM plan for unseen shapes");
  assembly({tensor({4}, {1, 2, 3, 4})});
  check(plan->size() == 2 && plan == assembly.kernels({{3}}),
        "a new signature keeps earlier kernels() pointers");
#endif
}

void program_failures() {
  auto w = tensor({2}, {10, 20});
  auto f = jit([&](const TensorList &in) -> TensorList {
    auto y = in.at(0) * tensor(2.0f);
    return {y, sum(y), w + tensor(1.0f)};
  }, cpu());
  auto x = tensor({2}, {3, 4}), a = zeros({2}), s = zeros({}), b = zeros({2});
  f.call_into({x}, {a, s, b});
  a->values()[0] = -101; a->values()[1] = -102;
  s->values()[0] = -103;
  b->values()[0] = -104; b->values()[1] = -105;
  invalid([&] { f.call_into({x}, {x, s, b}); }, "output aliases input");
  invalid([&] { f.call_into({x}, {w, s, b}); }, "output aliases a later captured read");
  invalid([&] { f.call_into({x}, {a, s, a}); }, "duplicate outputs");
  equal_bits(values(x), {3, 4}, "rejections preserve input");
  equal_bits(values(w), {10, 20}, "rejections preserve captured input");
  equal_bits(values(a), {-101, -102}, "rejections precede the first write");
  equal_bits(values(s), {-103}, "rejections precede the reduction write");
  equal_bits(values(b), {-104, -105}, "rejections precede later writes");
  check(x.use_count() == 1 && a.use_count() == 1 && s.use_count() == 1 && b.use_count() == 1,
        "failed calls retain nothing");
  f.call_into({x}, {a, s, b});
  equal_bits(values(s), {14}, "the plan recovers after failures");
  equal_bits(values(b), {11, 21}, "the plan reads its captured tensor after failures");

  size_t attempts = 0;
  auto failed_trace = jit([&](const TensorList &in) -> TensorList {
    auto y = in.at(0) * tensor(2.0f);
    if (++attempts == 1) return {y, sum(y), nullptr};
    return {y, sum(y)};
  }, cpu());
  invalid([&] { failed_trace({x}); }, "incomplete trace");
  check(failed_trace.specializations() == 0, "failed plan is not cached");
  equal_bits(values(failed_trace({x})[1]), {14}, "retraces after failure");
}

void documented_write_back() {
  auto w = tensor({2, 1}, {0.5f, -1.0f});
  auto x = tensor({4, 2}, {1, 2, 3, 4, -1, 0.5f, 2, -3});
  auto y = tensor({4, 1}, {1, 0, -2, 0.5f});
  auto options = cpu();
  options.write_back = {w};
  auto step = jit([&](const TensorList &) -> TensorList {
    auto error = matmul(x, w) - y;
    auto loss = mean(error * error);
    auto grad = gradients(loss, {w}).at(0);
    return {loss, w - tensor(0.1f) * grad};
  }, options);
  for (int call = 0; call < 3; ++call) {
    auto error = matmul(x, w) - y;
    auto loss = mean(error * error);
    const auto expected_loss = Kernel::compile(loss, cpu().compile).run();
    const auto expected_w =
        Kernel::compile(w - tensor(0.1f) * gradients(loss, {w}).at(0), cpu().compile).run();
    const auto out = step({});
    check(out.size() == 1, "a write_back call returns only its outputs");
    equal_bits(values(out[0]), expected_loss, "documented step loss " + std::to_string(call));
    equal_bits(values(w), expected_w, "documented step weights " + std::to_string(call));
  }
  check(step.traces() == 1, "the step traced once");
}

void write_back() {
  auto w = tensor({3}, {1, 2, 3}), m = tensor({3}, {0.5f, -1, 4});
  auto x = tensor({3}, {2, 0.25f, -1});
  auto options = cpu();
  options.write_back = {w, m};
  auto step = jit([&](const TensorList &in) -> TensorList {
    return {sum(w * m), w - m, m * tensor(0.5f) + in.at(0) * w};
  }, options);
  std::vector<float> hw{1, 2, 3}, hm{0.5f, -1, 4};
  auto loss = zeros({});
  for (int call = 0; call < 3; ++call) {
    x->values()[0] = static_cast<float>(call);
    float expected = 0;
    std::vector<float> nw(3), nm(3);
    for (size_t i = 0; i < 3; ++i) {
      volatile float product = hw[i] * hm[i];
      expected += product;
      volatile float half = hm[i] * 0.5f, scaled = x->values()[i] * hw[i];
      nm[i] = half + scaled;
      nw[i] = hw[i] - hm[i];
    }
    loss->values()[0] = std::nanf("");
    step.call_into({x}, {loss});
    const std::string name = "write_back call " + std::to_string(call);
    equal_bits(values(loss), {expected}, name + " loss reads the old state");
    equal_bits(values(w), nw, name + " new w reads the old m");
    equal_bits(values(m), nm, name + " new m reads the old w");
    hw = nw;
    hm = nm;
  }
  m->shape = {1, 3};
  invalid([&] { step({x}); }, "write_back tensor changed shape");
  m->shape = {3};
  {
    auto counter = zeros({});
    auto counter_options = cpu();
    counter_options.write_back = {counter};
    auto count = jit([&](const TensorList &) -> TensorList {
      return {counter * tensor(2.0f), counter + tensor(1.0f)};
    }, counter_options);
    invalid([&] { count.call_into({}, {counter}); }, "output is a write_back tensor");
  }
  equal_bits(values(w), hw, "rejected calls keep w");
  equal_bits(values(m), hm, "rejected calls keep m");
  rejects_exactly<std::logic_error>([&] { step.download_state(); }, "download without residency",
                                    "function jit:");
  rejects_exactly<std::logic_error>([&] { step.upload_state(); }, "upload without residency",
                                    "function jit:");
}

void write_back_values() {
  auto a = tensor({2}, {1, 2}), b = tensor({2}, {3, 4}), c = tensor({2}, {5, 6});
  auto unread = tensor({2}, {7, 8});
  auto options = cpu();
  options.write_back = {a, b, c, unread};
  auto step = jit([&](const TensorList &) -> TensorList {
    auto total = a + b;
    return {total, a, total, b, total};
  }, options);
  auto out = step({});
  equal_bits(values(out[0]), {4, 6}, "output");
  equal_bits(values(a), {1, 2}, "unchanged tensor");
  equal_bits(values(b), {4, 6}, "new value shared with an output");
  equal_bits(values(c), {3, 4}, "new value read from another tensor's old value");
  equal_bits(values(unread), {4, 6}, "tensor the function does not read");
  out = step({});
  equal_bits(values(out[0]), {5, 8}, "second output reads the new b");
  equal_bits(values(b), {5, 8}, "second b");
  equal_bits(values(c), {4, 6}, "second c reads the old b");

  auto only = cpu();
  only.write_back = {c};
  auto update = jit([&](const TensorList &) -> TensorList { return {c * tensor(2.0f)}; }, only);
  check(update({}).empty(), "no outputs");
  equal_bits(values(c), {8, 12}, "update without outputs");
}

void write_back_rejected() {
  auto w = tensor({2}, {1, 2}), other = tensor({2}, {3, 4});
  auto identity = [](const TensorList &in) { return in; };
  auto options = cpu();
  options.write_back = {nullptr};
  invalid([&] { jit(identity, options); }, "null write_back tensor");
  options.write_back = {w + w};
  invalid([&] { jit(identity, options); }, "lazy write_back tensor");
  options.write_back = {w, other, w};
  invalid([&] { jit(identity, options); }, "repeated write_back tensor");
  options.write_back = {w, other};
  auto few = jit([&](const TensorList &) -> TensorList { return {w}; }, options);
  invalid([&] { few({}); }, "fewer results than write_back tensors");
  auto shaped = jit([&](const TensorList &) -> TensorList { return {w, sum(other)}; }, options);
  invalid([&] { shaped({}); }, "new value of another shape");
  auto null = jit([&](const TensorList &) -> TensorList { return {w, nullptr}; }, options);
  invalid([&] { null({}); }, "null new value");
  check(few.specializations() == 0 && shaped.specializations() == 0 && null.specializations() == 0,
        "failed traces are not cached");
  equal_bits(values(w), {1, 2}, "rejections keep w");
  equal_bits(values(other), {3, 4}, "rejections keep other");
  options.resident = true;
  options.compile.backend = Backend::ASM;
  invalid([&] { jit(identity, options); }, "resident needs a program");
}

void resident_function(Backend backend) {
  auto w = tensor({3}, {1, 2, 3}), x = tensor({3}, {2, -1, 0.5f});
  auto options = cpu(backend);
  options.write_back = {w};
  options.resident = true;
  auto step = jit([&](const TensorList &in) -> TensorList {
    return {sum(w * in.at(0)), w - in.at(0) * tensor(0.5f)};
  }, options);
  step.download_state();
  step.upload_state();
  check(step.specializations() == 0, "state transfers before the first call trace nothing");
  std::vector<float> state{1, 2, 3};
  auto expect_step = [&](const std::string &name) {
    float loss = 0;
    for (size_t i = 0; i < 3; ++i) {
      volatile float product = state[i] * x->values()[i];
      loss += product;
      volatile float half = x->values()[i] * 0.5f;
      state[i] -= half;
    }
    equal_bits(values(step({x})[0]), {loss}, name);
  };
  expect_step("first call uploads the host state");
  const float nan = std::nanf("");
  std::fill(w->values().begin(), w->values().end(), nan);
  expect_step("a call reads the program's state, not the host's");
  equal_bits(values(w), {nan, nan, nan}, "calls do not write the host state");
  step.download_state();
  equal_bits(values(w), state, "download_state publishes the state");

  expect_step("an update that is never downloaded");
  w->values()[0] = 10;
  state = values(w);
  step.upload_state();
  expect_step("upload_state replaces the program's state");
  step.download_state();
  equal_bits(values(w), state, "the uploaded state was updated");

  w->shape = {1, 3};
  invalid([&] { step.upload_state(); }, "upload of a reshaped tensor");
  invalid([&] { step.download_state(); }, "download into a reshaped tensor");
  w->shape = {3};
  expect_step("a rejected upload keeps the state");
  invalid([&] { step({tensor({2}, {1, 1})}); }, "other input shapes");
  check(step.specializations() == 1, "a resident function keeps one plan");

  step.download_state();
  state = values(w);
  expect_step("an update clear() discards");
  step.clear();
  state = values(w);
  expect_step("after clear, the host state");
  step.download_state();
  equal_bits(values(w), state, "download after clear");

  auto eager = jit([&](const TensorList &) -> TensorList { return {w * tensor(2.0f)}; }, options);
  eager.compile({});
  check(eager.traces() == 1 && eager.specializations() == 1, "compile traces once");
  const auto uploaded = values(w);
  std::fill(w->values().begin(), w->values().end(), nan);
  check(eager({}).empty(), "a resident update without outputs");
  eager.download_state();
  equal_bits(values(w), {2 * uploaded[0], 2 * uploaded[1], 2 * uploaded[2]},
             "compile uploaded the state");
}

std::optional<size_t> allocated_bytes() {
#if defined(__GLIBC__)
  const auto info = mallinfo2();
  return info.uordblks + info.hblkhd;
#else
  return std::nullopt;
#endif
}

// A resident function holds each state once, so a step that scatters one row
// into a table allocates the table's size, not twice that.
void resident_scatter_storage() {
  auto unkept = cpu();
  unkept.in_place_states = true;
  invalid([&] { jit([](const TensorList &in) { return in; }, unkept); }, "in_place_states without resident");
  constexpr size_t megabytes = 64, table = megabytes << 20;
  constexpr int rows = static_cast<int>(table / (64 * sizeof(float)));
  const auto empty = allocated_bytes();
  auto cache = zeros({rows, 64});
  // An allocator that does not report the table, as a sanitizer's does not, cannot count its copies.
  if (!empty || *allocated_bytes() - *empty < table)
    return;
  auto options = cpu();
  options.write_back = {cache};
  options.resident = true;
  auto step = jit([&](const TensorList &in) -> TensorList {
    return {in.at(1) + in.at(1), scatter(cache, in.at(0), in.at(1))};
  }, options);
  const TensorList call{tensor({1}, {3}), tensor({1, 64}, std::vector<float>(64, 2.0f))};
  const auto before = *allocated_bytes();
  step(call);
  const size_t held = *allocated_bytes() - before;
  check(held >= table && held < table + table / 2,
        "a resident scatter holds its " + std::to_string(megabytes) + " MiB table once, not " +
            std::to_string(held >> 20) + " MiB");
  step.download_state();
  check(cache->values()[3 * 64] == 2.0f && cache->values()[4 * 64] == 0.0f, "the row was written");
}

void resident_captured() {
  constexpr int n = 1 << 22;
  auto p = tensor({n}, std::vector<float>(n, 0.25f)), count = tensor({1}, {0}), fixed = tensor({1}, {2});
  auto options = cpu();
  options.write_back = {count, fixed};
  options.resident = true;
  auto step = jit([&](const TensorList &in) -> TensorList {
    return {sum(p) * fixed + in.at(0), count + tensor(1.0f), fixed};
  }, options);
  auto x = tensor({1}, {1});
  step.compile({{1}});
  const auto before = allocated_bytes();
  equal_bits(values(step({x})[0]), {0x1p21f + 1}, "a call reads the captured tensor");
  const std::span<float> kept = p->values();
  kept[0] = 4.25f;
  fixed->values()[0] = 100;
  equal_bits(values(step({x})[0]), {0x1p21f + 9},
             "a call reads a captured tensor in place, and the program's state, not the host's");
  const auto after = allocated_bytes();
  if (before && after)
    check(*after < *before + n * sizeof(float) / 2,
          "calls allocate no copy of a " + std::to_string(n * sizeof(float) >> 20) + " MiB captured tensor");
  step.download_state();
  equal_bits(values(count), {2}, "the state counted both calls");
}

void write_back_kernels() {
#if defined(__x86_64__) || defined(_M_X64)
  auto w = tensor({2}, {1, 2}), m = tensor({2}, {3, -4});
  auto options = cpu();
  options.compile.backend = Backend::ASM;
  options.write_back = {w, m};
  auto step = jit([&](const TensorList &) -> TensorList {
    return {sum(w), w - m, m + w};
  }, options);
  auto out = step({});
  equal_bits(values(out[0]), {3}, "ASM output");
  equal_bits(values(w), {-2, 6}, "ASM new w reads old m");
  equal_bits(values(m), {4, -2}, "ASM new m reads old w");
  const auto *plan = step.kernels({});
  check(plan && plan->size() == 3, "a kernel per output and per new value");
#endif
}

void program_numerics() {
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
  const TensorList inputs{a, b, c};
  const TensorList matrix_inputs{tensor({2, 3}, {1.0f / 3, 1.0f / 7, 1.0f / 11, -1, 2, 3}),
                                 tensor({3, 2}, {3, 1, 7, -1, -11, 2})};
  for (bool optimize : {false, true})
    for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      auto options = cpu();
      GraphCompileOptions graph; graph.optimize = optimize; graph.schedule = schedule;
      options.compile.graph = graph;
      auto result = jit(expression, options)(inputs);
      equal_outputs(result, separately(expression, inputs, options), "strict numerical edges");
      check(std::bit_cast<uint32_t>(result[0]->values()[0]) == 0,
            "the program keeps multiply/add uncontracted");
      check(std::signbit(result[0]->values()[4]), "the program preserves negative zero");
      equal_outputs(jit(matrix_expression, options)(matrix_inputs),
                    separately(matrix_expression, matrix_inputs, options),
                    "materialized transpose and matmul");
    }
  auto empty_expression = [](const TensorList &in) -> TensorList {
    auto y = exp(in.at(0));
    return {y, sum(y), mean(y)};
  };
  const TensorList empty_inputs{zeros({0, 3})};
  const float poison = std::bit_cast<float>(0xdeadbeefu);
  const TensorList written{zeros({0, 3}), tensor({}, {poison}), tensor({}, {poison})};
  jit(empty_expression, cpu()).call_into(empty_inputs, written);
  equal_outputs(written, separately(empty_expression, empty_inputs, cpu()), "empty producer");
}
}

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
    shared_subexpression(Backend::C);
    shared_subexpression(Backend::LLVM);
    llvm_program_files();
    per_output_kernels();
    program_failures();
    documented_write_back();
    write_back();
    write_back_values();
    write_back_rejected();
    resident_function(Backend::C);
    resident_function(Backend::LLVM);
    resident_captured();
    state_scatter::run_all(cpu(), true);
    state_scatter::run_all(cpu(Backend::LLVM), true);
    auto copying = cpu();
    copying.in_place_states = false;
    state_scatter::run_all(copying, false);
    resident_scatter_storage();
    write_back_kernels();
    program_numerics();
    check(fs::is_empty(config.root), "kernels clean up their artifacts");
    fs::remove_all(config.root);
    std::cout << "Function JIT: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Function JIT failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
