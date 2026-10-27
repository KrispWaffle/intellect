#include "intellect.hpp"
#ifndef FUNCTION_HPP
#error "intellect.hpp must provide the function JIT"
#endif
#include "support/check.hpp"
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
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
    outputs();
    gradients_in_plan();
    into();
    rejected();
    check(fs::is_empty(config.root), "kernels clean up their artifacts");
    fs::remove_all(config.root);
    std::cout << "Function JIT: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Function JIT failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
