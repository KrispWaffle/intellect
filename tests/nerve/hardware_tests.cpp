#include "intellect.hpp"
#include "backends/cuda/runtime_test.hpp"
#include "backends/nerve/device_internal.hpp"
#include "backends/nerve/jit.hpp"
#include "backends/nerve/program_internal.hpp"
#include "runtime/capture_hooks.hpp"
#include "runtime/program.hpp"
#include "runtime/program_storage.hpp"
#include "support/check.hpp"
#include "support/cuda_ops.hpp"
#include "support/cuda_poison.hpp"
#include "support/numeric_cases.hpp"
#include "support/poison.hpp"
#include "support/reference.hpp"
#include "support/strict_sums.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <utility>

static NerveContext &shared_context() {
  static NerveContext context = NerveContext::create();
  return context;
}

static void matches(const std::vector<float> &got, const std::vector<float> &want, float tolerance, const std::string &name) {
  check(got.size() == want.size(), name + " size");
  for (size_t i = 0; i < got.size(); ++i)
    check(host_matches(got[i], want[i], tolerance),
          name + " element " + std::to_string(i) + ": " + std::to_string(got[i]) + ", expected " + std::to_string(want[i]));
}

static void equal_bits(const std::vector<float> &a, const std::vector<float> &b, const std::string &name) {
  check(a.size() == b.size(), name + " size");
  for (size_t i = 0; i < a.size(); ++i)
    if (!(std::isnan(a[i]) && std::isnan(b[i])) && std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i]))
      check(false, name + " element " + std::to_string(i) + ": " + std::to_string(a[i]) + " and " + std::to_string(b[i]));
}

static void numeric_corpus() {
  const auto cases = numeric_cases();
  size_t runs = 0, launches = 0, reordered = 0, failures = 0;
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
    for (const auto &c : cases) each_case(failures, c.name + (mode == ScheduleMode::Baseline ? " baseline" : " default"), [&] {
      Tensors inputs;
      for (const auto &h : c.inputs) inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
      GenerateOptions options{genType::CUDA};
      options.schedule = mode;
      options.kernel_name = "test_" + c.name;
      const auto generated = generate(c.build(inputs), options);
      const std::string name = c.name + (mode == ScheduleMode::Baseline ? " baseline" : " default");
      const auto expected = c.ref(c.inputs).values;
      NerveOptions nerve;
      nerve.context = shared_context();
      auto kernel = NerveKernel::compile(generated, nerve);
      launches += kernel.generated().launches.size();
      const auto got = run_poisoned(kernel, name);
      equal_bits(run_cuda_poisoned<NerveKernel, NerveDeviceInput>(kernel, name + " on device buffers"), got, name + " on device buffers");
      if (std::none_of(generated.plan.stages.begin(), generated.plan.stages.end(), reassociates)) {
        matches(got, expected, c.tolerance(), name);
      } else {
        ++reordered;
        matches(run_poisoned(NerveKernel::compile(strict_sums(generated), nerve), name + " strict sums"), expected, c.tolerance(),
                name + " strict sums");
        equal_bits(got, kernel.run(), name + " repeat");
      }
      ++runs;
    });
  check(failures == 0, "every numeric case matches its host reference");
  check(runs == 2 * cases.size() && cases.size() > 100, "the whole numeric corpus ran under both schedules");
  check(launches > runs, "the corpus has multi-stage kernels");
  std::cout << "nerve numeric corpus: " << runs << " kernels, " << launches << " launches, " << reordered << " with reordered sums\n";
}

static void nan_and_signed_zero_comparisons() {
  const float a = std::bit_cast<float>(0x3fd6e74au);
  const float qnan = std::bit_cast<float>(0x7fc00000u);
  const float nqnan = std::bit_cast<float>(0xffc00001u);
  const float snan = std::bit_cast<float>(0x7f800001u);
  const auto x = tensor({8}, {qnan, nqnan, snan, -0.0f, +0.0f, -1.0f, +1.0f, -5.0f});
  const auto x4 = tensor({4}, {qnan, nqnan, +0.0f, -0.0f});
  const auto finite_rows = tensor({2, 64}, std::vector<float>(128, 1.0f));
  std::vector<float> nan_row_values(128, 2.0f);
  nan_row_values[5] = qnan;
  const auto nan_rows = tensor({2, 64}, nan_row_values);
  const auto u8_rows = packed({2, 64}, StorageType::U8, std::vector<std::uint8_t>(128, 0));
  const auto u8 = packed({8}, StorageType::U8, {0, 1, 2, 3, 0, 1, 2, 255});
  const auto scatter_ids = tensor({8}, {0, 2, 4, 6, 8, 10, 12, 14});
  const auto zero_rows = tensor({4, 8}, std::vector<float>(32, 0.0f));
  const auto x_rows = tensor({4, 4}, {-1.0f, -2.0f, -3.0f, -4.0f, 1.0f, 2.0f, 3.0f, 4.0f,
                                      -0.0f, +0.0f, -0.5f, 0.5f, qnan, -1.0f, 1.0f, 0.0f});
  const auto k1 = maximum(tensor(1.0f), tensor(1.0f));
  const auto doubled = minimum(x, tensor(1.0f)) * tensor(2.0f);
  const auto halved = minimum(x, tensor(1.0f)) / tensor(2.0f);
  const std::vector<std::pair<std::string, TensorPtr>> cases = {
      {"minimum(-a, abs(x))", minimum(tensor(-a), abs(x))},
      {"minimum(abs(x), +0)", minimum(abs(x), tensor(0.0f))},
      {"less(-a, abs(x))", less(tensor(-a), abs(x))},
      {"min(pad(abs(x), -a))", min(pad(abs(x4), {{1, 0}}, -a))},
      {"row minimum(-a, abs(x))", (finite_rows - sum(finite_rows, {1}, true)) + minimum(tensor(-a), abs(nan_rows))},
      {"row where(u8, u8 - sum, maximum(u8, -0))",
       where(u8_rows, u8_rows - sum(u8_rows, {1}, true), maximum(u8_rows, tensor(-0.0f)))},
      {"where(less(x, 0), 1, -0)", where(less(x, tensor(0.0f)), tensor(1.0f), tensor(-0.0f))},
      {"where(less(x, +0), x, +0)", where(less(x, tensor(0.0f)), x, tensor(0.0f))},
      {"where after minimum * 2", where(less(doubled, tensor(0.0f)), doubled, tensor(0.0f))},
      {"reciprocal of where after minimum / 2",
       tensor(1.0f) / where(less(halved, tensor(0.0f)), halved, tensor(0.0f))},
      {"where(less(x, -0), x, +0)", where(less(x, tensor(-0.0f)), x, tensor(0.0f))},
      {"where(less(x, less(x, x)), x, +0)", where(less(x, less(x, x)), x, tensor(0.0f))},
      {"where(less(x, minimum(+0, u8)), x, +0)", where(less(x, minimum(tensor(0.0f), u8)), x, tensor(0.0f))},
      {"where(less(minimum(u8, -0), x), x, -0)", where(less(minimum(u8, tensor(-0.0f)), x), x, tensor(-0.0f))},
      {"where(less(x, relu(x)), x, +0)", where(less(x, relu(x)), x, tensor(0.0f))},
      {"where(equal(u8, 2), u8 * -0.5, -0)", where(equal(u8, tensor(2.0f)), u8 * tensor(-0.5f), tensor(-0.0f))},
      {"scatter(-0, ids, -1)", scatter(expand(tensor(-0.0f), {64, 64}), scatter_ids, expand(tensor(-1.0f), {8, 64}))},
      {"where(minimum(less(x, +0), 2), x, +0)",
       where(minimum(less(x, tensor(0.0f)), tensor(2.0f)), x, tensor(0.0f))},
      {"where(where(1, less(x, +0), +0), x, +0)",
       where(where(tensor(1.0f), less(x, tensor(0.0f)), tensor(0.0f)), x, tensor(0.0f))},
      {"where(1 * -1, -less(x, +0), 0 * -1)",
       where(tensor(1.0f) * tensor(-1.0f), -less(x, tensor(0.0f)), tensor(0.0f) * tensor(-1.0f))},
      {"where(1 * -1, -equal(x, +0), 0 * -1)",
       where(tensor(1.0f) * tensor(-1.0f), -equal(x, tensor(0.0f)), tensor(0.0f) * tensor(-1.0f))},
      {"max(where(mask, 1, 1 * -0))", max(where(zero_rows, tensor(1.0f), tensor(1.0f) * tensor(-0.0f)), {1})},
      {"max(1 / where(x < 0, k1 * -0, k1))",
       max(tensor(1.0f) / where(less(x_rows, tensor(0.0f)), k1 * tensor(-0.0f), k1), {1})},
      {"minimum(where(less(x, 0), -0, 5), 1)",
       minimum(where(less(x, tensor(0.0f)), tensor(-0.0f), tensor(5.0f)), tensor(1.0f))},
  };
  NerveOptions nerve;
  nerve.context = shared_context();
  for (const auto &[name, expr] : cases) {
    for (bool optimize : {false, true}) {
      CompileOptions c;
      c.backend = Backend::C;
      c.graph.emplace();
      c.graph->optimize = optimize;
      const auto reference = Kernel::compile(expr, c).run();
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        GenerateOptions go{genType::CUDA};
        go.optimize = optimize;
        go.schedule = mode;
        const auto actual = NerveKernel::compile(generate(expr, go), nerve).run();
        equal_bits(actual, reference,
                   "nerve " + name + (optimize ? " opt" : " unopt") +
                       (mode == ScheduleMode::Baseline ? " baseline" : " default"));
      }
    }
  }
}

static void large_graphs_match_cuda() {
  HostRandom rng(20261116);
  auto input = [&](std::vector<int> shape) {
    auto h = host_random(rng, std::move(shape));
    return std::make_shared<Tensor>(h.shape, h.values);
  };
  struct Case {
    std::string name;
    TensorPtr out;
  };
  std::vector<Case> cases;
  {
    auto a = input({512, 24}), b = input({24, 1024}), bias = input({1024});
    cases.push_back({"matmul with a bias", matmul(a, b) + bias});
  }
  {
    auto a = input({1000, 1000}), b = input({1000, 1000});
    cases.push_back({"sum of a million", sum(a * b, {0, 1}, true)});
  }
  cases.push_back({"row means", mean(input({300, 4000}), {-1}, true)});
  {
    auto x = input({2, 4, 64, 64}), w = input({16, 4, 3, 3}), bias = input({16});
    cases.push_back({"3x3 convolution", nn::conv2d(x, w, bias, 1, 1)});
  }
  {
    auto a = input({70000}), b = input({70000}), c = input({70000});
    cases.push_back({"math library", exp(a * tensor(0.1f)) + sin(b) + tanh(c)});
  }
  {
    auto q = input({2, 4, 128, 16}), k = input({2, 4, 128, 16});
    cases.push_back({"attention scores", matmul(q, permute(k, {0, 1, 3, 2})) * tensor(0.25f)});
  }
  {
    TensorPtr y = input({50000});
    for (int step = 0; step < 12; ++step) y = y - mean(y, {-1}, true) + tensor(1.0f);
    cases.push_back({"a chain of dependent stages", y});
  }
  size_t blocks = 0, shared = 0;
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
    for (const auto &c : cases) {
      const std::string name = c.name + (mode == ScheduleMode::Baseline ? " baseline" : " default");
      GenerateOptions options{genType::CUDA};
      options.schedule = mode;
      const auto generated = generate(c.out, options);
      for (const auto &launch : generated.launches) {
        blocks = std::max<size_t>(blocks, launch.grid_x);
        shared += launch.shared_bytes != 0 || generated.source.find("__shared__") != std::string::npos;
      }
      NerveOptions nerve;
      nerve.context = shared_context();
      const auto got = run_poisoned(NerveKernel::compile(generated, nerve), name);
      const auto want = run_poisoned(CudaJitKernel::compile(generated), name + " on CUDA");
      size_t nonzero = 0;
      for (float v : want) nonzero += v != 0;
      check(nonzero * 10 > want.size() * 9, name + " reference is nonzero where a zero would pass");
      equal_bits(got, want, name + " against the CUDA backend");
    }
  check(blocks > 100, "a launch spans more than a hundred blocks");
  check(shared > 0, "a kernel uses shared memory");
}

static void many_pointer_arguments() {
  HostRandom rng(20261118);
  for (size_t bindings : {544, 545, 4095}) {
    const std::string name = std::to_string(bindings) + " pointer arguments";
    TensorPtr out;
    for (size_t i = 0; i + 1 < bindings; ++i) {
      auto h = host_random(rng, {256});
      auto x = std::make_shared<Tensor>(h.shape, h.values);
      out = out ? out + x : x;
    }
    const auto generated = generate(out, GenerateOptions{genType::CUDA});
    check(generated.launches.size() == 1 && generated.bindings.size() == bindings,
          name + " are one stage: " + std::to_string(generated.launches.size()) + " stages, " +
              std::to_string(generated.bindings.size()) + " bindings");
    NerveOptions nerve;
    nerve.context = shared_context();
    equal_bits(run_cuda_poisoned<NerveKernel, NerveDeviceInput>(NerveKernel::compile(generated, nerve), name),
               run_poisoned(CudaJitKernel::compile(generated), name + " on CUDA"), name + " against the CUDA backend");
  }
}

static void transfers() {
  NerveContext &context = shared_context();
  const size_t staging = nerve_detail::Gpu::staging_chunk_bytes / sizeof(float);
  for (size_t count : {size_t(1), size_t(1023), size_t(1025), staging - 1, staging, staging + 1, 2 * staging - 1, 2 * staging,
                       2 * staging + 1, 3 * staging + 17, 4 * staging + 3}) {
    const std::string name = "a buffer of " + std::to_string(count);
    auto buffer = context.allocate({static_cast<int>(count)});
    check(!buffer.initialized() && buffer.numel() == count && buffer.byte_size() == count * 4, name + " starts uninitialized");
    rejects_exactly<std::logic_error>([&] { std::vector<float> out(count); buffer.download(out); }, name + " download before upload",
                                      "nerve: ");
    std::vector<float> values(count), back(count, -1.0f);
    for (size_t i = 0; i < count; ++i) values[i] = std::bit_cast<float>(0x3f800000u + static_cast<std::uint32_t>(i));
    buffer.upload(values);
    check(buffer.initialized(), name + " is initialized by upload");
    buffer.download(back);
    check(values == back, name + " comes back intact");
    for (size_t i = 0; i < count; ++i) values[i] = std::bit_cast<float>(0xc0000000u + static_cast<std::uint32_t>(i) * 3u);
    buffer.upload(values);
    buffer.download(back);
    check(values == back, name + " comes back intact after an overwrite");
    rejects_exactly<std::invalid_argument>([&] { std::vector<float> wrong(count + 1); buffer.upload(wrong); },
                                           name + " upload of another size", "nerve: ");
  }
  auto empty = context.allocate({4, 0});
  check(empty.initialized() && empty.numel() == 0, "an empty buffer is initialized");
  empty.upload({});
  std::vector<float> none;
  empty.download(none);
  auto scalar = context.allocate({});
  check(scalar.numel() == 1, "rank zero is one element");
  auto moved = std::move(scalar);
  rejects_exactly<std::logic_error>([&] { scalar.numel(); }, "a moved-from buffer", "nerve: ");
  moved.upload(std::vector<float>{3.5f});
  std::vector<float> one(1);
  moved.download(one);
  check(one[0] == 3.5f, "a moved buffer keeps its allocation");
}

static void beside_cuda() {
  auto a = std::make_shared<Tensor>(std::vector<int>{4096}, std::vector<float>(4096, 1.0f));
  const auto generated = generate(a + tensor(1.0f), GenerateOptions{genType::CUDA});
  std::atomic<bool> stop{false};
  std::atomic<size_t> cuda_runs{0};
  std::thread busy([&] {
    while (!stop) {
      auto kernel = CudaJitKernel::compile(generated);
      for (int i = 0; i < 64 && !stop; ++i) {
        kernel.run();
        ++cuda_runs;
      }
    }
  });
  NerveOptions nerve;
  nerve.context = shared_context();
  auto kernel = NerveKernel::compile(generated, nerve);
  auto buffer = shared_context().allocate({4096});
  std::vector<float> values(4096, 2.0f), back(4096);
  size_t wrong = 0;
  for (int i = 0; i < 20000; ++i) {
    values[0] = static_cast<float>(i);
    buffer.upload(values);
    buffer.download(back);
    wrong += back != values;
    wrong += kernel.run()[0] != 2.0f;
  }
  stop = true;
  busy.join();
  check(wrong == 0, "submissions beside a CUDA context complete with the right results");
  check(cuda_runs > 0, "a CUDA context ran beside them");
}

static size_t argument(const Kernel &kernel, const TensorPtr &input) {
  for (const auto &b : kernel.generated().bindings)
    if (b.input == input) return b.argument_index;
  throw std::runtime_error("the kernel does not read that tensor");
}

static void resident() {
  NerveContext &context = shared_context();
  CompileOptions options{Device::nerve()};
  options.nerve.context = context;
  auto x = tensor({3}, {1, 2, 3}), y = tensor({3}, {0, 0, 0});
  auto first = Kernel::compile(x * tensor(2.0f) + tensor(1.0f), options);
  auto second = Kernel::compile(y * y, options);
  auto a = context.allocate({3}), b = context.allocate({3}), middle = context.allocate({3}), out = context.allocate({3});
  a.upload(std::vector<float>{1, 2, 3});
  b.upload(std::vector<float>{-1, 0, 5});
  const size_t xi = argument(first, x), yi = argument(second, y);
  auto chain = [&](const NerveDeviceBuffer &from) {
    NerveDeviceInput in[] = {{xi, &from}};
    middle.upload(std::vector<float>(3, std::bit_cast<float>(0x7fc0deadu)));
    first.nerve().run_device(in, middle);
    NerveDeviceInput next[] = {{yi, &middle}};
    out.upload(std::vector<float>(3, std::bit_cast<float>(0x7fc0deadu)));
    second.nerve().run_device(next, out);
    std::vector<float> values(3);
    out.download(values);
    return values;
  };
  check(!out.initialized(), "an output starts uninitialized");
  {
    auto fresh_output = context.allocate({3});
    NerveDeviceInput in[] = {{xi, &a}};
    first.nerve().run_device(in, fresh_output);
    check(fresh_output.initialized(), "run_device initializes its output");
  }
  check(chain(a) == std::vector<float>({9, 25, 49}), "two kernels exchange a device buffer");
  check(chain(b) == std::vector<float>({1, 1, 121}), "run_device follows a rebound input");
  check(chain(a) == std::vector<float>({9, 25, 49}), "and the first input again");
  check(first.run() == std::vector<float>({3, 5, 7}), "run() still reads the host tensor after run_device");
  check(chain(b) == std::vector<float>({1, 1, 121}), "and run_device after run()");

  NerveDeviceInput good[] = {{xi, &a}};
  auto rejected = [&](std::span<const NerveDeviceInput> in, NerveDeviceBuffer &to, const std::string &what) {
    rejects_exactly<std::invalid_argument>([&] { first.nerve().run_device(in, to); }, what, "nerve: ");
  };
  rejected({}, out, "a missing input");
  NerveDeviceInput twice[] = {{xi, &a}, {xi, &b}};
  rejected(twice, out, "a duplicate input");
  NerveDeviceInput not_input[] = {{first.generated().bindings.back().argument_index, &a}};
  rejected(not_input, out, "an input bound to the output's argument");
  NerveDeviceInput null[] = {{xi, nullptr}};
  rejected(null, out, "a null input");
  rejected(good, a, "an output that is also the input");
  auto wrong_shape = context.allocate({4});
  wrong_shape.upload(std::vector<float>(4, 1.0f));
  NerveDeviceInput shaped[] = {{xi, &wrong_shape}};
  rejected(shaped, out, "an input of another shape");
  rejected(good, wrong_shape, "an output of another shape");
  auto fresh = context.allocate({3});
  NerveDeviceInput uninitialized[] = {{xi, &fresh}};
  rejected(uninitialized, out, "an uninitialized input");
  auto other = NerveContext::create();
  auto foreign = other.allocate({3});
  foreign.upload(std::vector<float>{1, 2, 3});
  NerveDeviceInput from_other[] = {{xi, &foreign}};
  rejected(from_other, out, "an input from another context");
  rejected(good, foreign, "an output in another context");
  check(chain(a) == std::vector<float>({9, 25, 49}), "rejections leave the kernels usable");
}

static void address_reuse() {
  CompileOptions options{Device::nerve()};
  options.nerve.context = shared_context();
  for (int round = 0; round < 6; ++round) {
    auto x = tensor({300}, std::vector<float>(300, static_cast<float>(round)));
    const bool add = round % 2 == 0;
    auto kernel = Kernel::compile(add ? x + tensor(1.0f) : x * tensor(3.0f), options);
    const float want = add ? round + 1.0f : round * 3.0f;
    check(run_poisoned(kernel, "address reuse") == std::vector<float>(300, want),
          "round " + std::to_string(round) + " runs its own code on its own data");
  }
}

static void input_updates() {
  auto x = tensor({3}, {1, 2, 3});
  auto w = tensor({3}, {10, 20, 30});
  CompileOptions options{Device::nerve()};
  options.nerve.context = shared_context();
  auto kernel = Kernel::compile(x * w, options);
  auto expect = [&](std::vector<float> want, const std::string &what) { check(run_poisoned(kernel, what) == want, what); };
  expect({10, 40, 90}, "first run");
  expect({10, 40, 90}, "unchanged inputs");
  x->values()[0] = 5;
  expect({50, 40, 90}, "a write through values()");
  const size_t xi = argument(kernel, x);
  auto other = tensor({3}, {-1, -1, -1});
  kernel.bind_input(xi, other);
  expect({-10, -20, -30}, "a rebound tensor");
  other->values()[2] = 2;
  expect({-10, -20, 60}, "a write to the rebound tensor");
  std::vector<float> span{1, 1, 1};
  kernel.bind_input(xi, std::span<const float>(span));
  expect({10, 20, 30}, "a borrowed span");
  span[1] = 3;
  expect({10, 60, 30}, "a borrowed span changed without values()");
  kernel.reset_inputs();
  expect({50, 40, 90}, "the retained input after reset");
  rejects_exactly<std::invalid_argument>([&] { kernel.bind_input(xi, std::span<const float>(span).first(2)); },
                                         "a replacement of another size", "nerve: ");
}

static void kernel_api() {
  auto x = tensor({4}, {1, 2, 3, 4});
  auto kernel = Kernel::compile(x + tensor(1.0f), Device::nerve());
  check(kernel.device() == Device::nerve(0) && kernel.backend() == Backend::CUDA, "an Nerve kernel runs CUDA source on Nerve");
  check(kernel.nerve().context().device() == 0, "the kernel reports its context");
  check(!kernel.nerve().context().device_name().empty() && !kernel.nerve().context().driver_version().empty(),
        "the context names its device and driver");
  rejects_exactly<std::logic_error>([&] { kernel.cuda(); }, "cuda() on an Nerve kernel", "execution: ");
  check(run_poisoned(kernel, "a context of its own") == std::vector<float>({2, 3, 4, 5}), "a kernel with a context of its own runs");
  CompileOptions on_cpu{Device::cpu()};
  on_cpu.nerve.context = shared_context();
  rejects<std::invalid_argument>([&] { Kernel::compile(x + tensor(1.0f), on_cpu); }, "an Nerve context on the CPU");
  CompileOptions graphs{Device::nerve()};
  graphs.cuda.graphs = true;
  rejects<std::invalid_argument>([&] { Kernel::compile(x + tensor(1.0f), graphs); }, "CUDA options on Nerve");
  CompileOptions wgsl{Device::nerve()};
  wgsl.backend = Backend::WGSL;
  rejects<std::invalid_argument>([&] { Kernel::compile(x + tensor(1.0f), wgsl); }, "WGSL on Nerve");
  rejects<std::invalid_argument>([&] { NerveKernel::compile(generate(x + tensor(1.0f), {genType::C})); }, "a C kernel");
  check(!nerve_availability(63).available, "a device ordinal past the last GPU is unavailable");
  rejects<std::runtime_error>([&] { NerveContext::create(63); }, "a context on a GPU that does not exist");
}

static void source_kernels() {
  NerveContext context = shared_context();
  NerveOptions options;
  options.context = context;
  const CudaSourceKernel axpy{
      "extern \"C\" __global__ void axpy(const float *x, const float *y, float *out) {\n"
      "  int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
      "  if (i < 300) out[i] = 2.0f * x[i] + y[i];\n}\n",
      "axpy", {{3, 100}, {300}}, {300}, 4, 96};
  std::vector<float> x(300), y(300), expected(300);
  for (size_t i = 0; i < 300; ++i) {
    x[i] = static_cast<float>(i) * 0.37f - 20.0f;
    y[i] = 1.0f / static_cast<float>(i + 1);
    const float doubled = 2.0f * x[i];
    expected[i] = doubled + y[i];
  }
  auto dx = context.allocate({3, 100}), dy = context.allocate({300}), out = context.allocate({300});
  dx.upload(x);
  dy.upload(y);
  const std::vector<NerveDeviceInput> inputs{{0, &dx}, {1, &dy}};
  auto device_run = [&](const NerveKernel &kernel, const std::string &what) {
    return poisoned(out.numel(), what, [&](std::span<float> host) {
      out.upload(host);
      kernel.run_device(inputs, out);
      out.download(host);
    });
  };
  auto kernel = NerveKernel::compile_source(axpy, options);
  equal_bits(device_run(kernel, "hand-written kernel"), expected, "a hand-written kernel on Nerve device buffers");

  auto idle = axpy;
  idle.source = "extern \"C\" __global__ void axpy(const float *x, const float *y, float *out) {}";
  auto silent = NerveKernel::compile_source(idle, options);
  auto unwritten = rejects<std::runtime_error>([&] { device_run(silent, "idle kernel"); }, "a kernel that writes nothing");
  check(unwritten.find("not written") != std::string::npos, "poisoned output catches a kernel that writes nothing");

  auto unbound = rejects_exactly<std::invalid_argument>([&] { kernel.run(); }, "run before bind_input", "nerve: ");
  check(unbound.find("input binding 0 has no tensor; bind_input() it or use run_device()") != std::string::npos,
        "run names the unbound input: " + unbound);
  kernel.bind_input(0, std::span<const float>(x));
  kernel.bind_input(1, std::span<const float>(y));
  equal_bits(kernel.run(), expected, "host run after bind_input");

  auto mangled = axpy;
  mangled.source.erase(0, std::string("extern \"C\" ").size());
  auto missing = rejects_exactly<std::invalid_argument>([&] { NerveKernel::compile_source(mangled, options); },
                                                        "entry without C linkage", "nerve: ");
  check(missing.find("defines no extern \"C\" __global__ function axpy") != std::string::npos,
        "a missing entry is named: " + missing);
  auto wide = axpy;
  wide.source = "extern \"C\" __global__ void axpy(const float *x, const float *y, double *out) { out[0] = x[0] + y[0]; }";
  auto log = rejects_exactly<std::runtime_error>([&] { NerveKernel::compile_source(wide, options); },
                                                 "a double output pointer", "nerve: nvrtcCompileProgram");
  check(log.find("axpy must take 3 float pointers: one per input, then the output") != std::string::npos,
        "NVRTC refuses a mistyped parameter: " + log);
  auto bounded = axpy;
  bounded.source.replace(bounded.source.find("void axpy"), 4, "void __launch_bounds__(32)");
  auto bounds = rejects_exactly<std::invalid_argument>([&] { NerveKernel::compile_source(bounded, options); },
                                                       "a block above __launch_bounds__", "nerve: ");
  check(bounds.find("axpy takes at most 32 threads per block by its __launch_bounds__, got block 96") !=
            std::string::npos,
        "a block above __launch_bounds__ is refused: " + bounds);
  auto helper = axpy;
  helper.source = "extern \"C\" __global__ void unused(float *out, int n) { out[0] = n; }\n" + axpy.source;
  equal_bits(device_run(NerveKernel::compile_source(helper, options), "beside an unused kernel"), expected,
             "an unused kernel with an int parameter does not stop the entry loading");
  equal_bits(device_run(kernel, "after refusals"), expected, "refused compiles leave the context usable");
}

static void compile_cache(const std::filesystem::path &root) {
  namespace fs = std::filesystem;
  using cuda_detail::test::DriverCall;
  const auto directory = root / "cubin";
  fs::remove_all(directory);
  fs::create_directories(root);
  auto x = tensor({4}, {1, 2, 3, 4});
  const auto square = generate(x * x + tensor(1.0f), {genType::CUDA});
  const auto cube = generate(x * x * x, {genType::CUDA});
  const std::vector<float> squares{2, 5, 10, 17}, cubes{1, 8, 27, 64};
  NerveOptions cached;
  cached.context = shared_context();
  cached.compile_cache_directory = directory;
  cuda_detail::test::ScopedDriverProbe probe;
  auto compiles = [&] { return probe.counters().calls[static_cast<size_t>(DriverCall::Compile)]; };
  auto run = [&](const GeneratedKernel &kernel, const NerveOptions &options, const std::string &what) {
    return run_poisoned(NerveKernel::compile(kernel, options), what);
  };

  equal_bits(run(square, cached, "an empty cubin cache"), squares, "an empty cubin cache");
  check(compiles() == 1, "an empty cubin cache compiles");
  equal_bits(run(square, cached, "a cached cubin"), squares, "a cached cubin");
  check(compiles() == 1, "a cached cubin skips NVRTC");
  equal_bits(run(cube, cached, "another source"), cubes, "another source");
  check(compiles() == 2, "another source compiles");

  for (const auto &entry : fs::directory_iterator(directory)) {
    std::fstream damaged(entry.path(), std::ios::binary | std::ios::in | std::ios::out);
    damaged.seekg(-2, std::ios::end);
    const char byte = static_cast<char>(damaged.get() ^ 1);
    damaged.seekp(-2, std::ios::end);
    damaged.put(byte);
  }
  equal_bits(run(square, cached, "a damaged cubin"), squares, "a damaged cubin");
  check(compiles() == 3, "a damaged cubin compiles again");
  equal_bits(run(square, cached, "a replaced cubin"), squares, "a replaced cubin");
  check(compiles() == 3, "the compile replaces the damaged cubin");

  NerveOptions blocked = cached;
  blocked.compile_cache_directory = root / "cubin-is-a-file";
  std::ofstream(blocked.compile_cache_directory) << "not a directory";
  equal_bits(run(square, blocked, "an unusable cache directory"), squares, "an unusable cache directory");
  check(compiles() == 4, "an unusable cache directory still compiles");

  CompileOptions through{Device::nerve()};
  through.nerve.context = shared_context();
  through.nerve.compile_cache_directory = directory;
  equal_bits(run_poisoned(Kernel::compile(square, through), "Kernel::compile"), squares, "Kernel::compile");
  check(compiles() == 4, "Kernel::compile reads cubins through options.nerve.compile_cache_directory");
  fs::remove_all(directory);
}

static void traced_function() {
  auto gain = tensor({4}, {1, 2, 3, 4});
  auto body = [&](const TensorList &in) -> TensorList {
    auto x = in.at(0);
    return {x * gain + tensor(1.0f), sum(x * x, {-1}, true)};
  };
  auto on_nv = jit(body, Device::nerve());
  auto on_cpu = jit(body, Device::cpu());
  for (float seed : {1.0f, -2.5f, 4.0f}) {
    auto x = tensor({2, 4}, {seed, 2, 3, 4, 5, 6, 7, seed * 2});
    const auto got = on_nv({x}), want = on_cpu({x});
    check(got.size() == 2 && want.size() == 2, "the function returns both outputs");
    for (size_t i = 0; i < got.size(); ++i) {
      const auto a = std::as_const(*got[i]).values(), b = std::as_const(*want[i]).values();
      equal_bits({a.begin(), a.end()}, {b.begin(), b.end()}, "function output " + std::to_string(i) + " for seed " + std::to_string(seed));
    }
  }
  check(on_nv.traces() == 1, "the function traced once");
}

static std::vector<float> flat(const TensorPtr &t) {
  const auto v = std::as_const(*t).values();
  return {v.begin(), v.end()};
}

static void resident_programs() {
  auto x = tensor({4}, {2, -1, 0.5f, 3});
  struct Session {
    TensorPtr w;
    CompiledFunction step;
  };
  auto session = [&](CompileOptions compile) {
    TensorPtr w = tensor({4}, {1, 2, 3, 4});
    FunctionOptions options(std::move(compile));
    options.write_back = {w};
    options.resident = true;
    auto step = jit([w](const TensorList &in) -> TensorList {
      return {sum(w * in.at(0), {-1}, true), w - in.at(0) * tensor(0.5f)};
    }, options);
    return std::make_unique<Session>(Session{w, std::move(step)});
  };
  CompileOptions nerve{Device::nerve()};
  nerve.nerve.context = shared_context();
  auto on_nv = session(nerve), on_cuda = session(Device::cuda());
  for (int call = 0; call < 5; ++call) {
    x->values()[0] = static_cast<float>(call);
    equal_bits(flat(on_nv->step({x})[0]), flat(on_cuda->step({x})[0]), "resident call " + std::to_string(call));
  }
  equal_bits(flat(on_nv->w), {1, 2, 3, 4}, "calls leave the host state alone");
  for (const std::vector<int> &shape : {std::vector<int>{4}, std::vector<int>{5}}) {
    rejects<std::logic_error>([&] { on_nv->step.cuda_timings({shape}); }, "CUDA timings of a Nerve function");
    rejects<std::logic_error>([&] { on_nv->step.cuda_graphs({shape}); }, "CUDA graphs of a Nerve function");
  }
  on_nv->step.download_state();
  on_cuda->step.download_state();
  equal_bits(flat(on_nv->w), flat(on_cuda->w), "the state after five calls");
  on_nv->w->values()[2] = 100;
  on_nv->step.upload_state();
  on_cuda->w->values()[2] = 100;
  on_cuda->step.upload_state();
  equal_bits(flat(on_nv->step({x})[0]), flat(on_cuda->step({x})[0]), "a call after upload_state");

  const auto &device = *nerve_detail::ProgramAccess::state(shared_context());
  auto train = [&](CompileOptions options) {
    auto w = tensor({3}, {1, 2, 3}), x = tensor({3}, {0.5f, -1, 2});
    nn::Adam adam({w}, 0.1f);
    auto step = nn::compile_resident(adam, sum(w * w * x), options);
    check(step.info().stages > 1, "the training step has several stages");
    std::vector<float> losses;
    const auto submitted = device.compute_submissions;
    std::uint64_t copied = 0;
    for (int i = 0; i < 6; ++i) {
      x->values()[1] = static_cast<float>(i);
      losses.push_back(step());
      if (i == 0) copied = device.copy_submissions;
    }
    if (options.device->kind() == Device::Kind::Nerve) {
      check(device.compute_submissions - submitted == 6, "each training step is one submission");
      check(device.copy_submissions == copied, "a step after the first copies nothing: x, Adam's scalars and the loss are host-visible");
    }
    step.download_state();
    losses.insert(losses.end(), w->values().begin(), w->values().end());
    return losses;
  };
  equal_bits(train(nerve), train(Device::cuda()), "six Adam steps and the parameters after them");

  for (Device elsewhere : {Device::cpu(), Device::nerve(1)}) {
    CompileOptions foreign{elsewhere};
    foreign.nerve.context = shared_context();
    rejects<std::invalid_argument>([&] { nn::compile_resident(*std::make_unique<nn::SGD>(std::vector{tensor({1}, {1})}, 0.1f), sum(tensor({1}, {1})), foreign); },
                                   "a Nerve context with another device");
  }

  FunctionOptions plain{Device::nerve()};
  plain.compile.nerve.context = shared_context();
  auto empty = jit([](const TensorList &in) -> TensorList { return {in.at(0) * tensor(2.0f), sum(in.at(0), {-1}, true)}; }, plain);
  const auto none = empty({tensor({0, 4}, std::vector<float>{})});
  check(none.size() == 2 && none[0]->numel() == 0 && none[1]->numel() == 0, "a program of empty values runs without a launch");
}

static void resident_uploads() {
  auto p = tensor({2}, {1, 2}), n = tensor({1}, {0});
  FunctionOptions options{Device::nerve()};
  options.compile.nerve.context = shared_context();
  options.write_back = {n};
  options.resident = true;
  auto f = jit([&](const TensorList &) -> TensorList { return {p * tensor(3.0f), n}; }, options);
  auto values = [&] { return flat(f({})[0]); };
  equal_bits(values(), {3, 6}, "first call");
  const std::span<float> stale = p->values();
  stale[0] = 5;
  equal_bits(values(), {15, 6}, "a write through values() reaches the next call");
  stale[1] = 7;
  equal_bits(values(), {15, 6}, "a write that skips values() leaves the version, so no upload");
  p->values();
  equal_bits(values(), {15, 21}, "values() marks the tensor changed");
}

static void host_visible_values() {
  FunctionOptions options{Device::nerve()};
  options.compile.nerve.context = shared_context();
  auto f = jit([](const TensorList &in) -> TensorList { return {in.at(0) * tensor(2.0f) + tensor(1.0f), sum(in.at(0), {-1}, true)}; },
               options);
  const auto &device = *nerve_detail::ProgramAccess::state(shared_context());
  auto x = tensor({4}, {0, 0, 0, 0});
  f({x});
  const auto copied = device.copy_submissions;
  for (int call = 0; call < 2000; ++call) {
    const float c = static_cast<float>(call);
    const std::vector<float> in{c, c + 0.5f, -c, 3};
    std::copy(in.begin(), in.end(), x->values().begin());
    const auto out = f({x});
    equal_bits(flat(out[0]), {2 * c + 1, 2 * c + 2, 1 - 2 * c, 7}, "call " + std::to_string(call) + "'s elementwise result");
    equal_bits(flat(out[1]), {c + 3.5f}, "call " + std::to_string(call) + "'s sum");
  }
  check(device.copy_submissions == copied, "2000 calls with a changing input of 16 bytes copy nothing");

  auto passed = jit([](const TensorList &in) -> TensorList { return {in.at(0), in.at(0) * tensor(3.0f)}; }, options);
  passed({x});
  const auto before = device.copy_submissions;
  for (int call = 0; call < 100; ++call) {
    const std::vector<float> in{static_cast<float>(call), -1.5f, 0.25f, 7};
    std::copy(in.begin(), in.end(), x->values().begin());
    const auto out = passed({x});
    equal_bits(flat(out[0]), in, "call " + std::to_string(call) + " returns its input");
    equal_bits(flat(out[1]), {3.0f * call, -4.5f, 0.75f, 21}, "call " + std::to_string(call) + " scales it");
  }
  check(device.copy_submissions == before, "an input that is also a result copies nothing");
}

static void chained_stages_see_previous_stage_writes() {
  auto body = [](const TensorList &in) -> TensorList {
    TensorPtr y = in.at(0);
    for (int step = 0; step < 8; ++step) y = y * tensor(0.5f) + mean(y, {0}, true) - mean(y, {1}, true);
    return {y};
  };
  FunctionOptions options{Device::nerve()};
  options.compile.nerve.context = shared_context();
  auto on_nv = jit(body, options);
  auto on_cuda = jit(body, Device::cuda());
  HostRandom rng(129);
  const std::vector<int> shape = {1024, 1024};
  for (int run = 0; run < 200; ++run) {
    const auto h = host_random(rng, shape);
    auto x = std::make_shared<Tensor>(h.shape, h.values);
    equal_bits(flat(on_nv({x})[0]), flat(on_cuda({x})[0]), "chained stages, run " + std::to_string(run));
  }
  const auto *plan = FunctionAccess::plan(on_nv, {shape});
  check(plan && plan->stages.size() >= 8, "the function compiled to a chain of stages");
  for (const auto &stage : plan->stages)
    for (const auto &launch : stage.kernel.launches)
      check(launch.grid_x >= 128, stage.kernel.kernel_name + " spans the whole GPU: " + std::to_string(launch.grid_x) + " blocks");
}

static size_t open_files() {
  size_t count = 0;
  for (const auto &entry : std::filesystem::directory_iterator("/proc/self/fd")) count += !entry.path().empty();
  return count;
}

static void contexts_release() {
  const size_t before = open_files();
  for (int round = 0; round < 8; ++round) {
    auto context = NerveContext::create();
    CompileOptions options{Device::nerve()};
    options.nerve.context = context;
    auto x = tensor({1000}, std::vector<float>(1000, 2.0f));
    auto kernel = Kernel::compile(sum(x * x, {0}, true), options);
    check(run_poisoned(kernel, "a short-lived context") == std::vector<float>{4000.0f}, "a short-lived context runs");
    auto buffer = context.allocate({1 << 20});
    buffer.upload(std::vector<float>(1 << 20, 1.0f));
  }
  check(open_files() == before, "contexts return their file descriptors");
}

static void stack_growth() {
  auto context = NerveContext::create();
  NerveOptions options;
  options.context = context;
  auto x = tensor({3}, {1, 2, 3});
  auto small = NerveKernel::compile(generate(x + tensor(1.0f), {genType::CUDA}), options);
  check(small.run() == std::vector<float>({2, 3, 4}), "a kernel without a frame runs");

  constexpr int count = 4096, frame = 160;
  std::vector<float> values(count), want(count);
  for (int i = 0; i < count; ++i) values[i] = static_cast<float>(i), want[i] = static_cast<float>((i + i % frame) % count);
  GeneratedKernel framed;
  framed.backend = genType::CUDA;
  framed.kernel_name = "framed";
  framed.source = R"(extern "C" __global__ void kernel_stage_0(const float *in, float *out) {
  float frame[160];
  unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= 4096) return;
  for (int i = 0; i < 160; ++i) frame[i] = in[(t + i) % 4096];
  out[t] = frame[(int)in[t] % 160];
})";
  framed.bindings.push_back({0, BufferRole::Input, Dtype::FLOAT, {count}, count, count * 4, tensor({count}, values)});
  framed.bindings.push_back({1, BufferRole::Output, Dtype::FLOAT, {count}, count, count * 4, nullptr});
  KernelLaunch launch;
  launch.entry_name = "kernel_stage_0";
  launch.grid_x = count / 256;
  launch.output_numel = count;
  launch.destination_buffer = 1;
  launch.read_buffers = {0};
  framed.launches.push_back(launch);
  auto kernel = NerveKernel::compile(framed, options);
  check(run_poisoned(kernel, "a kernel with a frame") == want, "a kernel with a 640 byte frame reads its own stack");
  check(run_cuda_poisoned<NerveKernel, NerveDeviceInput>(kernel, "a kernel with a frame on device buffers") == want, "and again on device buffers");
  check(small.run() == std::vector<float>({2, 3, 4}), "the earlier kernel runs on the regrown stacks");
}

static void search_and_training() {
  HostRandom rng(7);
  const auto a = host_random(rng, {64, 48}), b = host_random(rng, {48, 32});
  auto build = [&] { return matmul(std::make_shared<Tensor>(a.shape, a.values), std::make_shared<Tensor>(b.shape, b.values)); };
  CompileOptions options{Device::nerve()};
  options.nerve.context = shared_context();
  options.graph = GraphCompileOptions{};
  options.graph->schedule = ScheduleMode::Baseline;
  const auto plain = run_poisoned(Kernel::compile(build(), options), "matmul");
  matches(plain, host_matmul(a, b).values, 0.0f, "matmul");
  set_compile_search(ScheduleSearchOptions{});
  std::vector<float> searched;
  try {
    searched = run_poisoned(Kernel::compile(build(), options), "matmul with the compile search on");
  } catch (...) {
    set_compile_search(std::nullopt);
    throw;
  }
  set_compile_search(std::nullopt);
  equal_bits(searched, plain, "the compile search leaves a Nerve kernel as it was");
  rejects<std::invalid_argument>([&] { search_schedule(generate(build(), {genType::CUDA}), Device::nerve()); },
                                 "an explicit search on Nerve");

  auto w = tensor({3}, {1, 2, 3});
  nn::SGD sgd({w}, 0.25f);
  CompileOptions training{Device::nerve()};
  training.nerve.context = shared_context();
  auto step = sgd.compile(sum(w * w), training);
  step();
  const auto after = std::as_const(*w).values();
  check(std::vector<float>(after.begin(), after.end()) == std::vector<float>({0.5f, 1.0f, 1.5f}), "an SGD step on Nerve updates the parameter");
}

static void hand_written_operations() {
  HostRandom rng(23);
  auto small = [&](std::vector<int> shape) {
    auto host = host_random(rng, std::move(shape));
    for (float &v : host.values) v *= 1.0f / 64.0f;
    return tensor(host.shape, host.values);
  };
  auto a = small({4, 37}), x = small({4, 37}), y = small({4, 37});
  CompileOptions options{Device::nerve()};
  options.nerve.context = shared_context();
  auto same = [&](const TensorPtr &op, const TensorPtr &ordinary, const std::string &what) {
    const auto twin = Kernel::compile(ordinary, options), kernel = Kernel::compile(op, options);
    const auto want = run_cuda_poisoned<NerveKernel, NerveDeviceInput>(twin.nerve(), what + ", ordinary ops");
    for (float v : want)
      check(std::isfinite(v), what + ": the ordinary ops give finite values");
    equal_bits(run_cuda_poisoned<NerveKernel, NerveDeviceInput>(kernel.nerve(), what), want, what);
    equal_bits(run_poisoned(kernel, what + " through the host"), want, what + " through the host");
  };
  same(cuda_ops::axpy(a, x, y), a * x + y, "an operation at the root");
  same(exp(cuda_ops::axpy(a, exp(x), y)) + tensor(1.0f), exp(a * exp(x) + y) + tensor(1.0f),
       "an operation between elementwise stages");
  auto e = exp(x);
  same(cuda_ops::times(e, e), e * e, "an operation reading one stored value twice");
  for (bool by_op : {false, true}) {
    auto z = cuda_ops::axpy(a, x, y, by_op), twin = a * x + y;
    const auto got = gradients(sum(exp(z * tensor(1e-4f)) * z), {a, x, y});
    const auto want = gradients(sum(exp(twin * tensor(1e-4f)) * twin), {a, x, y});
    for (size_t i = 0; i < got.size(); ++i)
      same(got[i], want[i], "gradient " + std::to_string(i) + (by_op ? " from operations" : " from ordinary ops"));
  }
  const CudaOp nothing{"__device__ void nothing(const float *x, float *out) {}\n", "nothing", 1, 32, 0};
  const auto unwritten = Kernel::compile(cuda_op(nothing, {x}, {4, 37}), options);
  rejects<std::runtime_error>([&] { run_cuda_poisoned<NerveKernel, NerveDeviceInput>(unwritten.nerve(), "nothing"); },
                              "an operation that writes nothing");

  auto with_op = jit([&](const TensorList &in) -> TensorList {
    return {cuda_ops::axpy(a, in[0], in[1]), sum(cuda_ops::twice(in[0]), {1})};
  }, Device::nerve());
  auto ordinary = jit([&](const TensorList &in) -> TensorList {
    return {a * in[0] + in[1], sum(in[0] * tensor(2.0f), {1})};
  }, Device::nerve());
  for (int call = 0; call < 2; ++call) {
    const TensorList inputs{small({4, 37}), small({4, 37})};
    const auto got = with_op(inputs), want = ordinary(inputs);
    for (size_t i = 0; i < got.size(); ++i)
      equal_bits(flat(got[i]), flat(want[i]), "program output " + std::to_string(i) + " with operations");
  }
}

static GeneratedKernel two_stages(std::string source) {
  GeneratedKernel kernel;
  kernel.backend = genType::CUDA;
  kernel.kernel_name = "fault";
  kernel.source = std::move(source);
  kernel.bindings.push_back({0, BufferRole::Input, Dtype::FLOAT, {1}, 1, 4, tensor({1}, {1.0f})});
  kernel.bindings.push_back({1, BufferRole::Scratch, Dtype::FLOAT, {1}, 1, 4, nullptr});
  kernel.bindings.push_back({2, BufferRole::Output, Dtype::FLOAT, {1}, 1, 4, nullptr});
  for (size_t stage = 0; stage < 2; ++stage) {
    KernelLaunch launch;
    launch.entry_name = "kernel_stage_" + std::to_string(stage);
    launch.grid_x = 1;
    launch.block_x = 32;
    launch.output_numel = 1;
    launch.destination_buffer = stage + 1;
    launch.read_buffers = {stage};
    kernel.launches.push_back(launch);
  }
  return kernel;
}

static GeneratedKernel add_one(const std::string &name, int elements, long long spin = 0) {
  GeneratedKernel kernel;
  kernel.backend = genType::CUDA;
  kernel.kernel_name = name;
  kernel.source = "extern \"C\" __global__ void " + name + "(const float *in, float *out) {\n"
                  "  for (const long long start = clock64(); clock64() - start < " + std::to_string(spin) + "ll;) {}\n"
                  "  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;\n"
                  "  if (i < " + std::to_string(elements) + "u) out[i] = in[i] + 1.0f;\n}\n";
  const size_t n = static_cast<size_t>(elements);
  kernel.bindings.push_back({0, BufferRole::Input, Dtype::FLOAT, {elements}, n, n * 4, tensor({elements}, std::vector<float>(n))});
  kernel.bindings.push_back({1, BufferRole::Output, Dtype::FLOAT, {elements}, n, n * 4, nullptr});
  KernelLaunch launch;
  launch.entry_name = name;
  launch.block_x = 256;
  launch.grid_x = static_cast<std::uint32_t>((elements + 255) / 256);
  launch.output_numel = n;
  launch.destination_buffer = 1;
  launch.read_buffers = {0};
  kernel.launches.push_back(launch);
  return kernel;
}

static std::vector<float> downloaded(const NerveDeviceBuffer &buffer) {
  std::vector<float> values(buffer.numel());
  buffer.download(values);
  return values;
}

static GeneratedKernel spin_then_add_one(const std::string &name, int elements, const std::vector<long long> &spins) {
  GeneratedKernel kernel;
  kernel.backend = genType::CUDA;
  kernel.kernel_name = name;
  const size_t n = static_cast<size_t>(elements), count = spins.size();
  for (size_t s = 0; s < count; ++s) {
    kernel.source += "extern \"C\" __global__ void " + name + "_" + std::to_string(s) + "(";
    for (size_t b = 0; b <= count; ++b) kernel.source += (b ? ", float *b" : "const float *b") + std::to_string(b);
    kernel.source += ") {\n  for (const long long start = clock64(); clock64() - start < " + std::to_string(spins[s]) +
                     "ll;) {}\n  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;\n  if (i < " + std::to_string(elements) +
                     "u) b" + std::to_string(s + 1) + "[i] = b" + std::to_string(s) + "[i] + 1.0f;\n}\n";
  }
  kernel.bindings.push_back({0, BufferRole::Input, Dtype::FLOAT, {elements}, n, n * 4, tensor({elements}, std::vector<float>(n))});
  for (size_t b = 1; b <= count; ++b)
    kernel.bindings.push_back({b, b < count ? BufferRole::Scratch : BufferRole::Output, Dtype::FLOAT, {elements}, n, n * 4, nullptr});
  for (size_t s = 0; s < count; ++s) {
    KernelLaunch launch;
    launch.entry_name = name + "_" + std::to_string(s);
    launch.block_x = 256;
    launch.grid_x = static_cast<std::uint32_t>((elements + 255) / 256);
    launch.output_numel = n;
    launch.destination_buffer = s + 1;
    launch.read_buffers = {s};
    kernel.launches.push_back(launch);
  }
  return kernel;
}

static void stage_timing() {
  NerveOptions options;
  options.context = shared_context();
  constexpr long long cycles = 2'000'000;
  const auto spins = spin_then_add_one("spins", 4096, {cycles, 3 * cycles, cycles});
  auto plain = NerveKernel::compile(spins, options);
  options.stage_timing = true;
  auto timed = NerveKernel::compile(spins, options);
  check(plain.run() == std::vector<float>(4096, 3.0f) && plain.timings().stage_ms.empty(), "an untimed kernel records no stage times");
  check(timed.run() == std::vector<float>(4096, 3.0f), "a timed kernel computes the same");
  check(timed.timings().stage_ms.size() == 3, "run() records one time per launch");

  auto in = shared_context().allocate({4096}), out = shared_context().allocate({4096});
  in.upload(std::vector<float>(4096, 1.0f));
  NerveDeviceInput from[] = {{0, &in}};
  const auto before = std::chrono::steady_clock::now();
  timed.run_device(from, out);
  const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before).count();
  const auto ms = timed.timings().stage_ms;
  std::cout << "nerve stage times of 1x, 3x and 1x " << cycles << " cycles: " << ms.at(0) << ", " << ms.at(1) << ", " << ms.at(2)
            << " ms in a run of " << wall << " ms\n";
  check(ms.size() == 3, "run_device records one time per launch");
  for (double each : {ms[0], ms[2]})
    check(ms[1] >= 2 * each && ms[1] <= 4 * each, "the launch that spins three times as long takes about three times as long");
  check(ms[0] > 0 && ms[0] + ms[1] + ms[2] <= wall, "the launches fit in the host's time for the run");
  check(downloaded(out) == std::vector<float>(4096, 4.0f), "run_device returns with the output written");
  std::vector<float> too_short(1);
  rejects<std::invalid_argument>([&] { timed.run_into(too_short); }, "a timed run into a span of the wrong size");
  check(timed.timings().stage_ms.empty(), "a rejected run after a timed one records no stage times");

  auto empty = NerveKernel::compile(generate(tensor({0, 4}, std::vector<float>{}) * tensor(2.0f), {genType::CUDA}), options);
  check(empty.run().empty() && empty.timings().stage_ms.empty(), "a run without launches records no stage times");
}

static void timed_runs() {
  NerveContext context = NerveContext::create();
  NerveOptions options;
  options.context = context;
  constexpr int n = 1 << 16, kernels = 3, rounds = 25000;
  auto forward = NerveKernel::compile(add_one("forward", n), options), back = NerveKernel::compile(add_one("back", n), options);
  options.stage_timing = true;
  std::vector<NerveKernel> steps;
  std::vector<NerveDeviceBuffer> ring;
  for (int k = 0; k < kernels; ++k) {
    steps.push_back(NerveKernel::compile(spin_then_add_one("timed" + std::to_string(k), n, {0, 2000 * k, 0}), options));
    ring.push_back(context.allocate({n}));
    ring.back().upload(std::vector<float>(n, 0.0f));
  }
  auto one_block = NerveKernel::compile(spin_then_add_one("one_block", 32, {0, 0, 0, 0}), options);
  NerveDeviceBuffer pair[] = {context.allocate({32}), context.allocate({32})};
  pair[0].upload(std::vector<float>(32, 0.0f));
  auto x = context.allocate({n}), y = context.allocate({n});
  x.upload(std::vector<float>(n, 0.0f));
  NerveDeviceInput from_x[] = {{0, &x}}, from_y[] = {{0, &y}};
  size_t times = 0;
  const auto started = std::chrono::steady_clock::now();
  for (int round = 0; round < rounds; ++round) {
    for (int k = 0; k < kernels; ++k) {
      if (k == 0) forward.run_device(from_x, y);
      if (k == 1) back.run_device(from_y, x);
      NerveDeviceInput in[] = {{0, &ring[k]}};
      steps[k].run_device(in, ring[(k + 1) % kernels]);
      times += steps[k].timings().stage_ms.size();
    }
    NerveDeviceInput in[] = {{0, &pair[round % 2]}};
    one_block.run_device(in, pair[(round + 1) % 2]);
    times += one_block.timings().stage_ms.size();
  }
  std::cout << "nerve timed runs: " << (kernels + 1) * rounds << " runs, " << times << " stage times in "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() << " s\n";
  check(times == (3u * kernels + 4u) * rounds, "every timed run records a time for each of its launches");
  check(downloaded(ring[0]) == std::vector<float>(n, 9.0f * rounds), "each timed run sees the previous run's output");
  check(downloaded(pair[rounds % 2]) == std::vector<float>(32, 4.0f * rounds), "and so does each run of one-block launches");
  check(downloaded(x) == std::vector<float>(n, 2.0f * rounds), "the untimed runs between them all ran, in order");
  check(forward.timings().stage_ms.empty(), "an untimed kernel beside timed ones records no stage times");
}

static void queued_runs() {
  NerveContext context = NerveContext::create();
  NerveOptions options;
  options.context = context;
  constexpr int n = 1 << 20;
  std::vector<NerveKernel> steps;
  std::vector<NerveDeviceBuffer> ring;
  for (int k = 0; k < 3; ++k) {
    steps.push_back(NerveKernel::compile(add_one("step" + std::to_string(k), n), options));
    ring.push_back(context.allocate({n}));
    ring.back().upload(std::vector<float>(n, 0.0f));
  }
  constexpr int rounds = 300;
  for (int round = 0; round < rounds; ++round)
    for (int k = 0; k < 3; ++k) {
      NerveDeviceInput in[] = {{0, &ring[k]}};
      steps[k].run_device(in, ring[(k + 1) % 3]);
    }
  check(downloaded(ring[0]) == std::vector<float>(n, 3.0f * rounds),
        "900 queued runs, more than the queue holds, each see the previous run's output");

  auto a = context.allocate({n}), b = context.allocate({n});
  a.upload(std::vector<float>(n, 0.0f));
  for (int round = 0; round < 100; ++round) {
    NerveDeviceInput from_a[] = {{0, &a}}, from_b[] = {{0, &b}};
    steps[0].run_device(from_a, b);
    steps[0].run_device(from_b, a);
  }
  check(downloaded(a) == std::vector<float>(n, 200.0f), "a kernel whose buffers swap on every run waits before rewriting them");

  constexpr int slow_elements = 4096;
  constexpr long long slow_cycles = 50'000'000;
  auto slow = NerveKernel::compile(add_one("slow", slow_elements, slow_cycles), options);
  auto out = context.allocate({slow_elements});
  {
    auto in = context.allocate({slow_elements});
    in.upload(std::vector<float>(slow_elements, 41.0f));
    NerveDeviceInput from[] = {{0, &in}};
    slow.run_device(from, out);
  }
  check(downloaded(out) == std::vector<float>(slow_elements, 42.0f), "freeing an input waits for the launch reading it");
}

static void queued_fault(bool timed) {
  NerveContext context = NerveContext::create();
  NerveOptions options;
  options.context = context;
  NerveOptions good_options = options;
  good_options.stage_timing = timed;
  auto good = NerveKernel::compile(add_one("bump", 256), good_options);
  auto bad = NerveKernel::compile(two_stages(R"(extern "C" __global__ void kernel_stage_0(const float *in, float *mid, float *out) {
  mid[0] = in[0];
}
extern "C" __global__ void kernel_stage_1(const float *in, float *mid, float *out) {
  volatile float *nowhere = (volatile float *)0x7f0000000000ull;
  nowhere[threadIdx.x] = mid[0];
  out[0] = 1.0f;
})"), options);
  auto x = context.allocate({256}), y = context.allocate({256}), one = context.allocate({1}), bad_out = context.allocate({1});
  x.upload(std::vector<float>(256, 0.0f));
  one.upload(std::vector<float>{1.0f});
  NerveDeviceInput good_in[] = {{0, &x}}, bad_in[] = {{0, &one}};
  for (int i = 0; i < 3; ++i) good.run_device(good_in, y);
  check(good.timings().stage_ms.size() == (timed ? 1u : 0u), "the runs before the fault are timed only with stage timing");
  bad.run_device(bad_in, bad_out);
  const std::string error =
      timed ? rejects_exactly<std::runtime_error>([&] { good.run_device(good_in, y); }, "a timed run after a queued fault", "nerve: ")
            : [&] {
                for (int i = 0; i < 3; ++i) good.run_device(good_in, y);
                return rejects_exactly<std::runtime_error>([&] { downloaded(y); }, "a download after a queued fault", "nerve: ");
              }();
  std::cout << "nerve fault among queued" << (timed ? " and timed" : "") << " runs: " << error << '\n';
  check(error.find("while running fault") != std::string::npos &&
            error.find("stage kernel_stage_1 faulted writing the page at 0x7f0000000000") != std::string::npos,
        "the error names the queued kernel and stage that faulted: " + error);
  check(error.find("bump") == std::string::npos, "the error names no kernel queued around it: " + error);
}

static void narrow_transfers() {
  const size_t count = 2 * nerve_detail::Gpu::staging_chunk_bytes + 3;
  std::vector<std::uint8_t> bytes(count);
  for (size_t i = 0; i < count; ++i)
    bytes[i] = static_cast<std::uint8_t>((static_cast<std::uint32_t>(i) * 2654435761u) >> 24 ^ (i >> 16));
  auto x = packed({static_cast<int>(count)}, StorageType::U8, bytes);
  CompileOptions options{Device::nerve()};
  options.nerve.context = shared_context();
  auto kernel = Kernel::compile(x * tensor(2.0f), options);
  const auto got = kernel.run();
  check(got.size() == count, "a u8 multi-chunk input's result size");
  size_t wrong = 0;
  for (size_t i = 0; i < count; ++i) wrong += got[i] != 2.0f * bytes[i];
  check(wrong == 0, std::to_string(wrong) + " elements of a u8 input of 16 MiB and 3 bytes came back wrong");
}

static void transfers_after_queued_fault() {
  const size_t count = 2 * nerve_detail::Gpu::staging_chunk_bytes / sizeof(float) + 5;
  for (bool upload : {false, true}) {
    NerveContext context = NerveContext::create();
    NerveOptions options;
    options.context = context;
    auto bad = NerveKernel::compile(two_stages(R"(extern "C" __global__ void kernel_stage_0(const float *in, float *mid, float *out) {
  mid[0] = in[0];
}
extern "C" __global__ void kernel_stage_1(const float *in, float *mid, float *out) {
  volatile float *nowhere = (volatile float *)0x7f0000000000ull;
  nowhere[threadIdx.x] = mid[0];
  out[0] = 1.0f;
})"), options);
    auto buffer = context.allocate({static_cast<int>(count)});
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) values[i] = static_cast<float>(i);
    buffer.upload(values);
    auto one = context.allocate({1}), bad_out = context.allocate({1});
    one.upload(std::vector<float>{1.0f});
    NerveDeviceInput bad_in[] = {{0, &one}};
    bad.run_device(bad_in, bad_out);
    const std::string what = upload ? "an upload of over 16 MiB after a queued fault" : "a download of over 16 MiB after a queued fault";
    std::vector<float> back(count, std::bit_cast<float>(first_poison));
    const std::string error = rejects_exactly<std::runtime_error>(
        [&] { upload ? buffer.upload(values) : buffer.download(back); }, what, "nerve: ");
    check(error.find("stage kernel_stage_1 faulted writing the page at 0x7f0000000000") != std::string::npos,
          what + " reports the queued fault: " + error);
    check(std::all_of(back.begin(), back.end(), [](float v) { return std::bit_cast<std::uint32_t>(v) == first_poison; }),
          what + " leaves the caller's span untouched");
    const std::string after = rejects_exactly<std::runtime_error>([&] { downloaded(one); }, what + ", then a download", "nerve: ");
    check(after.find("unusable") != std::string::npos, "the context is unusable after " + what + ": " + after);
  }
}

static TensorList half_and_center(const TensorList &in) {
  TensorPtr y = in.at(0);
  for (int step = 0; step < 3; ++step) y = y * tensor(0.5f) + mean(y, {0}, true) - mean(y, {1}, true);
  return {y};
}

static void program_cache(const std::filesystem::path &root) {
  namespace fs = std::filesystem;
  using cuda_detail::test::DriverCall;
  const auto directory = root / "program-cubin";
  fs::remove_all(directory);
  CompileOptions options{Device::nerve()};
  options.nerve.context = shared_context();
  options.nerve.compile_cache_directory = directory;
  cuda_detail::test::ScopedDriverProbe probe;
  auto compiles = [&] { return probe.counters().calls[static_cast<size_t>(DriverCall::Compile)]; };
  auto train = [&] {
    auto w = tensor({3}, {1, 2, 3});
    nn::Adam adam({w}, 0.1f);
    auto step = nn::compile_resident(adam, sum(w * w), options);
    return step();
  };
  const float first = train();
  const auto compiled = compiles();
  check(compiled > 1, "the first resident compile runs NVRTC once per stage");
  check(std::bit_cast<std::uint32_t>(train()) == std::bit_cast<std::uint32_t>(first), "the cached program trains the same");
  check(compiles() == compiled, "a second compile_resident of the same program makes no NVRTC call");
  auto x = tensor({16, 16}, std::vector<float>(256, 1.5f));
  auto run = [&] { return flat(jit(half_and_center, FunctionOptions(options))({x})[0]); };
  const auto once = run();
  const auto after_function = compiles();
  check(after_function > compiled, "the first jit() of a new function runs NVRTC");
  equal_bits(run(), once, "a function compiled from the cache");
  check(compiles() == after_function, "a second jit() of the same function makes no NVRTC call");
  fs::remove_all(directory);

  for (Device elsewhere : {Device::cpu(), Device::cuda()}) {
    FunctionOptions foreign{elsewhere};
    foreign.compile.nerve.compile_cache_directory = directory;
    rejects<std::invalid_argument>([&] { jit(half_and_center, foreign); }, "a Nerve cache directory with another device");
  }
}

static size_t launch_count(const program_detail::ProgramPlan &plan) {
  size_t count = 0;
  for (const auto &stage : plan.stages)
    for (const auto &launch : stage.kernel.launches) count += launch.grid_x != 0;
  return count;
}

namespace stage_rows {
std::uint64_t next_id = 0;
std::vector<std::pair<std::uint64_t, double>> rows;
std::uint64_t compiled(const GeneratedKernel &) { return ++next_id; }
void profiled(source_capture::Kind kind, std::uint64_t first, std::uint64_t, double ms, bool) noexcept {
  if (kind == source_capture::Kind::Stage) rows.emplace_back(first, ms);
}
}

static void timed_programs() {
  CompileOptions nerve{Device::nerve()}, cuda{Device::cuda()};
  nerve.nerve.context = shared_context();
  const CompileOptions untimed = nerve;
  nerve.nerve.stage_timing = cuda.cuda.stage_timing = true;
  const std::vector<int> shape = {64, 64};
  auto x = tensor(shape, std::vector<float>(64 * 64, 1.5f));
  auto on_nv = jit(half_and_center, FunctionOptions(nerve)), on_cuda = jit(half_and_center, FunctionOptions(cuda));
  auto plain = jit(half_and_center, FunctionOptions(untimed));
  for (int call = 0; call < 3; ++call) {
    x->values()[0] = static_cast<float>(call);
    equal_bits(flat(on_nv({x})[0]), flat(on_cuda({x})[0]), "a timed function, call " + std::to_string(call));
    equal_bits(flat(plain({x})[0]), flat(on_cuda({x})[0]), "an untimed function, call " + std::to_string(call));
  }
  const NerveTimings *times = on_nv.nerve_timings({shape});
  const size_t launches = launch_count(*FunctionAccess::plan(on_nv, {shape}));
  check(times && times->stage_ms.size() == launches && launches >= 6, "a timed function records a time for each launch of its program");
  check(times->stage_ms.size() == on_cuda.cuda_timings({shape})->stage_ms.size(), "as many as the CUDA program records");
  check(std::all_of(times->stage_ms.begin(), times->stage_ms.end(), [](double ms) { return ms >= 0; }) &&
            std::accumulate(times->stage_ms.begin(), times->stage_ms.end(), 0.0) > 0,
        "the program's launches take time and none is negative");
  check(plain.nerve_timings({shape}) && plain.nerve_timings({shape})->stage_ms.empty(), "an untimed function records no stage times");
  check(!on_nv.nerve_timings({{5, 5}}), "no Nerve program for unseen shapes");
  rejects<std::logic_error>([&] { on_cuda.nerve_timings({shape}); }, "Nerve timings of a CUDA function");

  auto profiled = jit(half_and_center, FunctionOptions(nerve));
  stage_rows::rows.clear();
  source_capture::on_compile = stage_rows::compiled;
  source_capture::on_profile = stage_rows::profiled;
  try {
    profiled({x});
  } catch (...) {
    source_capture::on_compile = nullptr;
    source_capture::on_profile = nullptr;
    throw;
  }
  source_capture::on_compile = nullptr;
  source_capture::on_profile = nullptr;
  const auto &plan = *FunctionAccess::plan(profiled, {shape});
  const auto &stage_ms = profiled.nerve_timings({shape})->stage_ms;
  check(stage_rows::rows.size() == plan.stages.size(), "a timed program reports one stage row per stage");
  double rows_ms = 0;
  for (size_t i = 0; i < stage_rows::rows.size(); ++i) {
    check(stage_rows::rows[i].first && (i == 0 || stage_rows::rows[i].first > stage_rows::rows[i - 1].first),
          "each stage row names its own stage, in order");
    rows_ms += stage_rows::rows[i].second;
  }
  check(std::abs(rows_ms - std::accumulate(stage_ms.begin(), stage_ms.end(), 0.0)) < 1e-9,
        "the stage rows add up to the program's launch times");

  auto step_times = [](const CompileOptions &options) {
    auto w = tensor({3}, {1, 2, 3}), x = tensor({3}, {0.5f, -1, 2});
    nn::Adam adam({w}, 0.1f);
    auto step = nn::compile_resident(adam, sum(w * w * x), options);
    step();
    step();
    return options.device->kind() == Device::Kind::Nerve ? step.nerve_timings().stage_ms : step.cuda_timings().stage_ms;
  };
  const auto stepped = step_times(nerve);
  check(stepped.size() > 1 && stepped.size() == step_times(cuda).size(),
        "a timed training step records a time for each launch, as on CUDA: " + std::to_string(stepped.size()));
  check(std::all_of(stepped.begin(), stepped.end(), [](double ms) { return ms >= 0; }) &&
            std::accumulate(stepped.begin(), stepped.end(), 0.0) > 0,
        "the training step's launches take time and none is negative");
  check(step_times(untimed).empty(), "an untimed training step records no stage times");
}

static void program_fault(bool timed) {
  const std::vector<int> shape = {64, 64};
  auto traced = jit(half_and_center, Device::cuda());
  traced.compile({shape});
  auto plan = *FunctionAccess::plan(traced, {shape});
  check(plan.stages.size() == 6, "the program has six stages: " + std::to_string(plan.stages.size()));
  CompileOptions options{Device::nerve()};
  options.nerve.context = NerveContext::create();
  options.nerve.stage_timing = timed;
  std::vector<program_detail::ProgramUpload> inputs;
  const std::vector<float> ones(64 * 64, 1.0f);
  for (program_detail::ValueId id = 0; id < plan.values.size(); ++id)
    if (plan.values[id].input) inputs.push_back({id, std::as_bytes(std::span(ones))});
  program_detail::ProgramExecutor good(plan, options);
  good.upload_inputs(inputs);
  good.run();
  check(good.nerve_timings().stage_ms.size() == (timed ? launch_count(plan) : 0u),
        "the program runs before the fault are timed only with stage timing");
  auto &faulty = plan.stages[4].kernel;
  const std::string entry = faulty.launches.front().entry_name;
  const size_t body = faulty.source.find('{', faulty.source.find("void " + entry + "("));
  check(body != std::string::npos, "stage 4's entry point is in its source");
  faulty.source.insert(body + 1, "\n  if (threadIdx.x == 0 && blockIdx.x == 0) *(volatile float *)0x7f0000000000ull = 0.0f;\n");
  program_detail::ProgramExecutor program(plan, options);
  program.upload_inputs(inputs);
  const std::string error = rejects_exactly<std::runtime_error>([&] { program.run(); }, "a program whose fifth stage faults", "nerve: ");
  std::cout << "nerve fault in a" << (timed ? " timed" : "") << " program: " << error << '\n';
  check(program.nerve_timings().stage_ms.empty(), "a program run that faults records no stage times");
  check(error.find("stage " + entry + " faulted writing the page at 0x7f0000000000") != std::string::npos,
        "the error names the program's stage that faulted: " + error);
  for (size_t other = 0; other < plan.stages.size(); ++other)
    if (other != 4)
      check(error.find(plan.stages[other].kernel.launches.front().entry_name) == std::string::npos,
            "the error names no other stage: " + error);
}

static bool poisoned_bits(float v) { return std::bit_cast<std::uint32_t>(v) == first_poison; }

static void written(const std::vector<float> &values, const std::string &name) {
  check(std::none_of(values.begin(), values.end(), poisoned_bits), name + " was written");
}

static program_detail::ValueId value_of(const program_detail::ProgramPlan &plan, const TensorPtr &input) {
  for (program_detail::ValueId id = 0; id < plan.values.size(); ++id)
    if (plan.values[id].input == input) return id;
  throw std::runtime_error("the program does not read that tensor");
}

static std::vector<program_detail::ProgramUpload> every_input(const program_detail::ProgramPlan &plan) {
  std::vector<program_detail::ProgramUpload> inputs;
  for (program_detail::ValueId id = 0; id < plan.values.size(); ++id)
    if (plan.values[id].input) inputs.push_back({id, plan.values[id].input->bytes()});
  return inputs;
}

static void swapped_resident_steps() {
  NerveContext context = NerveContext::create();
  const auto &device = *nerve_detail::ProgramAccess::state(context);
  CompileOptions nerve{Device::nerve()};
  nerve.nerve.context = context;
  auto adam = [&](const CompileOptions &options) {
    const bool on_nerve = options.device->kind() == Device::Kind::Nerve;
    auto w = tensor({3}, {1, 2, 3}), x = tensor({3}, {0.5f, -1, 2});
    nn::Adam optimizer({w}, 0.1f);
    auto step = nn::compile_resident(optimizer, sum(w * w * x), options);
    std::vector<float> seen;
    std::uint64_t invalidations = 0;
    for (int i = 0; i < 7; ++i) {
      x->values()[1] = static_cast<float>(i);
      seen.push_back(step());
      if (i == 0) invalidations = device.cache_invalidations;
    }
    if (on_nerve)
      check(device.cache_invalidations == invalidations,
            "Adam steps after the first drop no GPU cache: " + std::to_string(device.cache_invalidations - invalidations));
    step.download_state();
    seen.insert(seen.end(), w->values().begin(), w->values().end());
    return seen;
  };
  equal_bits(adam(nerve), adam(Device::cuda()), "seven Adam steps on alternating launch chains and the parameters after them");

  auto scattering = [&](const CompileOptions &compile, bool in_place_only) {
    const bool on_nerve = compile.device->kind() == Device::Kind::Nerve;
    std::vector<float> start(64);
    for (int i = 0; i < 64; ++i) start[i] = 0.125f * static_cast<float>(i % 11) - 0.5f;
    auto w = tensor({64}, start), m = zeros({64}), cache = zeros({8, 64});
    FunctionOptions options(compile);
    options.resident = true;
    options.in_place_states = true;
    options.write_back = in_place_only ? TensorList{cache} : TensorList{w, m, cache};
    auto step = jit([=](const TensorList &in) -> TensorList {
      auto x = in.at(0), h = w * x;
      auto loss = sum(h, {-1}, true) + mean(h * h, {-1}, true);
      auto next_cache = scatter(cache, in.at(1), reshape(h - mean(h, {-1}, true), {1, 64}));
      if (in_place_only) return {loss, next_cache};
      return {loss, w - x * tensor(0.125f), m * tensor(0.5f) + h, next_cache};
    }, options);
    auto x = tensor({64}, std::vector<float>(64, 1.0f)), at = tensor({1}, {0});
    std::vector<float> seen;
    std::uint64_t invalidations = 0;
    for (int call = 0; call < 6; ++call) {
      for (int i = 0; i < 64; ++i) x->values()[i] = 0.25f * static_cast<float>((i + call) % 7) - 0.75f;
      at->values()[0] = static_cast<float>(call % 8);
      const auto loss = flat(step({x, at})[0]);
      seen.insert(seen.end(), loss.begin(), loss.end());
      if (call == 0) invalidations = device.cache_invalidations;
    }
    if (on_nerve) {
      const auto *plan = FunctionAccess::plan(step, {{64}, {1}});
      check(plan && plan->stages.size() > 2, "the scattering step has several stages");
      check(std::any_of(plan->stages.begin(), plan->stages.end(),
                        [](const auto &stage) { return stage.updates != program_detail::no_value; }),
            "the scattering step updates its cache in place");
      check(device.cache_invalidations == invalidations, "scattering steps after the first drop no GPU cache");
    }
    step.download_state();
    for (const auto &state : {w, m, cache}) seen.insert(seen.end(), state->values().begin(), state->values().end());
    return seen;
  };
  CompileOptions cuda{Device::cuda()};
  for (bool in_place_only : {false, true})
    equal_bits(scattering(nerve, in_place_only), scattering(cuda, in_place_only),
               in_place_only ? "six steps whose only state is updated in place"
                             : "six steps with swapped states and a state updated in place");
}

static void swapped_program_parities(bool timed) {
  using program_detail::ProgramDownload, program_detail::ProgramUpload, program_detail::ValueId;
  CompileOptions nerve{Device::nerve()}, cuda{Device::cuda()};
  nerve.nerve.context = shared_context();
  nerve.nerve.stage_timing = timed;
  const auto &device = *nerve_detail::ProgramAccess::state(shared_context());
  constexpr int n = 4096, rows = 16, width = 32;
  std::vector<float> w0(n), x0(n);
  for (int i = 0; i < n; ++i) {
    w0[i] = 0.25f * static_cast<float>(i % 97) - 3.0f;
    x0[i] = 0.5f * static_cast<float>(i % 13) - 2.0f;
  }
  auto w = tensor({n}, w0), m = zeros({n}), x = tensor({n}, x0), cache = zeros({rows, width}), at = tensor({1}, {0}),
       row = zeros({1, width});
  auto plan = program_detail::plan_program({sum(w * x, {-1}, true), w * tensor(3.0f) + m, w * tensor(0.5f) + x,
                                            m * tensor(0.75f) + w * x, scatter(cache, at, row + sum(x, {-1}, true))},
                                           program_detail::generate_options(nerve));
  const ValueId total = plan.results[0], scaled = plan.results[1];
  const ValueId w_id = value_of(plan, w), m_id = value_of(plan, m), cache_id = value_of(plan, cache);
  const ValueId x_id = value_of(plan, x), at_id = value_of(plan, at), row_id = value_of(plan, row);
  const std::vector<std::pair<ValueId, ValueId>> swaps{{w_id, plan.results[2]}, {m_id, plan.results[3]}, {cache_id, plan.results[4]}};
  plan.results.resize(2);
  program_detail::scatter_states_in_place(plan, swaps);
  check(std::any_of(plan.stages.begin(), plan.stages.end(), [&](const auto &stage) { return stage.updates == cache_id; }),
        "the program updates its cache in place");
  program_detail::ProgramExecutor on_nv(plan, nerve, swaps), on_cuda(plan, cuda, swaps);
  for (auto *program : {&on_nv, &on_cuda}) program->upload_inputs(every_input(plan));
  const std::string kind = timed ? "timed swapped program" : "swapped program";
  std::uint64_t invalidations = 0, submissions = 0;
  constexpr int steps = 6;
  for (int step = 0; step < steps; ++step) {
    const std::string name = kind + ", step " + std::to_string(step) + " on parity " + std::to_string(step % 2);
    for (int i = 0; i < n; ++i) x0[i] = 0.5f * static_cast<float>((i + 3 * step) % 13) - 2.0f;
    std::vector<float> where{static_cast<float>((5 * step) % rows)}, values(width, static_cast<float>(step) - 1.5f);
    const ProgramUpload changed[] = {{x_id, std::as_bytes(std::span(x0))},
                                     {at_id, std::as_bytes(std::span(where))},
                                     {row_id, std::as_bytes(std::span(values))}};
    for (auto *program : {&on_nv, &on_cuda}) {
      program->upload_inputs(changed);
      program->run();
    }
    if (timed) {
      const auto &ms = on_nv.nerve_timings().stage_ms;
      check(ms.size() == launch_count(plan), name + " records a time for each launch");
      check(std::all_of(ms.begin(), ms.end(), [](double each) { return each >= 0; }) &&
                std::accumulate(ms.begin(), ms.end(), 0.0) > 0,
            name + "'s launches take time and none is negative");
    }
    auto download = [](const program_detail::ProgramExecutor &program, std::vector<ValueId> ids,
                       const std::vector<size_t> &sizes) {
      std::vector<std::vector<float>> out;
      for (size_t size : sizes) out.emplace_back(size, std::bit_cast<float>(first_poison));
      std::vector<ProgramDownload> batch;
      for (size_t i = 0; i < ids.size(); ++i) batch.push_back({ids[i], out[i]});
      program.download(batch);
      return out;
    };
    const auto got = download(on_nv, {total, scaled}, {1, n}), want = download(on_cuda, {total, scaled}, {1, n});
    for (size_t i = 0; i < got.size(); ++i) {
      written(got[i], name + " result " + std::to_string(i));
      equal_bits(got[i], want[i], name + " result " + std::to_string(i));
    }
    on_nv.commit();
    on_cuda.commit();
    const std::vector<size_t> state_sizes{n, n, rows * width};
    const auto state = download(on_nv, {w_id, m_id, cache_id}, state_sizes);
    const auto expected = download(on_cuda, {w_id, m_id, cache_id}, state_sizes);
    for (size_t i = 0; i < state.size(); ++i) {
      written(state[i], name + " state " + std::to_string(i));
      equal_bits(state[i], expected[i], name + " state " + std::to_string(i));
    }
    if (step == 0) {
      invalidations = device.cache_invalidations;
      submissions = device.compute_submissions;
    }
  }
  check(device.cache_invalidations == invalidations, kind + " steps after the first drop no GPU cache");
  check(device.compute_submissions - submissions == std::uint64_t(steps - 1), kind + " steps are one submission each");
}

static std::string parameter_name(const GeneratedKernel &kernel, size_t argument) {
  const std::string entry = kernel.launches.front().entry_name;
  const size_t open = kernel.source.find("void " + entry + "(");
  check(open != std::string::npos, "the stage's entry point is in its source");
  const size_t start = kernel.source.find('(', open) + 1, end = kernel.source.find(')', start);
  std::string list = kernel.source.substr(start, end - start);
  for (size_t i = 0; i < argument; ++i) list = list.substr(list.find(',') + 1);
  list = list.substr(0, list.find(','));
  while (!list.empty() && !(std::isalnum(static_cast<unsigned char>(list.back())) || list.back() == '_')) list.pop_back();
  size_t from = list.size();
  while (from && (std::isalnum(static_cast<unsigned char>(list[from - 1])) || list[from - 1] == '_')) --from;
  check(from < list.size(), "the stage's source names argument " + std::to_string(argument));
  return list.substr(from);
}

static void swapped_program_fault(bool timed) {
  using program_detail::ValueId;
  auto w = zeros({256});
  CompileOptions options{Device::nerve()};
  options.nerve.context = NerveContext::create();
  options.nerve.stage_timing = timed;
  auto plan = program_detail::plan_program({w * tensor(2.0f), w + tensor(1.0f)}, program_detail::generate_options(options));
  const ValueId w_id = value_of(plan, w), doubled = plan.results[0], next = plan.results[1];
  plan.results.resize(1);
  size_t writer = plan.stages.size();
  for (size_t i = 0; i < plan.stages.size(); ++i)
    if (program_detail::stage_output(plan.stages[i]) == next) writer = i;
  check(writer < plan.stages.size(), "a stage writes w's next value");
  auto &faulty = plan.stages[writer];
  size_t reads = faulty.binding_values.size();
  for (const auto &b : faulty.kernel.bindings)
    if (b.role == BufferRole::Input && faulty.binding_values[b.argument_index] == w_id) reads = b.argument_index;
  check(reads < faulty.binding_values.size(), "the stage writing w's next value reads w");
  const std::string entry = faulty.kernel.launches.front().entry_name;
  const size_t body = faulty.kernel.source.find('{', faulty.kernel.source.find("void " + entry + "("));
  faulty.kernel.source.insert(body + 1, "\n  if (threadIdx.x == 0 && blockIdx.x == 0 && " + parameter_name(faulty.kernel, reads) +
                                            "[0] > 0.5f) *(volatile float *)0x7f0000000000ull = 0.0f;\n");
  program_detail::ProgramExecutor program(plan, options, {{w_id, next}});
  program.upload_inputs(every_input(plan));
  program.run();
  std::vector<float> out(256, std::bit_cast<float>(first_poison));
  const program_detail::ProgramDownload result[] = {{doubled, out}};
  program.download(result);
  check(out == std::vector<float>(256, 0.0f), "parity 0 runs before w is positive");
  program.commit();
  const std::string error = rejects_exactly<std::runtime_error>([&] { program.run(); }, "parity 1 of a faulting program", "nerve: ");
  std::cout << "nerve fault on parity 1 of a" << (timed ? " timed" : "") << " swapped program: " << error << '\n';
  check(error.find("while running a program of " + std::to_string(plan.stages.size()) + " stages") != std::string::npos &&
            error.find("stage " + entry + " faulted writing the page at 0x7f0000000000") != std::string::npos,
        "the error names the program and the stage that faulted on parity 1: " + error);
  for (size_t other = 0; other < plan.stages.size(); ++other)
    if (other != writer)
      check(error.find(plan.stages[other].kernel.launches.front().entry_name) == std::string::npos,
            "the error names no other stage: " + error);
  check(program.nerve_timings().stage_ms.empty(), "a faulting run on parity 1 records no stage times");
  std::fill(out.begin(), out.end(), std::bit_cast<float>(first_poison));
  const program_detail::ProgramDownload state[] = {{w_id, out}};
  const std::string after = rejects_exactly<std::runtime_error>([&] { program.download(state); }, "a download after the fault", "nerve: ");
  check(after.find("unusable") != std::string::npos && std::all_of(out.begin(), out.end(), poisoned_bits),
        "the context is unusable and the download writes nothing: " + after);
  rejects_exactly<std::runtime_error>([&] { program.run(); }, "a run after the fault", "nerve: ");
}

static void program_downloads() {
  using program_detail::ProgramDownload, program_detail::ValueId;
  const size_t chunk = nerve_detail::Gpu::staging_chunk_bytes / sizeof(float);
  const size_t sizes[] = {chunk + chunk / 2, 2 * chunk + 5};
  for (bool faulting : {false, true}) {
    NerveContext context = faulting ? NerveContext::create() : shared_context();
    CompileOptions options{Device::nerve()};
    options.nerve.context = context;
    std::vector<float> a(sizes[0]), b(sizes[1]);
    std::iota(a.begin(), a.end(), 0.0f);
    std::iota(b.begin(), b.end(), 0.0f);
    auto big = tensor({static_cast<int>(sizes[0])}, a), bigger = tensor({static_cast<int>(sizes[1])}, b);
    auto plan = program_detail::plan_program({big * tensor(2.0f), sum(tensor({4}, {1, 2, 3, 4}), {-1}, true),
                                              bigger * tensor(2.0f) + tensor(1.0f), tensor({0, 4}, std::vector<float>{}) * tensor(2.0f)},
                                             program_detail::generate_options(options));
    const auto results = plan.results;
    program_detail::ProgramExecutor program(plan, options);
    program.upload_inputs(every_input(plan));
    program.run();
    const auto poison = std::bit_cast<float>(first_poison);
    std::vector<float> first(sizes[0], poison), small(1, poison), second(sizes[1], poison), none;
    const ProgramDownload batch[] = {{results[0], first}, {results[1], small}, {results[2], second}, {results[3], none}};
    if (faulting) {
      auto bad = NerveKernel::compile(two_stages(R"(extern "C" __global__ void kernel_stage_0(const float *in, float *mid, float *out) {
  mid[0] = in[0];
}
extern "C" __global__ void kernel_stage_1(const float *in, float *mid, float *out) {
  volatile float *nowhere = (volatile float *)0x7f0000000000ull;
  nowhere[threadIdx.x] = mid[0];
  out[0] = 1.0f;
})"), NerveOptions{0, context});
      auto one = context.allocate({1}), bad_out = context.allocate({1});
      one.upload(std::vector<float>{1.0f});
      NerveDeviceInput bad_in[] = {{0, &one}};
      bad.run_device(bad_in, bad_out);
      const std::string error = rejects_exactly<std::runtime_error>([&] { program.download(batch); }, "a download after a queued fault", "nerve: ");
      check(error.find("stage kernel_stage_1 faulted writing the page at 0x7f0000000000") != std::string::npos,
            "the download reports the queued fault: " + error);
      for (const auto *span : {&first, &small, &second})
        check(std::all_of(span->begin(), span->end(), poisoned_bits), "a download that meets a queued fault writes no result");
      const ProgramDownload empty[] = {{results[3], none}};
      const std::string after = rejects_exactly<std::runtime_error>([&] { program.download(empty); }, "an empty download after the fault", "nerve: ");
      check(after.find("unusable") != std::string::npos, "an empty download on a faulted context throws: " + after);
      continue;
    }
    program.download(batch);
    size_t wrong = small[0] != 10.0f;
    for (size_t i = 0; i < sizes[0]; ++i) wrong += first[i] != 2.0f * a[i];
    for (size_t i = 0; i < sizes[1]; ++i) wrong += second[i] != 2.0f * b[i] + 1.0f;
    check(wrong == 0, std::to_string(wrong) + " elements of a batch of pinned, 12 MiB, 16 MiB and empty results came back wrong");

    std::fill(first.begin(), first.end(), poison);
    small[0] = poison;
    std::vector<float> short_span(sizes[1] - 1);
    const ProgramDownload rejected[] = {{results[0], first}, {results[1], small}, {results[2], short_span}};
    rejects<std::invalid_argument>([&] { program.download(rejected); }, "a batch with a span of the wrong size");
    check(std::all_of(first.begin(), first.end(), poisoned_bits) && poisoned_bits(small[0]),
          "a rejected batch writes none of its spans");
  }
}

using Layout = std::vector<std::vector<std::uint32_t>>;

static std::string unmapped(size_t launch, std::uint64_t offset = 0) {
  char text[24];
  std::snprintf(text, sizeof text, "0x%llx", 0x7f0000000000ull + 0x1000ull * launch + offset);
  return text;
}

static size_t active_launches(const Layout &layout) {
  size_t count = 0;
  for (const auto &stage : layout) count += static_cast<size_t>(std::count_if(stage.begin(), stage.end(), [](std::uint32_t g) { return g; }));
  return count;
}

static std::string launch_entry(const std::string &prefix, size_t stage, size_t launch) {
  return prefix + "_s" + std::to_string(stage) + "_l" + std::to_string(launch);
}

static std::string writes_unmapped(size_t launch) { return "*(volatile float *)" + unmapped(launch, 0x124) + "ull = 1.0f;"; }

static size_t lay_out(GeneratedKernel &kernel, const std::string &prefix, size_t stage, const std::vector<std::uint32_t> &grids,
                      size_t first, size_t faulting, const std::function<std::string(size_t)> &fault = writes_unmapped) {
  std::string parameters;
  for (size_t b = 0; b < kernel.bindings.size(); ++b) parameters += (b ? ", float *b" : "float *b") + std::to_string(b);
  kernel.source.clear();
  kernel.launches.clear();
  for (size_t l = 0; l < grids.size(); ++l) {
    const std::string entry = launch_entry(prefix, stage, l);
    const bool faults = grids[l] && first == faulting;
    if (faults) kernel.source += "__device__ unsigned " + entry + "_runs;\n";
    kernel.source += "extern \"C\" __global__ void " + entry + "(" + parameters + ") {\n";
    if (faults)
      kernel.source += "  if (threadIdx.x == 0 && blockIdx.x == 0 && atomicAdd(&" + entry + "_runs, 1u) == 1u) {\n    " +
                       fault(first) + "\n  }\n";
    kernel.source += "}\n";
    KernelLaunch launch{};
    launch.entry_name = entry;
    launch.grid_x = grids[l];
    launch.block_x = 32;
    kernel.launches.push_back(launch);
    if (grids[l]) ++first;
  }
  return first;
}

static void names_only(const std::string &error, const std::string &prefix, const Layout &layout, size_t faulting,
                       const std::string &then, const std::string &what) {
  size_t number = 0;
  for (size_t s = 0; s < layout.size(); ++s)
    for (size_t l = 0; l < layout[s].size(); ++l) {
      const std::string entry = launch_entry(prefix, s, l);
      if (layout[s][l] && number++ == faulting)
        check(error.find("stage " + entry + then) != std::string::npos,
              what + " names launch " + std::to_string(faulting) + ", " + entry + then + ": " + error);
      else
        check(error.find(entry) == std::string::npos, what + " names no other launch, such as " + entry + ": " + error);
    }
}
static void names_only(const std::string &error, const std::string &prefix, const Layout &layout, size_t faulting,
                       const std::string &what) {
  check(error.find("error 31") != std::string::npos, what + " reports the GPU's error code: " + error);
  names_only(error, prefix, layout, faulting, " faulted writing the page at " + unmapped(faulting) + ";", what);
}

static void others_still_work(const std::function<void()> &refused, const std::string &what) {
  const std::string later = rejects_exactly<std::runtime_error>(refused, "later work after " + what, "nerve: ");
  check(later.find("unusable") != std::string::npos, "the faulted context refuses later work after " + what + ": " + later);
  auto x = tensor({3}, {1, 2, 3});
  for (const NerveContext &context : {shared_context(), NerveContext::create()}) {
    NerveOptions options;
    options.context = context;
    check(NerveKernel::compile(generate(x * tensor(2.0f) + tensor(1.0f), {genType::CUDA}), options).run() ==
              std::vector<float>({3, 5, 7}),
          "another context, and a new one, still compute after " + what);
  }
}

static void launch_faults(bool timed) {
  const std::string suffix = timed ? ", timed" : "";
  const Layout kernel_layout = {{1, 0, 1, 2}};
  for (size_t faulting : {size_t{0}, active_launches(kernel_layout) - 1})
    for (bool queued : {false, true}) {
      const std::string what = "a fault in launch " + std::to_string(faulting) + " of a kernel after a successful " +
                               (queued ? "queued run" : "run") + suffix;
      GeneratedKernel generated;
      generated.backend = genType::CUDA;
      generated.kernel_name = "fault";
      generated.bindings.push_back({0, BufferRole::Input, Dtype::FLOAT, {1}, 1, 4, tensor({1}, {1.0f})});
      generated.bindings.push_back({1, BufferRole::Output, Dtype::FLOAT, {1}, 1, 4, nullptr});
      lay_out(generated, "kernel", 0, kernel_layout[0], 0, faulting);
      NerveOptions options;
      options.context = NerveContext::create();
      options.stage_timing = timed;
      auto kernel = NerveKernel::compile(generated, options);
      auto in = options.context->allocate({1}), out = options.context->allocate({1});
      in.upload(std::vector<float>{1.0f});
      NerveDeviceInput from[] = {{0, &in}};
      std::string error;
      if (queued) {
        kernel.run_device(from, out);
        if (timed) check(kernel.timings().stage_ms.size() == 3, "the run before the fault is timed: " + what);
        error = rejects_exactly<std::runtime_error>(
            [&] {
              kernel.run_device(from, out);
              downloaded(out);
            },
            what, "nerve: ");
      } else {
        kernel.run();
        error = rejects_exactly<std::runtime_error>([&] { kernel.run(); }, what, "nerve: ");
      }
      std::cout << "nerve " << what << ": " << error << '\n';
      check(error.find("while running fault") != std::string::npos, what + " names the kernel: " + error);
      names_only(error, "kernel", kernel_layout, faulting, what);
      others_still_work([&] { kernel.run(); }, what);
    }

  const std::vector<int> shape = {64, 64};
  auto traced = jit(half_and_center, Device::cuda());
  traced.compile({shape});
  const auto base = *FunctionAccess::plan(traced, {shape});
  const Layout layout = {{4}, {2, 0, 1, 3}, {0}, {1}, {2}, {1, 1}};
  check(base.stages.size() == layout.size(), "the program has a stage for each entry of the layout");
  const std::vector<float> ones(64 * 64, 1.0f);
  std::vector<program_detail::ProgramUpload> inputs;
  for (program_detail::ValueId id = 0; id < base.values.size(); ++id)
    if (base.values[id].input) inputs.push_back({id, std::as_bytes(std::span(ones))});
  const size_t launches = active_launches(layout);
  for (size_t faulting : {size_t{0}, size_t{2}, size_t{4}, launches - 1}) {
    const std::string what = "a fault in launch " + std::to_string(faulting) + " of a program after a successful run" + suffix;
    auto plan = base;
    for (size_t s = 0, first = 0; s < layout.size(); ++s) first = lay_out(plan.stages[s].kernel, "program", s, layout[s], first, faulting);
    CompileOptions options{Device::nerve()};
    options.nerve.context = NerveContext::create();
    options.nerve.stage_timing = timed;
    program_detail::ProgramExecutor program(plan, options);
    program.upload_inputs(inputs);
    program.run();
    check(program.nerve_timings().stage_ms.size() == (timed ? launches : 0u), "the run before the fault is timed only with stage timing: " + what);
    const std::string error = rejects_exactly<std::runtime_error>([&] { program.run(); }, what, "nerve: ");
    std::cout << "nerve " << what << ": " << error << '\n';
    check(error.find("while running a program of 6 stages") != std::string::npos, what + " names the program: " + error);
    names_only(error, "program", layout, faulting, what);
    check(program.nerve_timings().stage_ms.empty(), "a program run that faults records no stage times: " + what);
    others_still_work([&] { program.run(); }, what);
  }
}

static size_t warp_faults(bool timed) {
  struct Kind {
    const char *what, *statement, *reported, *may_also = nullptr;
  };
  // The GPU records no address for a trap.
  const Kind kinds[] = {
      {"a trap", "__trap();", " stopped on an illegal instruction encoding (warp error 0x9) at offset 0x"},
      {"a trap before a store", "b1[0] = 3.0f; asm volatile(\"trap;\"); b1[0] = 5.0f;",
       " stopped on an illegal instruction encoding (warp error 0x9) at offset 0x"},
      {"a misaligned write", "*(volatile float *)((char *)b1 + 2) = 1.0f;",
       " stopped on a misaligned address (warp error 0xf) accessing 0x"},
      // The RTX 3060 Ti reports the MMU fault and, in some runs, the warp error
      // too; the RTX 5070 has reported the MMU fault alone.
      {"a misaligned write to an unmapped page", "*(volatile float *)0x7f0000000002ull = 1.0f;",
       " faulted writing the page at 0x7f0000000000;",
       "stage kernel_s0_l3 stopped on a misaligned address (warp error 0xf) accessing 0x7f0000000002 at offset 0x"},
      {"a shared write out of range", "extern __shared__ float s[]; volatile float *p = s; p[1000000] = 1.0f;",
       " stopped on an out-of-range address (warp error 0xe) accessing 0x"},
  };
  const std::string suffix = timed ? ", timed" : "";
  size_t failures = 0;
  auto offset_is_an_instruction = [](const std::string &error, const std::string &what) {
    const size_t at = error.find(" at offset 0x");
    check(at != std::string::npos, what + " names an offset into the stage's code: " + error);
    const unsigned long long offset = std::stoull(error.substr(at + 13), nullptr, 16);
    check(offset % 16 == 0 && offset < 0x10000, what + " names the offset of an instruction: " + error);
    check(error.find(" of its code, on 1 SM;") != std::string::npos, what + " was raised on one SM: " + error);
  };
  auto faulting_run = [&](const std::string &what, const NerveContext &context, const std::function<void()> &second,
                          const std::function<std::string()> &after) {
    const auto before = std::chrono::steady_clock::now();
    try {
      second();
    } catch (const std::runtime_error &e) {
      std::cout << "nerve " << what << ", reported in "
                << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before).count() << " ms: " << e.what()
                << '\n';
      return std::string(e.what());
    }
    std::string sms;
    {
      const auto gpu = nerve_detail::ProgramAccess::state(context);
      std::lock_guard lock(gpu->mutex);
      sms = gpu->warp_error(nerve_detail::Work{"nothing", {}}, 0);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    std::string later = "the context ran a good kernel";
    try {
      NerveOptions options;
      options.context = context;
      auto good = NerveKernel::compile(generate(tensor({3}, {1, 2, 3}) + tensor(1.0f), {genType::CUDA}), options);
      if (good.run() != std::vector<float>({2, 3, 4})) later = "the context ran a good kernel to a wrong result";
    } catch (const std::exception &e) {
      later = std::string("a good kernel on the context threw: ") + e.what();
    }
    std::cout << "nerve " << what << ": the run reported no error; " << after() << "; the SMs' error state holds "
              << (sms.empty() ? std::string("no warp error") : sms) << "; 200 ms later " << later << '\n';
    throw std::runtime_error(what + " reported no error");
  };
  const Layout kernel_layout = {{1, 0, 1, 2}};
  for (const Kind &kind : kinds) {
    const std::string what = std::string(kind.what) + " in the last launch of a kernel after a successful run" + suffix;
    each_case(failures, what, [&] {
      GeneratedKernel generated;
      generated.backend = genType::CUDA;
      generated.kernel_name = "fault";
      generated.bindings.push_back({0, BufferRole::Input, Dtype::FLOAT, {1}, 1, 4, tensor({1}, {1.0f})});
      generated.bindings.push_back({1, BufferRole::Output, Dtype::FLOAT, {1}, 1, 4, nullptr});
      lay_out(generated, "kernel", 0, kernel_layout[0], 0, 2, [&](size_t) { return kind.statement; });
      NerveOptions options;
      options.context = NerveContext::create();
      options.stage_timing = timed;
      auto kernel = NerveKernel::compile(generated, options);
      kernel.run();
      std::vector<float> out(1);
      const std::string error = faulting_run(what, *options.context, [&] { kernel.run_into(out); },
                                             [&] { return "its output is " + std::to_string(out[0]); });
      check(error.find(" while running fault") != std::string::npos, what + " names the kernel: " + error);
      names_only(error, "kernel", kernel_layout, 2, kind.reported, what);
      if (!kind.may_also) offset_is_an_instruction(error, what);
      else if (error.find(" stopped on ") != std::string::npos) {
        check(error.find(kind.may_also) != std::string::npos, what + " reports the warp error it raised: " + error);
        offset_is_an_instruction(error, what);
      }
      others_still_work([&] { kernel.run(); }, what);
    });
  }

  const std::string what = "a trap in the launch after a program's empty stage, after a successful run" + suffix;
  each_case(failures, what, [&] {
    const std::vector<int> shape = {64, 64};
    auto traced = jit(half_and_center, Device::cuda());
    traced.compile({shape});
    auto plan = *FunctionAccess::plan(traced, {shape});
    const Layout layout = {{4}, {2, 0, 1, 3}, {0}, {1}, {2}, {1, 1}};
    for (size_t s = 0, first = 0; s < layout.size(); ++s)
      first = lay_out(plan.stages[s].kernel, "program", s, layout[s], first, 4, [](size_t) { return "__trap();"; });
    CompileOptions options{Device::nerve()};
    options.nerve.context = NerveContext::create();
    options.nerve.stage_timing = timed;
    program_detail::ProgramExecutor program(plan, options);
    const std::vector<float> ones(64 * 64, 1.0f);
    std::vector<program_detail::ProgramUpload> inputs;
    for (program_detail::ValueId id = 0; id < plan.values.size(); ++id)
      if (plan.values[id].input) inputs.push_back({id, std::as_bytes(std::span(ones))});
    program.upload_inputs(inputs);
    program.run();
    const std::string error = faulting_run(what, *options.nerve.context, [&] { program.run(); }, [] { return "the program ran"; });
    check(error.find("error 13 while running a program of 6 stages") != std::string::npos, what + " names the program: " + error);
    names_only(error, "program", layout, 4, kinds[0].reported, what);
    offset_is_an_instruction(error, what);
    others_still_work([&] { program.run(); }, what);
  });
  return failures;
}

static void fault(bool timed) {
  const GeneratedKernel writes_late = two_stages(R"(extern "C" __global__ void kernel_stage_0(const float *in, float *mid, float *out) {
  mid[0] = in[0];
}
extern "C" __global__ void kernel_stage_1(const float *in, float *mid, float *out) {
  volatile float *nowhere = (volatile float *)0x7f0000000000ull;
  nowhere[threadIdx.x] = mid[0];
  out[0] = 1.0f;
})");
  const GeneratedKernel reads_early = two_stages(R"(extern "C" __global__ void kernel_stage_0(const float *in, float *mid, float *out) {
  volatile const float *nowhere = (volatile const float *)0x7f0000001000ull;
  float value = in[0];
  if (value > 0.0f) value += nowhere[threadIdx.x];
  mid[0] = value;
}
extern "C" __global__ void kernel_stage_1(const float *in, float *mid, float *out) {
  out[0] = mid[0];
})");

  auto context = NerveContext::create();
  NerveOptions options;
  options.context = context;
  options.stage_timing = timed;
  auto x = tensor({3}, {1, 2, 3});
  auto good = NerveKernel::compile(generate(x + tensor(1.0f), {genType::CUDA}), options);
  check(good.run() == std::vector<float>({2, 3, 4}), "the context works before the fault");
  check(good.timings().stage_ms.size() == (timed ? 1u : 0u), "the run before the fault is timed only with stage timing");
  auto kernel = NerveKernel::compile(writes_late, options);
  const std::string wrote = rejects_exactly<std::runtime_error>([&] { kernel.run(); }, "a kernel writing an unmapped address", "nerve: ");
  check(wrote.find("error 31") != std::string::npos && wrote.find("fault") != std::string::npos,
        "the error names the fault and the kernel: " + wrote);
  const std::string after = rejects_exactly<std::runtime_error>([&] { good.run(); }, "a run on the faulted context", "nerve: ");
  check(after.find("unusable") != std::string::npos, "later work is refused: " + after);
  rejects_exactly<std::runtime_error>([&] { context.allocate({4}); }, "an allocation on the faulted context", "nerve: ");
  options.context = shared_context();
  check(NerveKernel::compile(generate(x + tensor(1.0f), {genType::CUDA}), options).run() == std::vector<float>({2, 3, 4}),
        "another context is unaffected");
  options.context = NerveContext::create();
  check(NerveKernel::compile(generate(x + tensor(1.0f), {genType::CUDA}), options).run() == std::vector<float>({2, 3, 4}),
        "a new context works after the fault");
  auto reader = NerveKernel::compile(reads_early, options);
  const float safe[] = {0.0f}, faulting[] = {1.0f};
  reader.bind_input(0, safe);
  check(reader.run() == std::vector<float>({0.0f}), "both stages finish before the read faults");
  reader.bind_input(0, faulting);
  const std::string read = rejects_exactly<std::runtime_error>([&] { reader.run(); }, "a rerun reading an unmapped address", "nerve: ");
  std::cout << "nerve fault on a" << (timed ? " timed" : "") << " write: " << wrote << "\nnerve fault on a" << (timed ? " timed" : "")
            << " read: " << read << '\n';

  check(wrote.find("stage kernel_stage_1 faulted writing the page at 0x7f0000000000") != std::string::npos,
        "the error names the stage, access and address of a write: " + wrote);
  check(wrote.find("kernel_stage_0") == std::string::npos, "the error does not name the stage that finished: " + wrote);
  check(after.find("stage kernel_stage_1 faulted writing the page at 0x7f0000000000") != std::string::npos,
        "later work repeats what faulted: " + after);
  check(read.find("stage kernel_stage_0 faulted reading the page at 0x7f0000001000") != std::string::npos,
        "the error names the stage, access and address of a read: " + read);
  check(read.find("kernel_stage_1") == std::string::npos, "the error does not name a stage the faulting run never reached: " + read);
}

int main(int argc, char **argv) {
  bool require = false;
  std::filesystem::path work;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--require") == 0) require = true;
    else if (std::strcmp(argv[i], "--work-root") == 0 && i + 1 < argc) work = argv[++i];
    else {
      std::cerr << "unknown argument: " << argv[i] << '\n';
      return 1;
    }
  }
  if (work.empty()) {
    std::cerr << "missing --work-root\n";
    return 1;
  }
  const auto available = nerve_availability();
  if (!available.available) {
    std::cerr << available.reason << '\n';
    return require ? 1 : 77;
  }
  try {
    kernel_api();
    source_kernels();
    compile_cache(work);
    program_cache(work);
    transfers();
    narrow_transfers();
    transfers_after_queued_fault();
    input_updates();
    resident();
    address_reuse();
    traced_function();
    resident_programs();
    resident_uploads();
    swapped_resident_steps();
    program_downloads();
    host_visible_values();
    chained_stages_see_previous_stage_writes();
    numeric_corpus();
    nan_and_signed_zero_comparisons();
    large_graphs_match_cuda();
    many_pointer_arguments();
    contexts_release();
    stack_growth();
    search_and_training();
    hand_written_operations();
    beside_cuda();
    queued_runs();
    stage_timing();
    timed_runs();
    timed_programs();
    for (bool timed : {false, true}) swapped_program_parities(timed);
    size_t warp_failures = 0;
    for (bool timed : {false, true}) {
      fault(timed);
      queued_fault(timed);
      program_fault(timed);
      swapped_program_fault(timed);
      launch_faults(timed);
      warp_failures += warp_faults(timed);
    }
    check(!warp_failures, std::to_string(warp_failures) + " warp fault cases failed");
    std::cout << "nerve hardware tests passed: " << checks << " checks on " << available.reason << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
