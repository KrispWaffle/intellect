#include "backends/cuda/program.hpp"
#include "backends/cuda/program_internal.hpp"
#include "backends/cuda/program_storage.hpp"
#include "backends/cuda/runtime_test.hpp"
#include "frontend/autograd.hpp"
#include "frontend/resident_training.hpp"
#include "support/check.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>
#include <numeric>
#include <string>
#include <type_traits>

using cuda_detail::ProgramExecutor;
using namespace cuda_detail::test;
using program_detail::ProgramPlan;
using program_detail::ProgramUpload;
using program_detail::ValueId;
using program_detail::plan_program;
static_assert(std::is_nothrow_move_constructible_v<ProgramExecutor>);
static_assert(std::is_nothrow_move_assignable_v<ProgramExecutor>);
static_assert(!std::is_copy_constructible_v<ProgramExecutor>);

namespace {
GenerateOptions code() { return GenerateOptions{Backend::CUDA}; }
ValueId input_id(const ProgramPlan &p, const std::shared_ptr<Tensor> &t) {
  for (ValueId i = 0; i < p.values.size(); ++i) if (p.values[i].input == t) return i;
  throw std::runtime_error("missing program input");
}
uint64_t calls(const DriverCounters &c, DriverCall kind) { return c.calls[static_cast<size_t>(kind)]; }
void equal_bits(std::span<const float> a, std::span<const float> b, const std::string &what) {
  check(a.size() == b.size(), what + " size");
  for (size_t i = 0; i < a.size(); ++i)
    check((std::isnan(a[i]) && std::isnan(b[i])) ||
          std::bit_cast<uint32_t>(a[i]) == std::bit_cast<uint32_t>(b[i]), what + " element " + std::to_string(i));
}
std::vector<float> read(const ProgramExecutor &e, ValueId id, size_t n) {
  std::vector<float> out(n); e.download(id, out); return out;
}
CUcontext current() {
  CUcontext result = nullptr;
  cuda_detail::check(cuCtxGetCurrent(&result), "cuCtxGetCurrent test");
  return result;
}
struct CallerContext {
  CUcontext previous = current(), owned = nullptr;
  CallerContext() {
    CUdevice device;
    cuda_detail::check(cuDeviceGet(&device, 0), "cuDeviceGet test");
    cuda_detail::check(cuda_detail::create_context(&owned, 0, device), "cuCtxCreate test");
  }
  ~CallerContext() { if (owned) cuCtxDestroy(owned); }
  void preserved(const std::string &what) const { check(current() == owned, what + " preserves caller context"); }
};
struct Training {
  std::shared_ptr<Tensor> w = tensor({3}, {1, 2, 3});
  std::shared_ptr<Tensor> x = tensor({3}, {4, 5, 6});
  ProgramPlan plan;
  ValueId weights, inputs, next, loss, forward;
  Training() {
    auto y = w + x;
    plan = plan_program({sum(y * y), w - tensor(0.25f) * y, y}, code());
    weights = input_id(plan, w); inputs = input_id(plan, x);
    loss = plan.results[0]; next = plan.results[1]; forward = plan.results[2];
  }
  std::vector<std::pair<ValueId, ValueId>> swaps() const { return {{weights, next}}; }
};

void resident(bool graphs) {
  CallerContext caller;
  Training t;
  CudaJitOptions options;
  options.graphs = graphs;
  options.stage_timing = !graphs;
  ScopedDriverProbe probe;
  ProgramExecutor e(t.plan, options, t.swaps());
  caller.preserved("compile");
  check(calls(probe.counters(), DriverCall::HtoD) == 0, "constructor uploads nothing");
  rejects<std::logic_error>([&] { e.run(); }, "uninitialized program inputs");
  rejects<std::logic_error>([&] { read(e, t.weights, 3); }, "uninitialized external download");
  e.commit(); // A failed run cannot arm the state swap.
  e.upload(t.weights, t.w->values());
  rejects<std::logic_error>([&] { e.run(); }, "every external input must be uploaded");
  std::vector<float> w{1, 2, 3}, x{4, 5, 6};
  for (int step = 0; step != 4; ++step) {
    x[0] = 4.0f + step;
    e.upload(t.inputs, x);
    std::vector<float> expected_y(3), expected_w(3);
    float loss = 0;
    for (size_t i = 0; i < w.size(); ++i) {
      expected_y[i] = w[i] + x[i];
      volatile float square = expected_y[i] * expected_y[i];
      loss += square;
      volatile float update = 0.25f * expected_y[i];
      expected_w[i] = w[i] - update;
    }
    const auto before = probe.counters();
    const double uploads_ms = e.timings().upload_ms;
    check(uploads_ms > 0, "explicit upload timing recorded");
    e.run();
    check(e.timings().upload_ms == uploads_ms, "run preserves accumulated upload timing");
    const auto after = probe.counters();
    for (auto kind : {DriverCall::HtoD, DriverCall::DtoH, DriverCall::Allocate, DriverCall::Compile, DriverCall::ModuleLoad, DriverCall::StreamSync})
      check(calls(before, kind) == calls(after, kind), "resident run has no transfers/allocations/compiles/stream waits");
    check(calls(after, DriverCall::EventSync) - calls(before, DriverCall::EventSync) == 1,
          "one execution synchronization for the entire program");
    caller.preserved("run");
    equal_bits(read(e, t.forward, 3), expected_y, "shared forward");
    equal_bits(read(e, t.next, 3), expected_w, "next weights before commit");
    equal_bits(read(e, t.weights, 3), w, "current weights unchanged before commit");
    equal_bits(read(e, t.loss, 1), std::vector<float>{loss}, "loss");
    if (graphs) check(e.timings().stage_ms.empty(), "graph timing has no per-stage samples");
    else {
      size_t launches = 0;
      for (const auto &s : t.plan.stages) launches += s.kernel.launches.size();
      check(e.timings().stage_ms.size() == launches, "one sample per actual launch");
      const auto total = std::accumulate(e.timings().stage_ms.begin(), e.timings().stage_ms.end(), 0.0);
      check(std::fabs(total - e.timings().execution_ms) < 0.01, "stage intervals sum to whole execution");
    }
    e.commit(); e.commit();
    w = std::move(expected_w);
    equal_bits(read(e, t.weights, 3), w, "commit swaps exactly once");
  }
  check(e.graphs().captures == (graphs ? 2u : 0u) &&
        e.graphs().replays == (graphs ? 4u : 0u) && e.graphs().updates == 0,
        "two fixed parity graphs with no per-step updates");
  e.run();
  check(e.timings().upload_ms == 0, "run without uploads clears prior upload timing");
  rejects<std::invalid_argument>([&] { e.upload(t.weights, std::span<const float>(static_cast<const float *>(nullptr), 3)); }, "null nonempty upload");
  e.commit();
  equal_bits(read(e, t.weights, 3), w, "invalid upload disarms commit");
  rejects<std::invalid_argument>([&] { e.upload(t.next, w); }, "upload cannot overwrite produced values");
  rejects<std::invalid_argument>([&] { e.download(t.weights, std::span<float>(static_cast<float *>(nullptr), 3)); }, "null nonempty download");
  rejects<std::invalid_argument>([&] { e.upload(t.plan.values.size(), w); }, "absent value upload");
  rejects<std::invalid_argument>([&] { e.download(t.plan.values.size(), w); }, "absent value download");
  auto moved = std::move(e);
  rejects<std::logic_error>([&] { e.run(); }, "moved-from executor");
  e.commit();
  equal_bits(read(moved, t.weights, 3), w, "moved executor keeps resident state");
  caller.preserved("moves and rejected calls");
}

void recovery(bool graphs) {
  Training t;
  CudaJitOptions options;
  options.graphs = graphs;
  ProgramExecutor e(t.plan, options, t.swaps());
  e.upload(t.weights, t.w->values());
  const auto first_upload = e.timings().upload_ms;
  e.upload(t.inputs, t.x->values());
  check(e.timings().upload_ms > first_upload, "multiple input uploads accumulate timing");
  // Fail a later direct launch or a later captured launch, after earlier work
  // was queued/captured. The old state stays valid and the stream is recovered.
  {
    ScopedDriverProbe probe;
    probe.fail_on(FaultPoint::Launch, 2);
    rejects<std::runtime_error>([&] { e.run(); }, "later launch failure");
    check(probe.counters().injected_failures == 1, "launch failure was injected");
  }
  e.commit();
  equal_bits(read(e, t.weights, 3), t.w->values(), "failed run leaves current state");
  rejects<std::logic_error>([&] { read(e, t.loss, 1); }, "failed run invalidates results");
  e.run();
  equal_bits(read(e, t.loss, 1), std::vector<float>{155}, "retry after launch failure");
  if (graphs) {
    ScopedDriverProbe probe;
    probe.fail_on(FaultPoint::Launch);
    rejects<std::runtime_error>([&] { e.run(); }, "graph replay launch failure");
    e.commit();
    equal_bits(read(e, t.weights, 3), t.w->values(), "failed graph replay disarms commit");
    e.run();
  }
  e.commit();
  equal_bits(read(e, t.weights, 3), std::vector<float>{-0.25f, 0.25f, 0.75f}, "retry can commit");
}

void batched_uploads(bool graphs) {
  Training t;
  CudaJitOptions options;
  options.graphs = graphs;
  ProgramExecutor e(t.plan, options, t.swaps());
  std::vector<ProgramUpload> batch{{t.weights, t.w->values()}, {t.inputs, t.x->values()}};
  ScopedDriverProbe probe;
  e.upload_inputs(batch, true);
  auto before = probe.counters();
  check(calls(before, DriverCall::HtoD) == 2 && calls(before, DriverCall::StreamSync) == 1,
        "batch uploads all inputs with one wait");
  e.run();
  equal_bits(read(e, t.loss, 1), std::vector<float>{155}, "batched upload loss");
  before = probe.counters();
  e.upload_inputs(batch, true);
  auto after = probe.counters();
  check(calls(after, DriverCall::HtoD) == calls(before, DriverCall::HtoD) &&
        calls(after, DriverCall::StreamSync) == calls(before, DriverCall::StreamSync),
        "unchanged inputs skip all transfers and waits after readback");
  e.commit();
  equal_bits(read(e, t.weights, 3), t.w->values(), "cached upload still disarms commit");
  std::vector<float> changed{7, 5, 6};
  batch[1].data = changed;
  before = probe.counters();
  e.upload_inputs(batch, true);
  after = probe.counters();
  check(calls(after, DriverCall::HtoD) - calls(before, DriverCall::HtoD) == 1 &&
        calls(after, DriverCall::StreamSync) - calls(before, DriverCall::StreamSync) == 1,
        "only changed input uploads");
  changed[0] = 99; // the upload owns its snapshot after returning
  e.run();
  equal_bits(read(e, t.loss, 1), std::vector<float>{194}, "batch snapshots caller storage");
  e.commit();
  before = probe.counters();
  batch[1].data = t.x->values();
  e.upload_inputs(batch, true);
  after = probe.counters();
  check(calls(after, DriverCall::HtoD) - calls(before, DriverCall::HtoD) == 2 &&
        calls(after, DriverCall::StreamSync) - calls(before, DriverCall::StreamSync) == 1,
        "state swap invalidates cached state upload in either graph parity");
  e.run();
  equal_bits(read(e, t.loss, 1), std::vector<float>{155}, "batch restores host checkpoint");
  before = probe.counters();
  auto invalid = batch;
  invalid.push_back(batch.front());
  rejects<std::invalid_argument>([&] { e.upload_inputs(invalid); }, "duplicate batch id");
  invalid.back() = {t.next, t.w->values()};
  rejects<std::invalid_argument>([&] { e.upload_inputs(invalid); }, "invalid later batch id");
  after = probe.counters();
  check(calls(after, DriverCall::HtoD) == calls(before, DriverCall::HtoD),
        "entire upload batch validates before transfers");
  e.commit();
  equal_bits(read(e, t.weights, 3), t.w->values(), "invalid batch disarms commit");
}

void upload_bit_snapshots() {
  auto x = tensor({2}, {0.0f, std::bit_cast<float>(uint32_t{0x7fc00001})});
  auto plan = plan_program({x}, code());
  const auto id = input_id(plan, x);
  ProgramExecutor e(plan, {});
  ProgramUpload input{id, x->values()};
  e.upload_inputs(std::span(&input, 1), true);
  ScopedDriverProbe probe;
  e.upload_inputs(std::span(&input, 1), true);
  check(calls(probe.counters(), DriverCall::HtoD) == 0, "identical NaN payload skips upload");
  x->values()[0] = -0.0f;
  e.upload_inputs(std::span(&input, 1), true);
  check(calls(probe.counters(), DriverCall::HtoD) == 1, "signed zero change uploads");
  x->values()[1] = std::bit_cast<float>(uint32_t{0x7fc00002});
  e.upload_inputs(std::span(&input, 1), true);
  check(calls(probe.counters(), DriverCall::HtoD) == 2, "NaN payload change uploads");
  const auto actual = read(e, id, 2);
  for (size_t i = 0; i < actual.size(); ++i)
    check(std::bit_cast<uint32_t>(actual[i]) == std::bit_cast<uint32_t>(x->values()[i]),
          "upload cache preserves exact bits");
}

void resident_upload_counts(bool graphs) {
  auto w = tensor({2}, {1, 2}), x = tensor({2}, {2, -1}), target = tensor({2}, {1, 0});
  auto residual = w * x - target;
  nn::Adam optimizer({w}, 0.125f, {0.5f, 0.5f}, 0.25f);
  CompileOptions options = Device::cuda(0);
  options.cuda.graphs = graphs;
  auto session = nn::compile_resident(optimizer, sum(residual * residual), options);
  ScopedDriverProbe probe;
  session();
  auto before = probe.counters();
  // x, target, two bias-correction scalars, and the runtime learning rate.
  check(calls(before, DriverCall::HtoD) == 5 && before.htod_bytes == 28 &&
        calls(before, DriverCall::StreamSync) == 2 &&
        calls(before, DriverCall::DtoH) == 1 && before.dtoh_bytes == 4,
        "Adam first step batches five inputs with one upload wait and one loss readback wait");
  session();
  auto after = probe.counters();
  check(calls(after, DriverCall::HtoD) - calls(before, DriverCall::HtoD) == 2 &&
        after.htod_bytes - before.htod_bytes == 8 &&
        calls(after, DriverCall::StreamSync) - calls(before, DriverCall::StreamSync) == 2,
        "Adam repeats only two changing correction scalars in one upload batch");
  x->values()[0] = 3;
  before = after;
  session();
  after = probe.counters();
  check(calls(after, DriverCall::HtoD) - calls(before, DriverCall::HtoD) == 3 &&
        after.htod_bytes - before.htod_bytes == 16 &&
        calls(after, DriverCall::StreamSync) - calls(before, DriverCall::StreamSync) == 2,
        "Adam detects a changed batch while skipping unchanged captured arrays");
  optimizer.lr = 0.0625f;
  before = after;
  session();
  after = probe.counters();
  check(calls(after, DriverCall::HtoD) - calls(before, DriverCall::HtoD) == 3 &&
        after.htod_bytes - before.htod_bytes == 12 &&
        calls(after, DriverCall::StreamSync) - calls(before, DriverCall::StreamSync) == 2 &&
        calls(after, DriverCall::DtoH) - calls(before, DriverCall::DtoH) == 1 &&
        after.dtoh_bytes - before.dtoh_bytes == 4,
        "Adam uploads a changed learning rate and two corrections with only loss readback");
  before = after;
  session();
  after = probe.counters();
  check(calls(after, DriverCall::HtoD) - calls(before, DriverCall::HtoD) == 2 &&
        after.htod_bytes - before.htod_bytes == 8 &&
        calls(after, DriverCall::StreamSync) - calls(before, DriverCall::StreamSync) == 2,
        "Adam caches the changed learning rate on the next step");
}

// A 512 KiB batch is above every platform's direct-copy limit, so a changed
// batch uploads from its pinned snapshot. Zeros outside three elements keep
// both losses exact in any reduction order.
void resident_large_batch(bool graphs) {
  constexpr size_t n = 131072;
  auto w = zeros({static_cast<int>(n)}), reference_w = zeros({static_cast<int>(n)});
  auto x = zeros({static_cast<int>(n)});
  for (size_t i = 0; i < n; ++i) w->values()[i] = reference_w->values()[i] = 1;
  x->values()[0] = 0.5f; x->values()[n / 2] = 0.25f; x->values()[n - 1] = 1;
  auto residual = w * x, reference_residual = reference_w * x;
  nn::SGD optimizer({w}, 0.125f), reference({reference_w}, 0.125f);
  CompileOptions options = Device::cuda(0);
  auto legacy = reference.compile(sum(reference_residual * reference_residual), options);
  options.cuda.graphs = graphs;
  auto session = nn::compile_resident(optimizer, sum(residual * residual), options);
  ScopedDriverProbe probe;
  // Returns the resident step's HtoD calls and bytes, excluding the reference.
  auto step = [&](const std::string &what) {
    const auto before = probe.counters();
    const float actual = session();
    const auto after = probe.counters();
    const float expected = legacy();
    equal_bits(std::span(&actual, 1), std::span(&expected, 1), what);
    return std::pair{calls(after, DriverCall::HtoD) - calls(before, DriverCall::HtoD),
                     after.htod_bytes - before.htod_bytes};
  };
  step("large batch first step loss");
  x->values()[n - 1] = 2;
  check(step("changed large batch loss") == std::pair<uint64_t, uint64_t>{1, n * sizeof(float)},
        "changed large batch uploads once");
  check(step("unchanged large batch loss") == std::pair<uint64_t, uint64_t>{0, 0},
        "unchanged large batch skips its upload");
  session.download_state();
  equal_bits(w->values(), reference_w->values(), "large batch parameter update");
}

void recycled_storage(bool graphs) {
  auto x = tensor({2, 2}, {1, -2, 3, -4});
  auto y = x;
  for (int i = 0; i < 8; ++i) y = y - mean(y, {1}, true) * tensor(0.5f) + tensor(0.25f);
  const auto plan = plan_program({y}, code());
  const auto input = input_id(plan, x), output = plan.results.front();
  const std::vector<std::pair<ValueId, ValueId>> swaps{{input, output}};
  const auto storage = cuda_detail::plan_program_storage(plan, swaps);
  check(storage.slot_bytes.size() < plan.values.size(), "chain reuses intermediate device slots");
  auto reference = Kernel::compile(y, Device::cuda(0));
  CudaJitOptions options;
  options.graphs = graphs;
  ScopedDriverProbe probe;
  ProgramExecutor e(plan, options, swaps);
  check(calls(probe.counters(), DriverCall::Allocate) == storage.slot_bytes.size(),
        "device allocation count follows live slots rather than total values");
  for (int step = 0; step < 4; ++step) {
    x->values()[0] = static_cast<float>(step);
    const auto expected = reference.run();
    e.upload(input, x->values());
    e.run();
    equal_bits(read(e, output, 4), expected, "recycled intermediates preserve results");
    for (ValueId id = 0; id < plan.values.size(); ++id)
      if (!storage.readable[id])
        rejects<std::logic_error>([&] { read(e, id, checked_numel(plan.values[id].shape)); },
                                  "overwritten intermediate cannot be read");
    e.commit();
    equal_bits(read(e, input, 4), expected, "recycled intermediates preserve state swaps");
  }
  check(e.graphs().captures == (graphs ? 2u : 0u), "reused slots preserve fixed graph parities");
}

void scheduled_reductions(bool graphs) {
  auto x = zeros({33, 65}), p = zeros({65}), large = zeros({262144});
  for (size_t i = 0; i < x->values().size(); ++i)
    x->values()[i] = 0.125f + static_cast<float>(i % 19) / 32.0f;
  for (size_t i = 0; i < p->values().size(); ++i)
    p->values()[i] = 0.25f + static_cast<float>(i % 7) / 16.0f;
  for (size_t i = 0; i < large->values().size(); ++i)
    large->values()[i] = static_cast<float>(i % 8) / 8.0f;
  auto denominator = sqrt(mean(x, {1}, true) + tensor(0.25f));
  auto output = p * (x / denominator);
  auto loss = mean(output * output);
  auto gradient = gradients(loss, {p}).front();
  std::vector<std::shared_ptr<Tensor>> roots{
      output, loss, gradient, log(sum(x, {1}, true)),
      max(x, {1}) + tensor(0.125f), sum(large) + tensor(0.25f)};
  // The program and each root's own kernel may fold a sum as different trees.
  // x and large hold multiples of 1/32 and 1/8 that add without rounding, so
  // only the loss and the gradient depend on the order: the loss adds 33 * 65
  // positive squares and each gradient element 33 positive products, and two
  // orders of n positive terms round within 2 n u of the sum apart, u = 2^-24.
  // 8 u cover the scaling that follows a moved sum.
  const double unit = 0x1p-24;
  const double moved[] = {0, (2 * 33 * 65 + 8) * unit, (2 * 33 + 8) * unit, 0, 0, 0};
  std::vector<Kernel> reference;
  for (const auto &root : roots)
    reference.push_back(Kernel::compile(root, Device::cuda()));
  auto plan = plan_program(roots, code());
  size_t trees = 0, split = 0;
  for (const auto &stage : plan.stages)
    for (const auto &launch : stage.kernel.launches) {
      trees += groups_steps(launch.schedule);
      split += cuda_tree(launch.schedule).value_or(CudaTree{}).blocks > 1;
    }
  check(trees > 0, "scheduled program selects CUDA tree reductions");
  check(split == 1, "scheduled program selects split full reduction");
  CudaJitOptions options;
  options.graphs = graphs;
  options.stage_timing = !graphs;
  ProgramExecutor program(plan, options);
  std::vector<std::vector<float>> previous;
  for (int iteration = 0; iteration < 3; ++iteration) {
    for (ValueId id = 0; id < plan.values.size(); ++id) {
      const auto &input = plan.values[id].input;
      if (input)
        program.upload(id, input->values());
    }
    program.run();
    std::vector<std::vector<float>> actual;
    for (size_t i = 0; i < roots.size(); ++i) {
      actual.push_back(read(program, plan.results[i], roots[i]->numel()));
      const auto expected = reference[i].run();
      check(actual.back().size() == expected.size(), "scheduled program result size");
      for (size_t element = 0; element < expected.size(); ++element)
        check(std::fabs(double(actual.back()[element]) - expected[element]) <=
                  moved[i] * std::fabs(double(expected[element])),
              "scheduled program root " + std::to_string(i) + " matches its own kernel");
      if (iteration)
        equal_bits(actual.back(), previous[i], "scheduled program repeat is deterministic");
    }
    previous = std::move(actual);
  }
  if (graphs)
    check(program.graphs().captures == 1 && program.graphs().replays == 3,
          "scheduled trees replay in a captured program");
  else {
    size_t launches = 0;
    for (const auto &stage : plan.stages) launches += stage.kernel.launches.size();
    check(program.timings().stage_ms.size() == launches,
          "scheduled direct program times every launch");
  }
}

void rejected_and_empty() {
  Training t;
  ScopedDriverProbe probe;
  CudaJitOptions bad;
  bad.tune.enabled = true;
  rejects<std::invalid_argument>([&] { ProgramExecutor e(t.plan, bad); }, "program tuning rejected");
  bad = {}; bad.reuse_device_buffers = false;
  rejects<std::invalid_argument>([&] { ProgramExecutor e(t.plan, bad); }, "nonpersistent storage rejected");
  bad = {}; bad.stage_timing = bad.graphs = true;
  rejects<std::invalid_argument>([&] { ProgramExecutor e(t.plan, bad); }, "graph stage timing rejected");
  rejects<std::invalid_argument>([&] { ProgramExecutor e(t.plan, {}, {{t.weights, t.weights}}); }, "self swap");
  rejects<std::invalid_argument>([&] { ProgramExecutor e(t.plan, {}, {{t.weights, t.loss}}); }, "swap shape mismatch");
  rejects<std::invalid_argument>([&] { ProgramExecutor e(t.plan, {}, {{t.weights, t.next}, {t.weights, t.next}}); }, "duplicate swap");
  for (auto kind : {DriverCall::Compile, DriverCall::ContextCreate, DriverCall::Allocate})
    check(calls(probe.counters(), kind) == 0, "invalid construction precedes resources");
  {
    auto empty = tensor({0}, {});
    auto plan = plan_program({empty, sum(empty), empty}, code());
    const auto input = input_id(plan, empty);
    ProgramExecutor e(plan, {});
    rejects<std::logic_error>([&] { e.run(); }, "empty external still needs explicit upload");
    e.upload(input, {}); e.run();
    e.download(plan.results[0], {});
    equal_bits(read(e, plan.results[1], 1), std::vector<float>{0}, "empty sum");
    e.download(plan.results[2], {});
  }
  {
    CudaJitOptions graphs; graphs.graphs = true;
    ProgramExecutor empty(ProgramPlan{}, graphs);
    empty.run(); empty.commit();
    check(empty.graphs().captures == 0 && empty.graphs().replays == 0 &&
          empty.timings().execution_ms == 0, "empty program does not capture or launch");
  }
}

void allocation_and_execution_failure() {
  Training t;
  {
    ScopedDriverProbe probe;
    probe.fail_on(FaultPoint::Allocation);
    rejects<std::runtime_error>([&] { ProgramExecutor e(t.plan, {}); }, "constructor allocation failure");
    check(probe.counters().injected_failures == 1, "allocation fault reached");
  }
  auto context = CudaContext::create();
  CudaJitOptions options; options.context = context;
  ProgramExecutor e(t.plan, options, t.swaps());
  e.upload(t.weights, t.w->values()); e.upload(t.inputs, t.x->values());
  {
    ScopedDriverProbe probe;
    probe.fail_on(FaultPoint::ExecutionSync);
    rejects<std::runtime_error>([&] { e.run(); }, "execution completion failure");
    check(probe.counters().injected_failures == 1, "completion fault reached");
  }
  e.commit();
  const ProgramUpload unchanged{t.inputs, t.x->values()};
  rejects<std::runtime_error>([&] { e.upload_inputs(std::span(&unchanged, 1), true); },
                              "cached uploads still reject poisoned context");
  rejects<std::runtime_error>([&] { e.run(); }, "fatal completion failure poisons context");
}

std::vector<std::vector<float>> snapshot(const nn::detail::TrainingRecipe &recipe) {
  std::vector<std::vector<float>> result;
  for (const auto &assignment : recipe.updates)
    result.emplace_back(assignment.target->values().begin(), assignment.target->values().end());
  for (const auto &input : recipe.step_inputs)
    result.emplace_back(input->values().begin(), input->values().end());
  return result;
}
void compare_state(const std::vector<std::vector<float>> &a,
                   const std::vector<std::vector<float>> &b,
                   const std::string &what, bool exact) {
  check(a.size() == b.size(), what + " arrays");
  for (size_t i = 0; i < a.size(); ++i) {
    if (exact) equal_bits(a[i], b[i], what);
    else {
      check(a[i].size() == b[i].size(), what + " shape");
      for (size_t j = 0; j < a[i].size(); ++j)
        check(std::fabs(a[i][j] - b[i][j]) <= 2e-6f * std::max(1.0f, std::fabs(b[i][j])),
              what + " value");
    }
  }
}
void adam_transaction(bool graphs) {
  CallerContext caller;
  auto w = tensor({2}, {1, 2}), reference_w = tensor({2}, {1, 2});
  auto x = tensor({2}, {2, -1}), target = tensor({2}, {1, 0});
  auto residual = w * x - target, reference_residual = reference_w * x - target;
  auto loss = sum(residual * residual), reference_loss = sum(reference_residual * reference_residual);
  nn::Adam optimizer({w}, 0.125f, {0.5f, 0.5f}, 0.25f);
  nn::Adam reference({reference_w}, 0.125f, {0.5f, 0.5f}, 0.25f);
  const auto recipe = nn::detail::prepare_recipe(optimizer, loss, false);
  const auto reference_recipe = nn::detail::prepare_recipe(reference, reference_loss, false);
  CompileOptions options = Device::cuda(0);
  options.cuda.context = CudaContext::create();
  auto legacy = reference.compile(reference_loss, options);
  options.cuda.graphs = graphs;
  auto session = nn::compile_resident(optimizer, loss, options);
  check(session.info().stages > 2, "Adam transaction has several stages");
  auto compare_loss = [&] {
    const float actual = session(), expected = legacy();
    check(std::fabs(actual - expected) <= 2e-6f * std::max(1.0f, std::fabs(expected)),
          "resident Adam loss matches legacy");
    check(session.cuda_timings().upload_ms > 0, "resident diagnostics include input uploads");
    session.download_state();
    compare_state(snapshot(recipe), snapshot(reference_recipe), "resident Adam complete state", false);
  };
  compare_loss();
  check(optimizer.steps() == 1, "Adam checkpoint step count");
  const auto checkpoint = snapshot(recipe);
  {
    ScopedDriverProbe probe;
    // Direct mode has already queued earlier updates. Graph mode is capturing
    // parity one for the first time. Both failures occur after Adam prepare.
    probe.fail_on(FaultPoint::Launch, session.info().stages - 1);
    rejects<std::runtime_error>([&] { session(); }, "late Adam program launch failure");
    check(probe.counters().injected_failures == 1, "late Adam launch fault reached");
  }
  check(optimizer.steps() == 1, "failed Adam launch rolls back step count");
  session.download_state();
  compare_state(snapshot(recipe), checkpoint, "failed Adam launch preserves parameter/moments/corrections", true);
  compare_loss();
  check(optimizer.steps() == 2 && reference.steps() == 2, "retry commits exactly the second Adam step");
  const auto second_checkpoint = snapshot(recipe);
  {
    ScopedDriverProbe probe;
    // No DtoH fault hook exists. Completion failure prevents the scalar loss
    // readback and commit, and explicitly exercises prepare/rollback once more.
    probe.fail_on(FaultPoint::ExecutionSync);
    rejects<std::runtime_error>([&] { session(); }, "Adam completion failure before loss readback");
    check(probe.counters().injected_failures == 1, "Adam completion fault reached");
  }
  check(optimizer.steps() == 2, "failed Adam completion does not advance count");
  compare_state(snapshot(recipe), second_checkpoint, "completion failure preserves host checkpoint", true);
  rejects<std::runtime_error>([&] { session.download_state(); }, "poisoned Adam context prevents readback");
  caller.preserved("Adam transaction recovery");
}

// #51: a jit() call that fails at any point changes no output and no
// write_back tensor, and a resident one keeps the state it had. The faults
// hit a launch after earlier work was queued and the download.
void function_write_back(bool graphs) {
  for (bool resident : {false, true}) {
    const std::string mode = std::string(resident ? "resident" : "host") +
                             (graphs ? " graphs" : " direct");
    auto w = tensor({3}, {1, 2, 3}), x = tensor({3}, {4, 5, 6});
    FunctionOptions options = Device::cuda(0);
    options.compile.cuda.graphs = graphs;
    options.write_back = {w};
    options.resident = resident;
    auto step = jit([&](const TensorList &) -> TensorList {
      auto y = w + x;
      return {sum(y * y), w - tensor(0.25f) * y};
    }, options);
    std::vector<float> state{1, 2, 3};
    // The loss and the new state, from state, in the program's order.
    auto reference = [&] {
      float loss = 0;
      std::vector<float> next(3);
      for (size_t i = 0; i < 3; ++i) {
        volatile float y = state[i] + x->values()[i];
        volatile float square = y * y;
        loss += square;
        volatile float update = 0.25f * y;
        next[i] = state[i] - update;
      }
      return std::pair{loss, next};
    };
    // The host tensor holds the state, or for a resident function the last
    // download.
    auto host = [&] {
      if (resident) step.download_state();
      return std::vector<float>(w->values().begin(), w->values().end());
    };
    auto loss = zeros({});
    auto succeeds = [&](const std::string &what) {
      auto [expected, next] = reference();
      step.call_into({}, {loss});
      equal_bits(loss->values(), std::vector<float>{expected}, mode + " " + what + " loss");
      state = next;
      equal_bits(host(), state, mode + " " + what + " state");
    };
    auto fails = [&](FaultPoint point, size_t occurrence, const std::string &what) {
      const auto before = host();
      loss->values()[0] = -7;
      {
        ScopedDriverProbe probe;
        probe.fail_on(point, occurrence);
        rejects<std::runtime_error>([&] { step.call_into({}, {loss}); }, mode + " " + what);
        check(probe.counters().injected_failures == 1, mode + " " + what + " injected");
      }
      equal_bits(loss->values(), std::vector<float>{-7}, mode + " " + what + " writes no output");
      equal_bits(host(), before, mode + " " + what + " keeps the state");
    };
    succeeds("first call");
    fails(FaultPoint::Launch, graphs ? 1 : 2, "launch failure");
    succeeds("retry after a launch failure");
    // The host call downloads the loss, then w: failing the second copy must
    // not leave the first written.
    fails(FaultPoint::ProgramDownload, resident ? 1 : 2, "download failure");
    x->values()[1] = -2;
    succeeds("retry after a download failure");
  }
}

void context_owned_host_cleanup() {
  CallerContext caller;
  ScopedDriverProbe probe;
  void *host = nullptr;
  std::weak_ptr<cuda_detail::ContextState> lifetime;
  {
    auto context = CudaContext::create();
    auto state = cuda_detail::ProgramAccess::state(context);
    lifetime = state;
    {
      cuda_detail::ContextOperation op(state);
      cuda_detail::check(cuMemAllocHost(&host, 64), "cuMemAllocHost test", &op.state());
      // Simulate staging abandoned after an uncertain drain. The CUDA context
      // owns this allocation; its documented destruction reclaims it. Never
      // query or explicitly free its address after that destruction.
      op.finish();
    }
    Training t;
    CudaJitOptions options; options.context = context;
    {
      auto module = cuda_detail::ProgramAccess::compile_stage(t.plan.stages.front().kernel, options);
      // Exercise the private release primitive without fabricating pending GPU
      // work. A real failed shared-stream drain invokes this for every module.
      cuda_detail::ProgramAccess::abandon(module);
      cuda_detail::ProgramAccess::abandon(module);
    }
    check(calls(probe.counters(), DriverCall::ModuleUnload) == 0,
          "abandoned stage module is not unloaded before context destruction");
  }
  check(lifetime.expired(), "abandoned staging does not retain context");
  check(calls(probe.counters(), DriverCall::ContextDestroy) == 1,
        "owning context destroyed once to reclaim abandoned staging");
  caller.preserved("context-owned staging cleanup");
}
}

int main(int argc, char **argv) {
  try {
    bool required = false;
    for (int i = 1; i < argc; ++i) {
      if (std::string(argv[i]) == "--require") required = true;
      else throw std::runtime_error("unknown argument");
    }
    const auto availability = CudaJitKernel::availability();
    if (!availability.available) {
      std::cerr << availability.reason << '\n'; return required ? 1 : 77;
    }
    resident(false); resident(true);
    recovery(false); recovery(true);
    batched_uploads(false); batched_uploads(true);
    upload_bit_snapshots();
    resident_upload_counts(false); resident_upload_counts(true);
    resident_large_batch(false); resident_large_batch(true);
    recycled_storage(false); recycled_storage(true);
    scheduled_reductions(false); scheduled_reductions(true);
    rejected_and_empty();
    allocation_and_execution_failure();
    adam_transaction(false); adam_transaction(true);
    function_write_back(false); function_write_back(true);
    context_owned_host_cleanup();
    std::cout << "CUDA program: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "CUDA program failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
