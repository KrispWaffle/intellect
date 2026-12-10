#include "backends/cuda/program.hpp"
#include "backends/cuda/program_internal.hpp"
#include "runtime/program_storage.hpp"
#include "backends/cuda/runtime_test.hpp"
#include "frontend/autograd.hpp"
#include "frontend/resident_training.hpp"
#include "support/check.hpp"
#include "support/equal_bits.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>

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
void upload(ProgramExecutor &e, ValueId id, std::span<const float> data) {
  const ProgramUpload one{id, std::as_bytes(data)};
  e.upload_inputs(std::span(&one, 1));
}
void download(const ProgramExecutor &e, ValueId id, std::span<float> data) {
  const program_detail::ProgramDownload one{id, data};
  e.download(std::span(&one, 1));
}
std::vector<float> read(const ProgramExecutor &e, ValueId id, size_t n) {
  std::vector<float> out(n); download(e, id, out); return out;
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
  check(t.plan.stages.size() > 1 && calls(probe.counters(), DriverCall::Compile) == 1 &&
        calls(probe.counters(), DriverCall::ModuleLoad) == 1,
        "every stage compiles into one module");
  check(calls(probe.counters(), DriverCall::HtoD) == 0, "constructor uploads nothing");
  rejects<std::logic_error>([&] { e.run(); }, "uninitialized program inputs");
  rejects<std::logic_error>([&] { read(e, t.weights, 3); }, "uninitialized external download");
  e.commit();
  upload(e, t.weights, t.w->values());
  rejects<std::logic_error>([&] { e.run(); }, "every external input must be uploaded");
  std::vector<float> w{1, 2, 3}, x{4, 5, 6};
  for (int step = 0; step != 4; ++step) {
    x[0] = 4.0f + step;
    upload(e, t.inputs, x);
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
    check(calls(after, DriverCall::EventSync) - calls(before, DriverCall::EventSync) == (graphs ? 0u : 1u),
          graphs ? "untimed graph run is asynchronous without event waits"
                 : "timed direct run uses one execution synchronization");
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
  rejects<std::invalid_argument>([&] { upload(e, t.weights, std::span<const float>(static_cast<const float *>(nullptr), 3)); }, "null nonempty upload");
  e.commit();
  equal_bits(read(e, t.weights, 3), w, "invalid upload disarms commit");
  rejects<std::invalid_argument>([&] { upload(e, t.next, w); }, "upload cannot overwrite produced values");
  rejects<std::invalid_argument>([&] { download(e, t.weights, std::span<float>(static_cast<float *>(nullptr), 3)); }, "null nonempty download");
  rejects<std::invalid_argument>([&] { upload(e, t.plan.values.size(), w); }, "absent value upload");
  rejects<std::invalid_argument>([&] { download(e, t.plan.values.size(), w); }, "absent value download");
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
  upload(e, t.weights, t.w->values());
  const auto first_upload = e.timings().upload_ms;
  upload(e, t.inputs, t.x->values());
  check(e.timings().upload_ms > first_upload, "multiple input uploads accumulate timing");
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
  std::vector<ProgramUpload> batch{{t.weights, t.w->bytes()}, {t.inputs, t.x->bytes()}};
  ScopedDriverProbe probe;
  e.upload_inputs(batch, true);
  auto before = probe.counters();
  check(calls(before, DriverCall::HtoD) == 2 && calls(before, DriverCall::StreamSync) == 0,
        "small pinned batch uploads without a stream wait");
  e.run();
  equal_bits(read(e, t.loss, 1), std::vector<float>{155}, "batched upload loss");
  before = probe.counters();
  e.upload_inputs(batch, true);
  auto after = probe.counters();
  check(calls(after, DriverCall::HtoD) == calls(before, DriverCall::HtoD) &&
        calls(after, DriverCall::StreamSync) == calls(before, DriverCall::StreamSync),
        "unchanged inputs skip all transfers and waits after readback");
  e.commit();
  equal_bits(read(e, t.weights, 3), std::as_const(*t.w).values(), "cached upload still disarms commit");
  std::vector<float> changed{7, 5, 6};
  batch[1].data = std::as_bytes(std::span(changed));
  before = probe.counters();
  e.upload_inputs(batch, true);
  after = probe.counters();
  check(calls(after, DriverCall::HtoD) - calls(before, DriverCall::HtoD) == 1 &&
        calls(after, DriverCall::StreamSync) - calls(before, DriverCall::StreamSync) == 0,
        "only changed input uploads through pinned staging");
  changed[0] = 99;
  e.run();
  equal_bits(read(e, t.loss, 1), std::vector<float>{194}, "an upload copies caller storage before it returns");
  e.commit();
  before = probe.counters();
  batch[1].data = t.x->bytes();
  e.upload_inputs(batch, true);
  after = probe.counters();
  check(calls(after, DriverCall::HtoD) - calls(before, DriverCall::HtoD) == 2 &&
        calls(after, DriverCall::StreamSync) - calls(before, DriverCall::StreamSync) == 0,
        "state swap invalidates cached state upload in either graph parity");
  e.run();
  equal_bits(read(e, t.loss, 1), std::vector<float>{155}, "batch restores host checkpoint");
  before = probe.counters();
  auto invalid = batch;
  invalid.push_back(batch.front());
  rejects<std::invalid_argument>([&] { e.upload_inputs(invalid); }, "duplicate batch id");
  invalid.back() = {t.next, t.w->bytes()};
  rejects<std::invalid_argument>([&] { e.upload_inputs(invalid); }, "invalid later batch id");
  after = probe.counters();
  check(calls(after, DriverCall::HtoD) == calls(before, DriverCall::HtoD),
        "entire upload batch validates before transfers");
  e.commit();
  equal_bits(read(e, t.weights, 3), std::as_const(*t.w).values(), "invalid batch disarms commit");
}

void upload_versions() {
  auto x = tensor({2}, {0.0f, std::bit_cast<float>(uint32_t{0x7fc00001})});
  auto plan = plan_program({x}, code());
  const auto id = input_id(plan, x);
  ProgramExecutor e(plan, {});
  ProgramUpload input{id, x->bytes()};
  e.upload_inputs(std::span(&input, 1), true);
  ScopedDriverProbe probe;
  e.upload_inputs(std::span(&input, 1), true);
  check(calls(probe.counters(), DriverCall::HtoD) == 0, "an unchanged captured tensor skips its upload");
  x->values()[0] = -0.0f;
  e.upload_inputs(std::span(&input, 1), true);
  check(calls(probe.counters(), DriverCall::HtoD) == 1, "values() uploads a signed zero change");
  x->values()[1] = std::bit_cast<float>(uint32_t{0x7fc00002});
  e.upload_inputs(std::span(&input, 1), true);
  check(calls(probe.counters(), DriverCall::HtoD) == 2, "values() uploads a NaN payload change");
  const auto actual = read(e, id, 2);
  for (size_t i = 0; i < actual.size(); ++i)
    check(std::bit_cast<uint32_t>(actual[i]) == std::bit_cast<uint32_t>(x->values()[i]),
          "upload cache preserves exact bits");
  const std::span<float> kept = x->values();
  e.upload_inputs(std::span(&input, 1), true);
  const auto uploads = calls(probe.counters(), DriverCall::HtoD);
  kept[0] = 1.0f;
  e.upload_inputs(std::span(&input, 1), true);
  check(calls(probe.counters(), DriverCall::HtoD) == uploads && read(e, id, 2)[0] != 1.0f,
        "a write through a span kept from values() leaves the version, so no upload");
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
  check(calls(before, DriverCall::HtoD) == 5 && before.htod_bytes == 28 &&
        calls(before, DriverCall::StreamSync) == 1 &&
        calls(before, DriverCall::DtoH) == 1 && before.dtoh_bytes == 4,
        "Adam first step stages five small inputs with one loss readback wait");
  session();
  auto after = probe.counters();
  check(calls(after, DriverCall::HtoD) - calls(before, DriverCall::HtoD) == 2 &&
        after.htod_bytes - before.htod_bytes == 8 &&
        calls(after, DriverCall::StreamSync) - calls(before, DriverCall::StreamSync) == 1,
        "Adam repeats only two changing correction scalars in pinned staging");
  x->values()[0] = 3;
  before = after;
  session();
  after = probe.counters();
  check(calls(after, DriverCall::HtoD) - calls(before, DriverCall::HtoD) == 3 &&
        after.htod_bytes - before.htod_bytes == 16 &&
        calls(after, DriverCall::StreamSync) - calls(before, DriverCall::StreamSync) == 1,
        "Adam detects a changed batch while skipping unchanged captured arrays");
  optimizer.lr = 0.0625f;
  before = after;
  session();
  after = probe.counters();
  check(calls(after, DriverCall::HtoD) - calls(before, DriverCall::HtoD) == 3 &&
        after.htod_bytes - before.htod_bytes == 12 &&
        calls(after, DriverCall::StreamSync) - calls(before, DriverCall::StreamSync) == 1 &&
        calls(after, DriverCall::DtoH) - calls(before, DriverCall::DtoH) == 1 &&
        after.dtoh_bytes - before.dtoh_bytes == 4,
        "Adam uploads a changed learning rate and two corrections with only loss readback");
  before = after;
  session();
  after = probe.counters();
  check(calls(after, DriverCall::HtoD) - calls(before, DriverCall::HtoD) == 2 &&
        after.htod_bytes - before.htod_bytes == 8 &&
        calls(after, DriverCall::StreamSync) - calls(before, DriverCall::StreamSync) == 1,
        "Adam caches the changed learning rate on the next step");
}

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
  const auto storage = program_detail::plan_program_storage(plan, swaps);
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
    upload(e, input, x->values());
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
        upload(program, id, input->values());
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
  bad.reuse_device_buffers = false;
  rejects<std::invalid_argument>([&] { ProgramExecutor e(t.plan, bad); }, "nonpersistent storage rejected");
  bad = {}; bad.stage_timing = true; bad.graphs = true;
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
    upload(e, input, {}); e.run();
    download(e, plan.results[0], {});
    equal_bits(read(e, plan.results[1], 1), std::vector<float>{0}, "empty sum");
    download(e, plan.results[2], {});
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
  upload(e, t.weights, t.w->values()); upload(e, t.inputs, t.x->values());
  {
    ScopedDriverProbe probe;
    probe.fail_on(FaultPoint::ExecutionSync);
    rejects<std::runtime_error>([&] { e.run(); e.sync(); }, "execution completion failure");
    check(probe.counters().injected_failures == 1, "completion fault reached");
  }
  e.commit();
  const ProgramUpload unchanged{t.inputs, t.x->bytes()};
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
    probe.fail_on(FaultPoint::ExecutionSync);
    rejects<std::runtime_error>([&] { session(); }, "Adam completion failure before loss readback");
    check(probe.counters().injected_failures == 1, "Adam completion fault reached");
  }
  check(optimizer.steps() == 2, "failed Adam completion does not advance count");
  compare_state(snapshot(recipe), second_checkpoint, "completion failure preserves host checkpoint", true);
  rejects<std::runtime_error>([&] { session.download_state(); }, "poisoned Adam context prevents readback");
  caller.preserved("Adam transaction recovery");
}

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
    fails(FaultPoint::ProgramDownload, resident ? 1 : 2, "download failure");
    x->values()[1] = -2;
    succeeds("retry after a download failure");
  }
}

void undrained_copies() {
  auto w = tensor({3}, {1, 2, 3});
  auto a = plan_program({w + tensor({3}, {4, 5, 6})}, code());
  auto b = plan_program({sum(w * tensor({3}, {7, 8, 9}))}, code());
  auto copies = std::make_shared<cuda_detail::CapturedCopies>(CudaContext::create());
  const ValueId wa = input_id(a, w), wb = input_id(b, w);
  CudaJitOptions elsewhere;
  elsewhere.device = 1;
  rejects<std::invalid_argument>([&] { ProgramExecutor e(a, elsewhere, {}, copies, std::span(&wa, 1)); },
                                 "captured copies on another device");
  auto first = std::make_unique<ProgramExecutor>(a, CudaJitOptions{}, std::vector<std::pair<ValueId, ValueId>>{},
                                                 copies, std::span(&wa, 1));
  std::unique_ptr<ProgramExecutor> second;
  uint64_t owned = 0;
  {
    ScopedDriverProbe probe;
    second = std::make_unique<ProgramExecutor>(b, CudaJitOptions{}, std::vector<std::pair<ValueId, ValueId>>{},
                                               copies, std::span(&wb, 1));
    owned = calls(probe.counters(), DriverCall::Allocate);
  }
  {
    ScopedDriverProbe probe;
    probe.fail_on(FaultPoint::Drain);
    first.reset();
    check(probe.counters().injected_failures == 1 && calls(probe.counters(), DriverCall::ModuleUnload) == 0,
          "a program that cannot drain unloads nothing");
  }
  {
    ScopedDriverProbe probe;
    second.reset();
    check(calls(probe.counters(), DriverCall::ModuleUnload) == 1 &&
          calls(probe.counters(), DriverCall::Free) == owned,
          "the last program sharing a copy an undrained program read frees only its own memory");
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
      auto program = cuda_detail::ProgramAccess::compile_program({t.plan.stages.front().kernel}, options);
      check(program.module != nullptr, "a stage with launches loads a module");
    }
    check(calls(probe.counters(), DriverCall::ModuleUnload) == 0,
          "stages leave the module their caller owns to the context's destruction");
  }
  check(lifetime.expired(), "abandoned staging does not retain context");
  check(calls(probe.counters(), DriverCall::ContextDestroy) == 1,
        "owning context destroyed once to reclaim abandoned staging");
  caller.preserved("context-owned staging cleanup");
}

void hand_written_stages() {
  const CudaOp op{R"(
__constant__ float offsets[12000];
__device__ void shift(const float *x, float *out) {
  const unsigned i = threadIdx.x;
  if (i < 4) out[i] = __fadd_rn(x[i], offsets[i]);
})", "shift", 1, 4};
  auto x = tensor({4}, {1, 2, 3, 4}), y = tensor({4}, {10, 20, 30, 40});
  auto plan = plan_program({cuda_op(op, {x}, {4}) * cuda_op(op, {y}, {4})}, code());
  ScopedDriverProbe probe;
  ProgramExecutor e(plan, {});
  check(calls(probe.counters(), DriverCall::ModuleLoad) == 3,
        "each hand-written stage keeps its own module, beside one for the rest");
  upload(e, input_id(plan, x), x->values());
  upload(e, input_id(plan, y), y->values());
  e.run();
  equal_bits(read(e, plan.results[0], 4), std::vector<float>{10, 40, 90, 160},
             "two stages of one operation with 48 KB of constants each");
}

void narrow_stages() {
  auto h = tensor({4}, StorageType::BF16, {0x3F80, 0x4000, 0xBF80, 0x4040});
  auto plan = plan_program({sum(h), h * tensor(2.0f)}, code());
  size_t readers = 0;
  for (const auto &stage : plan.stages)
    readers += stage.kernel.source.find("float intellect_bf16(") != std::string::npos;
  check(readers >= 2, "two stages define the bf16 reader");
  ProgramExecutor e(plan, {});
  const ProgramUpload one{input_id(plan, h), h->bytes()};
  e.upload_inputs(std::span(&one, 1));
  e.run();
  equal_bits(read(e, plan.results[0], 1), std::vector<float>{5}, "sum of a bf16 input");
  equal_bits(read(e, plan.results[1], 4), std::vector<float>{2, 4, -2, 6}, "doubled bf16 input");
}

void async_run_and_pinned_staging() {
  CallerContext caller;
  {
    Training t;
    ProgramExecutor e(t.plan, {}, t.swaps());
    {
      ScopedDriverProbe probe;
      upload(e, t.weights, t.w->values());
      upload(e, t.inputs, t.x->values());
      check(calls(probe.counters(), DriverCall::StreamSync) == 0,
            "small pinned uploads need zero stream syncs");
      e.run();
      e.commit();
      e.run();
      e.commit();
      check(calls(probe.counters(), DriverCall::EventSync) == 0 &&
                calls(probe.counters(), DriverCall::StreamSync) == 0,
            "back-to-back untimed program runs execute asynchronously");
      check(e.graphs().captures == 2 && e.graphs().replays == 2,
            "default multi-stage resident program captures both parities");
      const auto got_w = read(e, t.weights, 3);
      const auto got_loss = read(e, t.loss, 1);
      check(calls(probe.counters(), DriverCall::StreamSync) == 1,
            "first small download drains the stream once; second reads synchronously");
      std::vector<float> w{1, 2, 3}, x{4, 5, 6};
      float loss = 0;
      for (int step = 0; step < 2; ++step) {
        loss = 0;
        for (size_t i = 0; i < w.size(); ++i) {
          volatile float y = w[i] + x[i];
          volatile float sq = y * y;
          loss += sq;
          volatile float upd = 0.25f * y;
          w[i] = w[i] - upd;
        }
      }
      equal_bits(got_w, w, "two back-to-back async steps match reference weights");
      equal_bits(got_loss, std::vector<float>{loss}, "two back-to-back async steps match reference loss");
    }

    {
      ScopedDriverProbe probe;
      e.run();
      check(calls(probe.counters(), DriverCall::StreamSync) == 0, "untimed run stays async");
      e.sync();
      check(calls(probe.counters(), DriverCall::StreamSync) == 1, "sync() drains the stream");
    }
    {
      ScopedDriverProbe probe;
      e.run();
      probe.fail_on(FaultPoint::ExecutionSync);
      rejects<std::runtime_error>([&] { e.sync(); }, "sync() surfaces ExecutionSync fault");
    }
    ProgramExecutor e2(t.plan, {}, t.swaps());
    upload(e2, t.weights, t.w->values());
    upload(e2, t.inputs, t.x->values());
    {
      ScopedDriverProbe probe;
      e2.run();
      probe.fail_on(FaultPoint::ExecutionSync);
      std::vector<float> loss(1);
      rejects<std::runtime_error>([&] { download(e2, t.loss, loss); },
                                  "untimed download() surfaces ExecutionSync fault");
    }
  }

  {
    auto w = tensor({4}, {1.0f, 2.0f, 3.0f, 4.0f});
    auto a_plan = plan_program({sum(w * tensor(2.0f)), w + tensor(1.0f)}, code());
    auto b_plan = plan_program({sum(w * tensor(3.0f)), w * tensor(4.0f)}, code());
    auto copies = std::make_shared<cuda_detail::CapturedCopies>(CudaContext::create());
    const ValueId wa = input_id(a_plan, w), wb = input_id(b_plan, w);
    ProgramExecutor ea(a_plan, {}, {}, copies, std::span(&wa, 1));
    ProgramExecutor eb(b_plan, {}, {}, copies, std::span(&wb, 1));
    const ProgramUpload ua{wa, w->bytes()}, ub{wb, w->bytes()};
    ea.upload_inputs(std::span(&ua, 1), true);
    ea.run();
    eb.upload_inputs(std::span(&ub, 1), true);
    eb.run();
    equal_bits(read(eb, b_plan.results[0], 1), std::vector<float>{30.0f},
               "second stream reads shared copy uploaded asynchronously on first stream");
    w->values()[0] = 10.0f;
    ea.upload_inputs(std::span(&ua, 1), true);
    ea.run();
    eb.upload_inputs(std::span(&ub, 1), true);
    eb.run();
    equal_bits(read(eb, b_plan.results[0], 1), std::vector<float>{57.0f},
               "second stream waits for updated async shared copy upload");
    equal_bits(read(ea, a_plan.results[0], 1), std::vector<float>{38.0f},
               "first stream keeps consistent result across cross-stream handoff");

    w->values()[0] = 25.0f;
    ea.run();
    ea.upload_inputs(std::span(&ua, 1), true);
    eb.upload_inputs(std::span(&ub, 1), true);
    equal_bits(read(eb, wb, 4), std::vector<float>{25.0f, 2.0f, 3.0f, 4.0f},
               "second stream waits before downloading a shared copy uploaded asynchronously");
  }

  {
    auto w = tensor({4}, {1.0f, 2.0f, 3.0f, 4.0f});
    auto a_plan = plan_program({w + tensor(1.0f)}, code());
    auto b_plan = plan_program({w * tensor(2.0f)}, code());
    auto copies = std::make_shared<cuda_detail::CapturedCopies>(CudaContext::create());
    const ValueId wa = input_id(a_plan, w), wb = input_id(b_plan, w);
    auto ea = std::make_unique<ProgramExecutor>(a_plan, CudaJitOptions{},
                                                std::vector<std::pair<ValueId, ValueId>>{},
                                                copies, std::span(&wa, 1));
    ProgramExecutor eb(b_plan, {}, {}, copies, std::span(&wb, 1));
    const ProgramUpload ua{wa, w->bytes()}, ub{wb, w->bytes()};
    ea->upload_inputs(std::span(&ua, 1), true);
    ea->run();
    {
      ScopedDriverProbe probe;
      probe.fail_on(FaultPoint::Drain);
      ea.reset();
      check(probe.counters().injected_failures == 1,
            "destructor drain failure injected on async shared-copy owner");
    }
    rejects<std::runtime_error>([&] {
      eb.upload_inputs(std::span(&ub, 1), true);
      eb.run();
    }, "peer rejects after async shared-copy owner failed to drain in destructor");
  }

  {
    constexpr size_t n3 = 768u << 10;
    auto big = tensor({static_cast<int>(n3)}, std::vector<float>(n3, 1.0f));
    auto plan = plan_program({big * tensor(2.0f) + tensor(1.0f), sum(big)}, code());
    ProgramExecutor e(plan, {});
    const ProgramUpload one{input_id(plan, big), big->bytes()};
    e.upload_inputs(std::span(&one, 1));
    e.run();
    {
      ScopedDriverProbe probe;
      probe.fail_on(FaultPoint::ExecutionSync);
      rejects<std::runtime_error>([&] { e.upload_inputs(std::span(&one, 1)); },
                                  "upload sync after untimed run surfaces ExecutionSync fault");
      check(probe.counters().injected_failures == 1,
            "upload sync injected ExecutionSync fault once");
    }
  }

  {
    auto s = tensor({1}, {3.5f});
    auto m1 = tensor({1024}, std::vector<float>(1024, 1.25f));
    auto m2 = tensor({1024}, std::vector<float>(1024, -0.5f));
    auto m3 = tensor({1024}, std::vector<float>(1024, 2.0f));
    auto m4 = tensor({1024}, std::vector<float>(1024, 0.25f));
    auto big_out_in = tensor({32768}, std::vector<float>(32768, 0.5f));
    auto plan = plan_program({s * tensor(2.0f), (m1 + m2) * (m3 + m4), big_out_in * tensor(3.0f)}, code());
    ProgramExecutor e(plan, {});
    const std::array<ProgramUpload, 5> batch{{
        {input_id(plan, s), s->bytes()},
        {input_id(plan, m1), m1->bytes()},
        {input_id(plan, m2), m2->bytes()},
        {input_id(plan, m3), m3->bytes()},
        {input_id(plan, m4), m4->bytes()},
    }};
    {
      ScopedDriverProbe probe;
      e.upload_inputs(batch);
      check(calls(probe.counters(), DriverCall::StreamSync) == 0,
            "multi-buffer <= 16 KiB batch uploads with zero stream syncs");
    }
    const ProgramUpload med_u{input_id(plan, big_out_in), big_out_in->bytes()};
    e.upload_inputs(std::span(&med_u, 1));
    e.run();
    equal_bits(read(e, plan.results[0], 1), std::vector<float>{7.0f}, "small pinned staging result");
    const auto med = read(e, plan.results[1], 1024);
    check(med.front() == 1.6875f && med.back() == 1.6875f, "multi-buffer pinned staging result");
    const auto pinned_dl = read(e, plan.results[2], 32768);
    check(pinned_dl.front() == 1.5f && pinned_dl.back() == 1.5f, "medium 128 KiB pinned download result");
  }
  {
    constexpr size_t n16k = 4096;
    std::vector<std::shared_ptr<Tensor>> bufs;
    bufs.reserve(20);
    for (int i = 0; i < 20; ++i)
      bufs.push_back(tensor({static_cast<int>(n16k)}, std::vector<float>(n16k, 0.5f)));
    auto acc = bufs[0];
    for (size_t i = 1; i < bufs.size(); ++i) acc = acc + bufs[i];
    auto plan = plan_program({acc}, code());
    ProgramExecutor e(plan, {});
    std::vector<ProgramUpload> batch;
    batch.reserve(bufs.size());
    for (const auto &b : bufs) batch.push_back({input_id(plan, b), b->bytes()});
    e.upload_inputs(batch);
    e.run();
    const auto out = read(e, plan.results[0], n16k);
    check(out.front() == 10.0f && out[n16k / 2] == 10.0f && out.back() == 10.0f,
          "multi-buffer upload wrapping > 256 KiB pinned upload buffer matches");
  }
  {
    constexpr size_t n4 = 1u << 20;
    auto big = tensor({static_cast<int>(n4)}, std::vector<float>(n4, -3.25f));
    auto plan = plan_program({big * tensor(-2.0f)}, code());
    ProgramExecutor e(plan, {});
    const ProgramUpload one{input_id(plan, big), big->bytes()};
    e.upload_inputs(std::span(&one, 1));
    e.run();
    std::vector<float> out(n4, -9.0f);
    {
      ScopedDriverProbe probe;
      probe.fail_on(FaultPoint::ProgramDownload);
      rejects<std::runtime_error>([&] { download(e, plan.results[0], out); },
                                  "large fallback download failure rejects");
    }
    check(out.front() == -9.0f && out.back() == -9.0f,
          "failed large fallback download leaves caller span untouched");
    download(e, plan.results[0], out);
    check(out.front() == 6.5f && out[n4 / 2] == 6.5f && out.back() == 6.5f,
          "single > 2 MiB fallback upload and download matches");
  }

  {
    ScopedDriverProbe probe;
    std::weak_ptr<cuda_detail::ContextState> lifetime;
    {
      auto context = CudaContext::create();
      lifetime = cuda_detail::ProgramAccess::state(context);
      Training t;
      CudaJitOptions options;
      options.context = context;
      auto exec = std::make_unique<ProgramExecutor>(t.plan, options);
      upload(*exec, t.weights, t.w->values());
      upload(*exec, t.inputs, t.x->values());
      exec->run();
      (void)read(*exec, t.loss, 1);
      probe.fail_on(FaultPoint::Drain);
      exec.reset();
      check(probe.counters().injected_failures == 1,
            "destructor drain failure injected with live pinned staging");
    }
    check(lifetime.expired(), "abandoned pinned staging does not retain context");
    check(calls(probe.counters(), DriverCall::ContextDestroy) == 1,
          "context destruction reclaims abandoned pinned staging");
  }
  caller.preserved("async run and pinned staging");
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
    cuda_detail::test::poison_device_memory(true);
    resident(false); resident(true);
    recovery(false); recovery(true);
    batched_uploads(false); batched_uploads(true);
    upload_versions();
    resident_upload_counts(false); resident_upload_counts(true);
    resident_large_batch(false); resident_large_batch(true);
    recycled_storage(false); recycled_storage(true);
    scheduled_reductions(false); scheduled_reductions(true);
    rejected_and_empty();
    allocation_and_execution_failure();
    adam_transaction(false); adam_transaction(true);
    function_write_back(false); function_write_back(true);
    undrained_copies();
    context_owned_host_cleanup();
    narrow_stages();
    hand_written_stages();
    async_run_and_pinned_staging();
    std::cout << "CUDA program: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "CUDA program failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
