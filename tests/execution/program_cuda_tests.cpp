#include "backends/cuda/program.hpp"
#include "backends/cuda/program_internal.hpp"
#include "backends/cuda/runtime_test.hpp"
#include "resident_training.hpp"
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
using namespace program_detail;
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
  nn::Adam optimizer({w}, 0.125f, 0.5f, 0.5f, 0.25f);
  nn::Adam reference({reference_w}, 0.125f, 0.5f, 0.5f, 0.25f);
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
    rejected_and_empty();
    allocation_and_execution_failure();
    adam_transaction(false); adam_transaction(true);
    context_owned_host_cleanup();
    std::cout << "CUDA program: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "CUDA program failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
