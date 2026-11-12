#include "runtime/schedule_search.hpp"
#include "runtime/schedule_search_internal.hpp"
#include "cli/source_capture.hpp"
#include "compiler/kernel_internal.hpp"
#include "runtime/jit_internal.hpp"
#include "runtime/module_cache.hpp"
#include "support/cache_directory.hpp"
#include "support/sha256.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {
[[noreturn]] void reject(const std::string &message) {
  throw std::invalid_argument("schedule search: " + message);
}

std::string encode(const StageSchedule &s) {
  std::ostringstream out;
  out << schedule_name(s.kind);
  for (int field : {s.tile_m, s.tile_n, s.tile_k, s.output_block, s.reduction_chunk})
    out << ' ' << field;
  if (!s.transforms.empty())
    out << ' ' << transforms_text(s.transforms);
  return out.str();
}

// One line per stage: the plan's identity among plans of one kernel, and its
// cache record.
std::string encode(const KernelPlan &plan) {
  std::string text;
  for (const auto &stage : plan.stages)
    text += encode(stage.schedule) + '\n';
  return text;
}

// The plan a cache record selects, or nullopt unless every line is a
// candidate of its stage with the lines before it applied. A record therefore
// cannot select a schedule the search would not have measured.
std::optional<KernelPlan> decode(const std::string &record, KernelPlan plan, Backend backend,
                                 SumOrder sums) {
  std::istringstream lines(record);
  std::string line;
  for (size_t stage = 0; stage < plan.stages.size(); ++stage) {
    if (!std::getline(lines, line))
      return std::nullopt;
    if (line == encode(plan.stages[stage].schedule))
      continue;
    const auto candidates = schedule_candidates(plan, stage, backend, sums);
    const auto selected = std::find_if(candidates.begin(), candidates.end(),
                                       [&](const StageSchedule &s) { return encode(s) == line; });
    if (selected == candidates.end())
      return std::nullopt;
    plan.stages[stage].schedule = *selected;
    plan.stages[stage].reason = "schedule search";
  }
  if (std::getline(lines, line))
    return std::nullopt;
  return plan;
}

// Scalar steps the stage runs, to within a constant: where a schedule matters.
double work(const StagePlan &stage) {
  const double outputs = static_cast<double>(element_count(stage.value->shape));
  if (!stage.compute)
    return outputs;
  const auto &operand = stage.compute->src.empty() ? stage.value->shape
                                                   : stage.compute->src[0]->shape;
  if (stage.compute->op == Op::MATMUL)
    return outputs * (operand.empty() ? 1 : operand.back());
  if (stage.compute->op == Op::REDUCE)
    return outputs * reduction_size(operand, stage.compute->reduction.axes);
  return outputs;
}

bool same_schedules(const KernelPlan &a, const KernelPlan &b) {
  return std::equal(a.stages.begin(), a.stages.end(), b.stages.begin(), b.stages.end(),
                    [](const StagePlan &x, const StagePlan &y) { return x.schedule == y.schedule; });
}

// The CPU's brand string on x86. Other architectures report none here, so
// their cache entries are shared by every CPU of the architecture.
std::string cpu_model() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  std::array<unsigned, 12> words{};
  for (unsigned leaf = 0; leaf < 3; ++leaf) {
#ifdef _MSC_VER
    int r[4];
    __cpuid(r, static_cast<int>(0x80000002u + leaf));
    for (int i = 0; i < 4; ++i)
      words[leaf * 4 + i] = static_cast<unsigned>(r[i]);
#else
    unsigned *r = &words[leaf * 4];
    if (!__get_cpuid(0x80000002u + leaf, r, r + 1, r + 2, r + 3))
      return "x86";
#endif
  }
  std::array<char, 49> name{};
  std::memcpy(name.data(), words.data(), 48);
  return name.data();
#elif defined(__aarch64__) || defined(_M_ARM64)
  return "arm64";
#else
  return "unknown";
#endif
}

// Identifies the workload by the requested source, which holds every shape,
// constant, stage and requested schedule, and the device by what decides a
// plan's speed there. nullopt, which skips the cache, when the device cannot
// be identified.
std::optional<std::string> cache_key(const GeneratedKernel &requested, Device device,
                                     const CompileOptions &options) {
  try {
    sha256::Sha256 digest;
    auto text = [&](std::string_view s) {
      digest.update(std::to_string(s.size()) + ":");
      digest.update(s);
    };
    text("intellect-schedule-search-1");
    text(INTELLECT_VERSION);
    text(std::to_string(static_cast<int>(requested.backend)));
    // The sum order decides which plans the search may select.
    text(std::to_string(static_cast<int>(sum_order(requested.schedule, requested.backend))));
    text(requested.source);
    if (device.kind() == Device::Kind::CUDA) {
      text("cuda");
      text(options.cuda.context->device_name());
    } else if (device.kind() == Device::Kind::CPU) {
      text("cpu");
      text(cpu_model());
      text(std::to_string(cpu_threads()));
      const auto compiler = jit_detail::compiler_path(options.native, requested.backend);
      const auto file = fs::canonical(compiler);
      text(compiler.string());
      text(file.string());
      text(std::to_string(fs::file_size(file)));
      text(std::to_string(
          static_cast<long long>(fs::last_write_time(file).time_since_epoch().count())));
    } else {
      return std::nullopt;
    }
    return digest.hex();
  } catch (const std::exception &) {
    return std::nullopt;
  }
}

// `intellect inspect`, `profile` and `bench` would list and time every trial
// kernel as one of the program's own.
class QuietCapture {
public:
  QuietCapture()
      : compile(std::exchange(source_capture::on_compile, nullptr)),
        run(std::exchange(source_capture::on_run, nullptr)),
        unsupported(std::exchange(source_capture::on_unsupported, nullptr)),
        profile(std::exchange(source_capture::on_profile, nullptr)) {}
  ~QuietCapture() {
    source_capture::on_compile = compile;
    source_capture::on_run = run;
    source_capture::on_unsupported = unsupported;
    source_capture::on_profile = profile;
  }
  QuietCapture(const QuietCapture &) = delete;
  QuietCapture &operator=(const QuietCapture &) = delete;

private:
  decltype(source_capture::on_compile) compile;
  decltype(source_capture::on_run) run;
  decltype(source_capture::on_unsupported) unsupported;
  decltype(source_capture::on_profile) profile;
};

bool same_value(float a, float b) {
  return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b) ||
         (std::isnan(a) && std::isnan(b));
}

// 0 when plan adds every sum in the order requested does. Else 2 n u, for
// the most terms n that a stage adds in another order (see reordered_terms).
double reorder_tolerance(const KernelPlan &requested, const KernelPlan &plan) {
  std::uint64_t terms = 0;
  for (size_t i = 0; i < plan.stages.size(); ++i)
    if (!(requested.stages[i].schedule == plan.stages[i].schedule))
      terms = std::max({terms, reordered_terms(requested, i), reordered_terms(plan, i)});
  return 2.0 * double(terms) * 0x1p-24;
}

double median(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

// Two values no run leaves in place by chance: an element a kernel does not
// write differs between a run into each, so it cannot match one reference.
constexpr std::uint32_t poison[] = {0xdeadbeefu, 0x5eedf00du};
// A timed sample repeats the fastest plan's run until it lasts about this long.
constexpr double sample_ms = 2;
constexpr size_t max_repetitions = 10000;
constexpr int rounds = 3;
} // namespace

fs::path default_schedule_cache_directory() {
  const auto root = user_cache_directory();
  return root.empty() ? root : root / "schedules";
}

namespace schedule_search_detail {
Selection beam_search(const KernelPlan &requested, Backend backend, int beam,
                      const Measure &measure, const std::function<bool()> &expired, SumOrder sums) {
  std::vector<size_t> order(requested.stages.size());
  std::iota(order.begin(), order.end(), size_t{0});
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return work(requested.stages[a]) > work(requested.stages[b]);
  });
  Selection result{requested};
  std::vector<KernelPlan> kept{requested};
  for (size_t stage : order) {
    if (expired()) {
      result.complete = false;
      break;
    }
    std::vector<KernelPlan> batch{requested};
    bool expanded = false;
    for (const auto &plan : kept)
      for (const auto &schedule : schedule_candidates(plan, stage, backend, sums)) {
        KernelPlan next = plan;
        if (!(schedule == plan.stages[stage].schedule)) {
          next.stages[stage].schedule = schedule;
          next.stages[stage].reason = "schedule search";
          expanded = true;
        }
        if (std::none_of(batch.begin(), batch.end(),
                         [&](const KernelPlan &seen) { return same_schedules(seen, next); }))
          batch.push_back(std::move(next));
      }
    if (!expanded)
      continue;
    const auto times = measure(batch);
    if (times.empty()) {
      result.complete = false;
      break;
    }
    if (times.size() != batch.size() || !times[0])
      throw std::logic_error("schedule search: the requested plan was not measured");
    std::vector<size_t> ranked;
    for (size_t i = 0; i < batch.size(); ++i)
      if (times[i])
        ranked.push_back(i);
    std::stable_sort(ranked.begin(), ranked.end(),
                     [&](size_t a, size_t b) { return *times[a] < *times[b]; });
    ranked.resize(std::min(ranked.size(), static_cast<size_t>(beam)));
    result.requested_ms = *times[0];
    result.selected_ms = *times[ranked[0]];
    result.plan = batch[ranked[0]];
    kept.clear();
    for (size_t i : ranked)
      kept.push_back(std::move(batch[i]));
  }
  if (result.selected_ms > result.requested_ms * 0.98) {
    result.plan = requested;
    result.selected_ms = result.requested_ms;
  }
  return result;
}

struct Bench::Impl {
  GeneratedKernel requested;
  CompileOptions options;
  std::function<bool()> expired;
  bool cuda = false;
  bool prepared = false;
  // Compiled plans of the batch being measured, by encode(plan); nullopt for a
  // rejected one.
  std::vector<std::pair<std::string, std::optional<Kernel>>> trials;
  std::vector<float> reference, output;
  // The largest finite magnitude in reference.
  double scale = 0;
  size_t measured = 0, rejected = 0;
  std::vector<CudaDeviceBuffer> device_inputs;
  std::vector<CudaDeviceInput> bound;
  std::optional<CudaDeviceBuffer> device_output;

  // Fills the output with poison, on the device too, then runs the kernel.
  void run_poisoned(const Kernel &kernel, std::uint32_t fill) {
    std::fill(output.begin(), output.end(), std::bit_cast<float>(fill));
    if (!cuda) {
      kernel.run_into(output);
      return;
    }
    device_output->upload(output);
    kernel.cuda().run_device(bound, *device_output);
    device_output->download(output);
  }

  double time_once(const Kernel &kernel) {
    if (cuda) {
      kernel.cuda().run_device(bound, *device_output);
      return kernel.cuda().timings().execution_ms;
    }
    const auto start = Clock::now();
    kernel.run_into(output);
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  }

  void prepare() {
    const auto key = encode(requested.plan);
    output.resize(requested.bindings.back().numel);
    GeneratedKernel copy = requested;
    copy.viz_id = 0;
    Kernel kernel = Kernel::compile(std::move(copy), options);
    if (cuda) {
      const auto context = kernel.cuda().context();
      // Every plan reads these device buffers, so it must share their context.
      options.cuda.context = context;
      device_inputs.reserve(requested.bindings.size());
      for (const auto &binding : requested.bindings)
        if (binding.role == BufferRole::Input) {
          device_inputs.push_back(context.allocate(binding.shape));
          device_inputs.back().upload(binding.input->values());
          bound.push_back({binding.argument_index, &device_inputs.back()});
        }
      device_output = context.allocate(requested.bindings.back().shape);
    }
    run_poisoned(kernel, poison[0]);
    reference = output;
    run_poisoned(kernel, poison[1]);
    for (size_t i = 0; i < output.size(); ++i)
      if (!same_value(output[i], reference[i]))
        throw std::runtime_error("schedule search: the requested kernel left output " +
                                 std::to_string(i) + " unwritten or changed it between runs");
    for (float value : reference)
      if (std::isfinite(value))
        scale = std::max(scale, std::abs(double(value)));
    trials.emplace_back(key, std::move(kernel));
    ++measured;
    prepared = true;
  }

  // Whether a candidate's element agrees with the reference: in every bit, or,
  // for a plan that reorders a sum, within tolerance of the larger of the
  // reference element and the output's largest magnitude. A sum whose terms
  // cancel can round further apart than that; such a candidate is rejected.
  bool agrees(float value, float want, double tolerance) const {
    if (same_value(value, want))
      return true;
    return tolerance > 0 && std::isfinite(value) && std::isfinite(want) &&
           std::abs(double(value) - double(want)) <=
               tolerance * std::max(std::abs(double(want)), scale);
  }

  std::optional<Kernel> compile(const KernelPlan &plan,
                                const std::function<GeneratedKernel(KernelPlan)> &render) {
    try {
      Kernel kernel = Kernel::compile(render(plan), options);
      const double tolerance = reorder_tolerance(requested.plan, plan);
      std::vector<float> first;
      for (std::uint32_t fill : poison) {
        run_poisoned(kernel, fill);
        for (size_t i = 0; i < output.size(); ++i)
          if (!agrees(output[i], reference[i], tolerance))
            throw std::runtime_error("output differs");
        // Within a tolerance an unwritten element could pass one run, but it
        // holds another poison in the next.
        if (first.empty())
          first = output;
        else
          for (size_t i = 0; i < output.size(); ++i)
            if (!same_value(output[i], first[i]))
              throw std::runtime_error("output changes between runs");
      }
      ++measured;
      return kernel;
    } catch (const std::exception &) {
      // A candidate that fails says nothing about the requested kernel.
      ++rejected;
      return std::nullopt;
    }
  }
};

Bench::Bench(GeneratedKernel requested, CompileOptions options, std::function<bool()> expired)
    : impl(std::make_unique<Impl>()) {
  GenerateOptions generate;
  generate.backend = requested.backend;
  generate.kernel_name = requested.kernel_name;
  generate.x86_abi = requested.x86_abi;
  generate.schedule = requested.schedule;
  render = [generate](KernelPlan plan) {
    return kernel_detail::render_plan(std::move(plan), generate);
  };
  impl->cuda = requested.backend == Backend::CUDA;
  impl->requested = std::move(requested);
  impl->options = std::move(options);
  impl->expired = std::move(expired);
}
Bench::~Bench() = default;
size_t Bench::measured() const { return impl->measured; }
size_t Bench::rejected() const { return impl->rejected; }

std::vector<std::optional<double>> Bench::measure(const std::vector<KernelPlan> &plans) {
  auto &p = *impl;
  if (!p.prepared) {
    if (p.expired())
      return {};
    p.prepare();
  }
  std::vector<std::pair<std::string, std::optional<Kernel>>> batch;
  for (const auto &plan : plans) {
    auto key = encode(plan);
    auto known = std::find_if(p.trials.begin(), p.trials.end(),
                              [&](const auto &trial) { return trial.first == key; });
    if (known != p.trials.end()) {
      batch.push_back(std::move(*known));
      p.trials.erase(known);
      continue;
    }
    if (p.expired()) {
      // Keep what is compiled; the caller stops and never asks again.
      for (auto &trial : batch)
        p.trials.push_back(std::move(trial));
      return {};
    }
    batch.emplace_back(std::move(key), p.compile(plan, render));
  }
  // Plans the search dropped unload here.
  p.trials = std::move(batch);
  if (p.expired())
    return {};

  std::vector<const Kernel *> live;
  for (const auto &trial : p.trials)
    if (trial.second)
      live.push_back(&*trial.second);
  double fastest = p.time_once(*live[0]); // the requested plan, which prepare() admitted
  for (size_t i = 1; i < live.size(); ++i)
    fastest = std::min(fastest, p.time_once(*live[i]));
  const size_t repetitions = static_cast<size_t>(
      std::clamp(sample_ms / std::max(fastest, 1e-6), 1.0, double(max_repetitions)));
  std::vector<std::vector<double>> samples(live.size());
  for (int round = 0; round < rounds; ++round) {
    if (p.expired())
      return {};
    // Rotating the order spreads warm-up and frequency drift over the plans.
    for (size_t position = 0; position < live.size(); ++position) {
      const size_t i = (position + round) % live.size();
      double total = 0;
      for (size_t r = 0; r < repetitions; ++r)
        total += p.time_once(*live[i]);
      samples[i].push_back(total / double(repetitions));
    }
  }
  std::vector<std::optional<double>> times;
  size_t next = 0;
  for (const auto &trial : p.trials)
    times.push_back(trial.second ? std::optional<double>(median(samples[next++])) : std::nullopt);
  return times;
}
} // namespace schedule_search_detail

ScheduleSearch search_schedule(GeneratedKernel requested, const CompileOptions &given,
                               const ScheduleSearchOptions &search) {
  using namespace schedule_search_detail;
  if (search.beam < 1)
    reject("beam must be at least 1");
  if (search.budget.count() < 0)
    reject("budget must not be negative");
  if (given.graph)
    reject("options.graph applies only when compiling an expression");
  if (given.cuda.tune.enabled)
    reject("options.cuda.tune.enabled would tune every candidate again; leave it off");
  CompileOptions options = given;
  const Backend backend = requested.backend;
  const Device device = options.device.value_or(
      backend == Backend::CUDA   ? Device::cuda(0)
      : backend == Backend::WGSL ? Device::webgpu(0)
                                 : Device::cpu());
  options.device = device;
  const SumOrder sums = sum_order(requested.schedule, backend);
  ScheduleSearch result;
  // Without a plan there is nothing to search, and an empty output has no
  // element to check a candidate against.
  if (requested.plan.stages.empty() || requested.bindings.empty() ||
      requested.bindings.back().numel == 0) {
    result.kernel = std::move(requested);
    return result;
  }
  // One context for the search: its name keys the cache and every plan reads
  // the same device inputs.
  if (device.kind() == Device::Kind::CUDA && !options.cuda.context)
    options.cuda.context = CudaContext::create(device.ordinal());

  QuietCapture quiet;
  const auto deadline = Clock::now() + search.budget;
  const auto expired = [deadline] { return Clock::now() >= deadline; };
  Bench bench(requested, options, expired);
  const auto selected = [&](const KernelPlan &plan) {
    return same_schedules(plan, requested.plan) ? requested : bench.render(plan);
  };

  const auto key = search.cache_directory.empty() ? std::nullopt
                                                  : cache_key(requested, device, options);
  if (key)
    if (const auto record = module_cache::load(search.cache_directory, *key))
      try {
        if (const auto plan = decode(*record, requested.plan, backend, sums)) {
          result.kernel = selected(*plan);
          result.cache_hit = true;
          return result;
        }
      } catch (const std::exception &) {
        // A record this build cannot apply is searched again and replaced.
      }

  const auto selection = beam_search(
      requested.plan, backend, search.beam,
      [&](const std::vector<KernelPlan> &plans) { return bench.measure(plans); }, expired, sums);
  result.kernel = selected(selection.plan);
  result.requested_ms = selection.requested_ms;
  result.selected_ms = selection.selected_ms;
  result.measured = bench.measured();
  result.rejected = bench.rejected();
  result.complete = selection.complete;
  if (key && selection.complete && bench.measured())
    module_cache::store_bytes(search.cache_directory, *key, encode(selection.plan));
  return result;
}
