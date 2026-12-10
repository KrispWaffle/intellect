#include "runtime/schedule_search.hpp"
#include "runtime/schedule_search_internal.hpp"
#include "backends/cuda/runtime_internal.hpp"
#include "runtime/capture_hooks.hpp"
#include "compiler/kernel_internal.hpp"
#include "compiler/moves.hpp"
#include "frontend/tensor.hpp"
#include "runtime/jit_internal.hpp"
#include "runtime/module_cache.hpp"
#include "support/cache_directory.hpp"
#include "support/sha256.hpp"
#include "viz/trace.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <numeric>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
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
using schedule_search_detail::Paths;

namespace {
[[noreturn]] void reject(const std::string &message) {
  throw std::invalid_argument("schedule search: " + message);
}

std::string encode(const StageSchedule &s) {
  std::ostringstream out;
  out << schedule_name(s.kind) << ' ' << s.row_threads;
  if (!s.transforms.empty())
    out << ' ' << transforms_text(s.transforms);
  return out.str();
}

std::string encode(const KernelPlan &plan) {
  std::string text;
  for (const auto &stage : plan.stages)
    text += encode(stage.schedule) + '\n';
  return text;
}

constexpr std::string_view record_format = "intellect-schedule-moves-2\n";
constexpr std::string_view check_accepted = "intellect-schedule-check-1\naccepted\n";
constexpr std::string_view check_rejected = "intellect-schedule-check-1\nrejected\n";

std::optional<StageSchedule> parse(const std::string &line) {
  std::istringstream fields(line);
  std::string kind, transforms;
  StageSchedule schedule;
  if (!(fields >> kind >> schedule.row_threads))
    return std::nullopt;
  fields >> transforms;
  bool known = false;
  for (auto k : schedule_kinds)
    if (schedule_name(k) == kind) {
      schedule.kind = k;
      known = true;
    }
  for (size_t at = 0; known && at < transforms.size();) {
    const size_t end = std::min(transforms.find('+', at), transforms.size());
    const std::string piece = transforms.substr(at, end - at);
    Transform t{};
    const size_t open = piece.find('('), comma = piece.find(',');
    const char *last = piece.data() + piece.size();
    known = open != std::string::npos && comma != std::string::npos && comma > open &&
            std::from_chars(piece.data() + open + 1, piece.data() + comma, t.axis).ec == std::errc() &&
            std::from_chars(piece.data() + comma + 1, last, t.amount).ec == std::errc();
    if (known) {
      known = false;
      for (auto k : {TransformKind::Split, TransformKind::Unroll, TransformKind::Group,
                     TransformKind::Local, TransformKind::Share, TransformKind::Pad}) {
        t.kind = k;
        if (transforms_text({t}) == piece) {
          known = true;
          break;
        }
      }
    }
    schedule.transforms.push_back(t);
    at = end + 1;
  }
  if (!known || encode(schedule) != line)
    return std::nullopt;
  return schedule;
}

bool frozen(const StagePlan &stage, SumOrder sums) {
  return sums == SumOrder::Strict && reassociates(stage);
}

constexpr std::string_view step = " > ";

std::string encode(const Paths &paths) {
  std::string text(record_format);
  for (const auto &path : paths) {
    for (size_t i = 0; i < path.size(); ++i)
      text += (i ? std::string(step) : "") + encode(path[i]);
    text += '\n';
  }
  return text;
}

std::optional<KernelPlan> decode(const std::string &record, KernelPlan plan, Backend backend,
                                 SumOrder sums) {
  if (record.compare(0, record_format.size(), record_format) != 0)
    return std::nullopt;
  std::istringstream lines(record.substr(record_format.size()));
  std::string line;
  for (size_t stage = 0; stage < plan.stages.size(); ++stage) {
    if (!std::getline(lines, line))
      return std::nullopt;
    const StagePlan requested = plan.stages[stage];
    std::vector<std::string> steps;
    for (size_t at = 0;;) {
      const size_t end = line.find(step, at);
      steps.push_back(line.substr(at, end == std::string::npos ? end : end - at));
      if (end == std::string::npos)
        break;
      at = end + step.size();
    }
    if (steps[0] == encode(requested.schedule))
      plan.stages[stage].schedule = requested.schedule;
    else if (steps[0] == encode(StageSchedule{}) && !requested.schedule.transforms.empty() &&
             !frozen(requested, sums))
      plan.stages[stage].schedule = {};
    else
      return std::nullopt;
    for (size_t i = 1; i < steps.size(); ++i) {
      if (std::find(steps.begin(), steps.begin() + i, steps[i]) != steps.begin() + i)
        return std::nullopt;
      const auto next = parse(steps[i]);
      if (!next || schedule_moves(plan, stage, backend, sums, [&](const StageSchedule &move) {
                     return move == *next;
                   }).empty())
        return std::nullopt;
      plan.stages[stage].schedule = *next;
    }
    if (!(plan.stages[stage].schedule == requested.schedule))
      plan.stages[stage].reason = "schedule search";
  }
  if (std::getline(lines, line))
    return std::nullopt;
  return plan;
}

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

std::optional<std::string> cache_key(const GeneratedKernel &requested, Device device,
                                     const CompileOptions &options, const ScheduleSearchOptions &search) {
  try {
    sha256::Sha256 digest;
    auto text = [&](std::string_view s) {
      digest.update(std::to_string(s.size()) + ":");
      digest.update(s);
    };
    text("intellect-schedule-search-4");
    text(INTELLECT_VERSION);
    text(std::to_string(static_cast<int>(requested.backend)));
    text(std::to_string(static_cast<int>(sum_order(requested.schedule, requested.backend))));
    text(requested.source);
    text(std::to_string(search.beam));
    text(std::to_string(search.compile_timeout.count()));
    if (device.kind() == Device::Kind::CUDA) {
      text("cuda");
      text(options.cuda.context->device_name());
      text(options.cuda.compile_timeout ? std::to_string(options.cuda.compile_timeout->count()) : "none");
    } else if (device.kind() == Device::Kind::CPU) {
      text("cpu");
      text(cpu_model());
      text(std::to_string(cpu_threads()));
      text(std::to_string(options.native.compile_memory_limit));
      text(std::to_string(options.native.compile_timeout.count()));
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
  viz::Trials trials;
};

static std::string float_text(float value) {
  char text[32];
  return {text, std::to_chars(text, text + sizeof text, value).ptr};
}

bool same_value(float a, float b) {
  return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b) ||
         (std::isnan(a) && std::isnan(b));
}

bool same_sum_order(const StageSchedule &a, const StageSchedule &b) {
  auto groups = [](const StageSchedule &s) {
    std::vector<int> amounts;
    for (const Transform &t : s.transforms)
      if (t.kind == TransformKind::Group)
        amounts.push_back(t.amount);
    return amounts;
  };
  return a.kind == b.kind && a.row_threads == b.row_threads && groups(a) == groups(b);
}

double reorder_tolerance(const KernelPlan &requested, const KernelPlan &plan, SumOrder sums) {
  if (sums == SumOrder::Strict)
    return 0;
  std::uint64_t terms = 0;
  for (size_t i = 0; i < plan.stages.size(); ++i)
    if (!same_sum_order(requested.stages[i].schedule, plan.stages[i].schedule))
      terms = std::max({terms, reordered_terms(requested, i), reordered_terms(plan, i)});
  return 2.0 * double(terms) * 0x1p-24;
}

double median(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

void validate(const ScheduleSearchOptions &search) {
  if (search.beam < 1)
    reject("beam must be at least 1");
  if (search.budget && search.budget->count() < 0)
    reject("budget must not be negative");
  if (search.compile_timeout.count() <= 0)
    reject("compile_timeout must be positive");
  if (search.compile_jobs < 1)
    reject("compile_jobs must be at least 1");
}

std::function<bool()> expiry(const ScheduleSearchOptions &search) {
  const auto deadline =
      search.budget ? std::optional(Clock::now() + *search.budget) : std::nullopt;
  return [deadline] { return deadline && Clock::now() >= *deadline; };
}

struct CompileSearchState {
  std::mutex mutex;
  bool chosen = false;
  std::optional<ScheduleSearchOptions> search;
  CompileSearchTally tally;
};

CompileSearchState &compile_state() {
  static CompileSearchState state;
  return state;
}

std::optional<ScheduleSearchOptions> beam_from_environment() {
  const char *text = std::getenv("BEAM");
  if (!text || !*text)
    return std::nullopt;
  int beam = -1;
  const char *end = text + std::strlen(text);
  const auto [at, error] = std::from_chars(text, end, beam);
  if (error != std::errc{} || at != end || beam < 0)
    throw std::invalid_argument("BEAM must be a beam width of 0 or more, got '" +
                                std::string(text) + "'");
  if (beam == 0)
    return std::nullopt;
  ScheduleSearchOptions search;
  search.beam = beam;
  return search;
}

void count(const ScheduleSearch &found) {
  if (!found.cache_hit && !found.measured)
    return;
  auto &state = compile_state();
  std::lock_guard lock(state.mutex);
  ++state.tally.searched;
  state.tally.cache_hits += found.cache_hit;
  state.tally.measured += found.measured;
}

void bind_plan_inputs(GeneratedKernel &kernel) {
  for (size_t i = 0; i < kernel.bindings.size(); ++i)
    if (kernel.bindings[i].role == BufferRole::Input)
      kernel.bindings[i].input = kernel.plan.buffer_specs[i].source->tensor;
}

bool unsearched(const CompileOptions &options) {
  return options.device && options.device->kind() == Device::Kind::Nerve;
}

CompileOptions trial_options(CompileOptions &options, Backend backend) {
  if (backend == Backend::CUDA && !options.cuda.context)
    options.cuda.context = CudaContext::create(options.device.value_or(Device::cuda(0)).ordinal());
  CompileOptions trial = options;
  trial.graph.reset();
  return trial;
}

constexpr std::uint32_t poison[] = {0xdeadbeefu, 0x5eedf00du};
constexpr double sample_ms = 2;
constexpr size_t max_repetitions = 10000;
constexpr int rounds = 3;
// Two plans of one speed give seven samples each that are all shorter than
// all of the other's once in 3432 batches (1 / C(14, 7)); three give that
// once in 20.
constexpr int confirming_rounds = 7;
}

fs::path default_schedule_cache_directory() {
  const auto root = user_cache_directory();
  return root.empty() ? root : root / "schedules";
}

int default_compile_jobs() {
  return static_cast<int>(std::clamp<unsigned>(std::thread::hardware_concurrency() / 4, 1,
                                               schedule_search_detail::batch_moves));
}

namespace schedule_search_detail {
Selection beam_search(const KernelPlan &requested, Backend backend, int beam,
                      const Measure &measure, const std::function<bool()> &expired, SumOrder sums,
                      const Observe &observe) {
  std::vector<size_t> order(requested.stages.size());
  std::iota(order.begin(), order.end(), size_t{0});
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return work(requested.stages[a]) > work(requested.stages[b]);
  });
  Paths unmoved;
  for (const auto &stage : requested.stages)
    unmoved.push_back({stage.schedule});
  Selection result{requested, unmoved};
  std::vector<KernelPlan> kept{requested};
  int round_now = 0;
  size_t stage_now = 0;
  std::map<std::string, Paths> tried{{encode(requested), unmoved}};
  auto keep_fastest = [&](std::span<KernelPlan> moved) {
    std::vector<KernelPlan> batch{requested};
    for (const auto &plan : kept)
      if (!same_schedules(plan, requested))
        batch.push_back(plan);
    for (auto &plan : moved)
      batch.push_back(std::move(plan));
    if (expired())
      return false;
    const auto times = measure(batch);
    if (times.empty()) {
      if (observe)
        observe(round_now, stage_now, batch, times, {});
      return false;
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
    if (observe)
      observe(round_now, stage_now, batch, times, ranked);
    result.requested_ms = *times[0];
    result.selected_ms = *times[ranked[0]];
    result.plan = batch[ranked[0]];
    kept.clear();
    for (size_t i : ranked)
      kept.push_back(std::move(batch[i]));
    return true;
  };
  auto run_round = [&](bool first, bool &measured) {
    for (size_t stage : order) {
      stage_now = stage;
      std::vector<KernelPlan> moved;
      auto expand = [&](const KernelPlan &from, Paths paths) {
        for (auto &schedule : schedule_moves(from, stage, backend, sums)) {
          const auto &path = paths[stage];
          if (std::find(path.begin(), path.end(), schedule) != path.end())
            continue;
          KernelPlan plan = from;
          const StagePlan &asked = requested.stages[stage];
          plan.stages[stage].reason = schedule == asked.schedule ? asked.reason : "schedule search";
          plan.stages[stage].schedule = std::move(schedule);
          Paths taken = paths;
          taken[stage].push_back(plan.stages[stage].schedule);
          if (tried.emplace(encode(plan), std::move(taken)).second)
            moved.push_back(std::move(plan));
        }
      };
      for (const auto &plan : kept) {
        const Paths &paths = tried.at(encode(plan));
        expand(plan, paths);
        if (first && !plan.stages[stage].schedule.transforms.empty() &&
            !frozen(plan.stages[stage], sums)) {
          KernelPlan scratch = plan;
          scratch.stages[stage].schedule = {};
          Paths restarted = paths;
          restarted[stage] = {StageSchedule{}};
          expand(scratch, std::move(restarted));
        }
      }
      for (size_t at = 0; at < moved.size(); at += batch_moves) {
        if (!keep_fastest(std::span(moved).subspan(at, std::min(batch_moves, moved.size() - at))))
          return false;
        measured = true;
      }
    }
    return true;
  };
  double gain = 1;
  for (bool first = true;; first = false) {
    ++round_now;
    bool measured = false;
    result.complete = run_round(first, measured);
    result.rounds += measured;
    if (!result.complete || !measured)
      break;
    const double now = result.requested_ms / result.selected_ms;
    if (now < gain * 1.02)
      break;
    gain = now;
  }
  if (result.selected_ms > result.requested_ms * faster_than_requested) {
    result.plan = requested;
    result.selected_ms = result.requested_ms;
  }
  result.paths = tried.at(encode(result.plan));
  return result;
}

struct Bench::Impl {
  GeneratedKernel requested;
  CompileOptions options;
  std::function<bool()> expired;
  std::chrono::milliseconds compile_timeout;
  int compile_jobs = 1;
  HoldInputs hold_inputs;
  std::shared_ptr<void> held_inputs;
  bool cuda = false;
  bool device_inputs_bound = false;
  bool prepared = false;
  std::vector<Bench::Trial> trials;
  std::vector<float> reference, output;
  double scale = 0;
  size_t measured = 0, rejected = 0;
  std::vector<std::vector<double>> samples;
  std::vector<CudaDeviceBuffer> device_inputs;
  std::vector<CudaDeviceInput> bound;
  std::optional<CudaDeviceBuffer> device_output;

  void run_poisoned(const Kernel &kernel, std::uint32_t fill) {
    std::fill(output.begin(), output.end(), std::bit_cast<float>(fill));
    if (!device_inputs_bound) {
      const cuda_detail::OutputFill device(fill);
      kernel.run_into(output);
      return;
    }
    device_output->upload(output);
    kernel.cuda().run_device(bound, *device_output);
    device_output->download(output);
  }

  double time_once(const Kernel &kernel) {
    if (cuda) {
      if (device_inputs_bound)
        kernel.cuda().run_device(bound, *device_output);
      else
        kernel.run_into(output);
      return kernel.cuda().timings().execution_ms;
    }
    const auto start = Clock::now();
    kernel.run_into(output);
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  }

  void prepare() {
    if (hold_inputs) {
      held_inputs = hold_inputs();
      bind_plan_inputs(requested);
    }
    const auto key = encode(requested.plan);
    output.resize(requested.bindings.back().numel);
    GeneratedKernel copy = requested;
    copy.viz_id = 0;
    if (cuda)
      options.cuda.timing = true;
    Kernel kernel = Kernel::compile(std::move(copy), options);
    if (cuda) {
      const auto context = kernel.cuda().context();
      options.cuda.context = context;
      device_inputs_bound = std::all_of(requested.bindings.begin(), requested.bindings.end(),
                                        [](const BufferBinding &b) { return b.storage == StorageType::F32; });
      if (device_inputs_bound) {
        device_inputs.reserve(requested.bindings.size());
        for (const auto &binding : requested.bindings)
          if (binding.role == BufferRole::Input) {
            device_inputs.push_back(context.allocate(binding.shape));
            device_inputs.back().upload(binding.input->values());
            bound.push_back({binding.argument_index, &device_inputs.back()});
          }
        device_output = context.allocate(requested.bindings.back().shape);
      }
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
    trials.push_back({key, std::move(kernel), requested.source, {}});
    ++measured;
    prepared = true;
  }

  bool agrees(float value, float want, double tolerance) const {
    if (same_value(value, want))
      return true;
    return tolerance > 0 && std::isfinite(value) && std::isfinite(want) &&
           std::abs(double(value) - double(want)) <=
               tolerance * std::max(std::abs(double(want)), scale);
  }

  struct Built {
    std::string source;
    std::optional<Kernel> kernel;
    std::string error;
  };

  Built build(const KernelPlan &plan, const std::function<GeneratedKernel(KernelPlan)> &render,
              std::uint64_t memory_limit) const {
    Built built;
    try {
      CompileOptions capped = options;
      if (cuda) {
        if (cuda_detail::nvrtc_stops_compiles())
          capped.cuda.compile_timeout =
              std::min(capped.cuda.compile_timeout.value_or(compile_timeout), compile_timeout);
      } else if (requested.backend != Backend::WGSL) {
        capped.native.compile_timeout = std::min(capped.native.compile_timeout, compile_timeout);
        capped.native.compile_memory_limit = memory_limit;
      }
      GeneratedKernel generated = render(plan);
      built.source = generated.source;
      built.kernel = Kernel::compile(std::move(generated), capped);
    } catch (const std::exception &error) {
      built.error = error.what();
    }
    return built;
  }

  std::uint64_t batch_memory_limit() const { return options.native.compile_memory_limit / batch_moves; }

  std::vector<Built> build_all(const std::vector<const KernelPlan *> &plans,
                               const std::function<GeneratedKernel(KernelPlan)> &render) const {
    std::vector<Built> built;
    if (plans.size() == 1) {
      built.push_back(build(*plans[0], render, batch_memory_limit()));
      return built;
    }
    std::vector<std::future<Built>> builds;
    for (const KernelPlan *plan : plans)
      builds.push_back(std::async(std::launch::async, [&, plan] {
        QuietCapture quiet;
        return build(*plan, render, batch_memory_limit());
      }));
    for (auto &future : builds)
      built.push_back(future.get());
    return built;
  }

  Bench::Trial check(std::string key, const KernelPlan &plan, Built built) {
    Bench::Trial trial{std::move(key), {}, std::move(built.source)};
    if (!built.kernel) {
      ++rejected;
      trial.rejected = std::move(built.error);
      return trial;
    }
    try {
      const Kernel &kernel = *built.kernel;
      const double tolerance = reorder_tolerance(
          requested.plan, plan, sum_order(requested.schedule, requested.backend));
      std::vector<float> first;
      for (std::uint32_t fill : poison) {
        run_poisoned(kernel, fill);
        for (size_t i = 0; i < output.size(); ++i)
          if (!agrees(output[i], reference[i], tolerance))
            throw std::runtime_error(
                "output " + std::to_string(i) + " is " + float_text(output[i]) + " where the requested plan's is " +
                float_text(reference[i]) +
                (tolerance > 0 ? ", further than the bound its reordered sums allow"
                               : ", and a plan that adds its sums in the requested order must match it bit for bit"));
        if (first.empty())
          first = output;
        else
          for (size_t i = 0; i < output.size(); ++i)
            if (!same_value(output[i], first[i]))
              throw std::runtime_error("output " + std::to_string(i) + " changes between runs: " +
                                       float_text(first[i]) + ", then " + float_text(output[i]));
      }
      ++measured;
      trial.kernel = std::move(built.kernel);
    } catch (const std::exception &error) {
      ++rejected;
      trial.rejected = error.what();
    }
    return trial;
  }
};

Bench::Bench(GeneratedKernel requested, CompileOptions options, std::function<bool()> expired,
             std::chrono::milliseconds compile_timeout, HoldInputs hold_inputs, int compile_jobs)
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
  impl->compile_jobs = impl->cuda ? 1 : compile_jobs;
  impl->requested = std::move(requested);
  impl->options = std::move(options);
  impl->expired = std::move(expired);
  impl->compile_timeout = compile_timeout;
  impl->hold_inputs = std::move(hold_inputs);
}
Bench::~Bench() = default;
size_t Bench::measured() const { return impl->measured; }
const Bench::Trial *Bench::find(const KernelPlan &plan) const {
  const auto key = encode(plan);
  const auto found = std::find_if(impl->trials.begin(), impl->trials.end(),
                                  [&](const Trial &trial) { return trial.key == key; });
  return found == impl->trials.end() ? nullptr : &*found;
}
const Bench::Trial &Bench::trial(const KernelPlan &plan) const {
  if (const Trial *found = find(plan))
    return *found;
  throw std::logic_error("schedule search: the plan is not in the last batch timed");
}
size_t Bench::rejected() const { return impl->rejected; }

std::vector<std::optional<double>> Bench::measure(const std::vector<KernelPlan> &plans) {
  return time(plans, rounds);
}

std::vector<std::optional<double>> Bench::time(const std::vector<KernelPlan> &plans, int samples_each) {
  auto &p = *impl;
  if (!p.prepared) {
    if (p.expired())
      return {};
    p.prepare();
  }
  std::vector<std::optional<Trial>> batch(plans.size());
  std::vector<size_t> fresh;
  for (size_t i = 0; i < plans.size(); ++i) {
    const auto key = encode(plans[i]);
    const auto known = std::find_if(p.trials.begin(), p.trials.end(),
                                    [&](const Trial &trial) { return trial.key == key; });
    if (known == p.trials.end()) {
      fresh.push_back(i);
      continue;
    }
    batch[i] = std::move(*known);
    p.trials.erase(known);
  }
  const auto jobs = static_cast<size_t>(p.compile_jobs);
  for (size_t at = 0; at < fresh.size(); at += jobs) {
    if (p.expired()) {
      for (auto &trial : batch)
        if (trial)
          p.trials.push_back(std::move(*trial));
      return {};
    }
    std::vector<const KernelPlan *> wave;
    for (size_t k = at; k < std::min(at + jobs, fresh.size()); ++k)
      wave.push_back(&plans[fresh[k]]);
    auto built = p.build_all(wave, render);
    for (size_t k = 0; k < wave.size(); ++k)
      batch[fresh[at + k]] = p.check(encode(*wave[k]), *wave[k], std::move(built[k]));
  }
  p.trials.clear();
  for (auto &trial : batch)
    p.trials.push_back(std::move(*trial));
  if (p.expired())
    return {};

  std::vector<const Kernel *> live;
  std::vector<const KernelPlan *> live_plans;
  for (size_t i = 0; i < p.trials.size(); ++i)
    if (p.trials[i].kernel) {
      live.push_back(&*p.trials[i].kernel);
      live_plans.push_back(&plans[i]);
    }
  auto time_once = [&](size_t i) { return test_time ? test_time(*live_plans[i]) : p.time_once(*live[i]); };
  std::vector<size_t> repetitions;
  for (size_t i = 0; i < live.size(); ++i)
    repetitions.push_back(static_cast<size_t>(
        std::clamp(sample_ms / std::max(time_once(i), 1e-6), 1.0, double(max_repetitions))));
  std::vector<std::vector<double>> samples(live.size());
  for (int round = 0; round < samples_each; ++round) {
    if (p.expired())
      return {};
    for (size_t position = 0; position < live.size(); ++position) {
      const size_t i = (position + round) % live.size();
      double total = 0;
      for (size_t r = 0; r < repetitions[i]; ++r)
        total += time_once(i);
      samples[i].push_back(total / double(repetitions[i]));
    }
  }
  std::vector<std::optional<double>> times;
  p.samples.clear();
  size_t next = 0;
  for (const auto &trial : p.trials) {
    p.samples.push_back(trial.kernel ? samples[next++] : std::vector<double>{});
    times.push_back(trial.kernel ? std::optional<double>(median(p.samples.back())) : std::nullopt);
  }
  return times;
}

Bench::Verdict Bench::check(const KernelPlan &plan) {
  auto &p = *impl;
  if (p.expired())
    return Verdict::Expired;
  if (!p.prepared)
    p.prepare();
  if (p.expired())
    return Verdict::Expired;
  Impl::Built built = p.build(plan, render, p.options.native.compile_memory_limit);
  const bool compiled = built.kernel.has_value();
  if (p.check(encode(plan), plan, std::move(built)).kernel)
    return Verdict::Accepted;
  return compiled ? Verdict::Rejected : Verdict::Unbuilt;
}

std::optional<Bench::Confirmation> Bench::confirm(const KernelPlan &requested,
                                                  const KernelPlan &selected) {
  const auto times = time({requested, selected}, confirming_rounds);
  if (times.empty())
    return std::nullopt;
  if (!times[1])
    return Confirmation{false, *times[0], *times[0]};
  const auto &before = impl->samples[0], &after = impl->samples[1];
  const bool faster = *times[1] <= *times[0] * faster_than_requested &&
                      *std::max_element(after.begin(), after.end()) <
                          *std::min_element(before.begin(), before.end());
  return Confirmation{faster, *times[0], *times[1]};
}
}

namespace schedule_search_detail {
static viz::SearchPlan traced_plan(const Bench &bench, const KernelPlan &plan) {
  viz::SearchPlan row;
  for (const auto &stage : plan.stages)
    row.schedules.push_back(schedule_text(stage.schedule));
  const Bench::Trial &trial = bench.trial(plan);
  row.source = trial.source;
  row.rejected = trial.rejected;
  return row;
}

static ScheduleSearch search_kernel(GeneratedKernel requested, const CompileOptions &given,
                                    const ScheduleSearchOptions &search, HoldInputs hold_inputs,
                                    std::uint64_t viz_kernel, std::optional<size_t> viz_stage) {
  validate(search);
  if (given.graph)
    reject("options.graph applies only when compiling an expression");
  CompileOptions options = given;
  const Backend backend = requested.backend;
  const Device device = options.device.value_or(
      backend == Backend::CUDA   ? Device::cuda(0)
      : backend == Backend::WGSL ? Device::webgpu(0)
                                 : Device::cpu());
  options.device = device;
  const SumOrder sums = sum_order(requested.schedule, backend);
  ScheduleSearch result;
  if (requested.plan.stages.empty() || requested.bindings.empty() ||
      requested.bindings.back().numel == 0) {
    result.kernel = std::move(requested);
    return result;
  }
  if (device.kind() == Device::Kind::Nerve)
    reject("the search does not measure on Nerve; search on Device::cuda and compile the result on Nerve");
  if (device.kind() == Device::Kind::CUDA && !options.cuda.context)
    options.cuda.context = CudaContext::create(device.ordinal());

  const std::uint64_t traced = viz::search_begin(viz_kernel, viz_stage);
  QuietCapture quiet;
  const auto expired = expiry(search);
  Bench bench(requested, options, expired, search.compile_timeout, std::move(hold_inputs),
              search.compile_jobs);
  const auto selected = [&](const KernelPlan &plan) {
    if (same_schedules(plan, requested.plan))
      return requested;
    GeneratedKernel kernel = bench.render(plan);
    kernel.viz_id = requested.viz_id;
    return kernel;
  };

  const auto key = search.cache_directory.empty() ? std::nullopt
                                                  : cache_key(requested, device, options, search);
  if (key)
    if (const auto record = module_cache::load(search.cache_directory, *key))
      try {
        if (const auto plan = decode(*record, requested.plan, backend, sums)) {
          result.kernel = selected(*plan);
          result.cache_hit = true;
          viz::search_end(traced, 0, 0, 0, 0, 0, true, true);
          return result;
        }
      } catch (const std::exception &) {
      }

  auto selection = beam_search(
      requested.plan, backend, search.beam,
      [&](const std::vector<KernelPlan> &plans) { return bench.measure(plans); }, expired, sums,
      [&](int round, size_t stage, const std::vector<KernelPlan> &plans,
          const std::vector<std::optional<double>> &times, const std::vector<size_t> &kept) {
        if (!traced)
          return;
        const bool interrupted = times.empty();
        std::vector<viz::SearchPlan> rows;
        for (size_t i = 0; i < plans.size(); ++i) {
          if (interrupted && !bench.find(plans[i]))
            continue;
          viz::SearchPlan row = traced_plan(bench, plans[i]);
          if (!interrupted) {
            row.ms = times[i];
            row.kept = std::find(kept.begin(), kept.end(), i) != kept.end();
          }
          rows.push_back(std::move(row));
        }
        if (!rows.empty())
          viz::search_batch(traced, round, stage, std::move(rows),
                            interrupted ? viz::Batch::Interrupted : viz::Batch::Moves);
      });
  // The fastest plan of a batch is the fastest of several noisy times, so it
  // is timed again against the requested plan alone before it is selected.
  if (selection.complete && !same_schedules(selection.plan, requested.plan)) {
    const auto confirmed = bench.confirm(requested.plan, selection.plan);
    if (!confirmed) {
      selection.complete = false;
    } else {
      if (traced) {
        std::vector<viz::SearchPlan> rows{traced_plan(bench, requested.plan),
                                          traced_plan(bench, selection.plan)};
        rows[0].ms = confirmed->requested_ms;
        rows[1].ms = confirmed->selected_ms;
        rows[confirmed->faster ? 1 : 0].kept = true;
        viz::search_batch(traced, selection.rounds, 0, std::move(rows), viz::Batch::Confirms);
      }
      selection.requested_ms = confirmed->requested_ms;
      selection.selected_ms = confirmed->selected_ms;
      if (!confirmed->faster) {
        selection.plan = requested.plan;
        selection.selected_ms = selection.requested_ms;
        for (size_t stage = 0; stage < requested.plan.stages.size(); ++stage)
          selection.paths[stage] = {requested.plan.stages[stage].schedule};
      }
    }
  }
  result.kernel = selected(selection.plan);
  result.requested_ms = selection.requested_ms;
  result.selected_ms = selection.selected_ms;
  result.measured = bench.measured();
  result.rejected = bench.rejected();
  result.rounds = selection.rounds;
  result.complete = selection.complete;
  viz::search_end(traced, result.requested_ms, result.selected_ms, result.measured, result.rejected,
                  result.rounds, result.complete, false);
  if (key && selection.complete && bench.measured())
    module_cache::store_bytes(search.cache_directory, *key, encode(selection.paths));
  return result;
}
}

ScheduleSearch search_schedule(GeneratedKernel requested, const CompileOptions &options,
                               const ScheduleSearchOptions &search) {
  const std::uint64_t traced = requested.viz_id;
  return schedule_search_detail::search_kernel(std::move(requested), options, search, {}, traced, {});
}

void set_compile_search(std::optional<ScheduleSearchOptions> search) {
  if (search)
    validate(*search);
  auto &state = compile_state();
  std::lock_guard lock(state.mutex);
  state.chosen = true;
  state.search = std::move(search);
}

std::optional<ScheduleSearchOptions> compile_search() {
  auto &state = compile_state();
  std::lock_guard lock(state.mutex);
  if (!state.chosen) {
    state.search = beam_from_environment();
    state.chosen = true;
  }
  return state.search;
}

CompileSearchTally compile_search_tally() {
  auto &state = compile_state();
  std::lock_guard lock(state.mutex);
  return state.tally;
}

namespace schedule_search_detail {
static bool checked_once(const GeneratedKernel &kernel, const KernelPlan &plan,
                         const CompileOptions &trial, const ScheduleSearchOptions &search) {
  using Verdict = Bench::Verdict;
  const auto key = search.cache_directory.empty()
                       ? std::nullopt
                       : cache_key(kernel, *trial.device, trial, search);
  const auto record_key =
      key ? std::optional(sha256::text(*key + encode(plan))) : std::nullopt;
  if (record_key)
    if (const auto record = module_cache::load(search.cache_directory, *record_key)) {
      if (*record == check_accepted)
        return true;
      if (*record == check_rejected)
        return false;
    }
  QuietCapture quiet;
  Bench bench(kernel, trial, expiry(search), search.compile_timeout);
  const Verdict verdict = bench.check(plan);
  if ((verdict == Verdict::Accepted || verdict == Verdict::Rejected) && record_key)
    module_cache::store_bytes(search.cache_directory, *record_key,
                              verdict == Verdict::Accepted ? check_accepted : check_rejected);
  return verdict == Verdict::Accepted;
}

// A kernel of several stages is searched a stage at a time, as a program's
// stages are: a whole-kernel trial would recompile and time every stage for
// one stage's move, and a microsecond stage's gain would vanish in the time
// of the rest.
GeneratedKernel search_stages(GeneratedKernel kernel, program_detail::ProgramPlan &stages,
                              CompileOptions trial, const ScheduleSearchOptions &search,
                              const GenerateOptions &generate) {
  search_program(stages, trial, search, kernel.viz_id);
  const SumOrder sums = sum_order(kernel.schedule, kernel.backend);
  KernelPlan plan = kernel.plan;
  for (size_t s = 0; s < plan.stages.size(); ++s) {
    const StageSchedule &chosen = stages.stages[s].kernel.plan.stages[0].schedule;
    if (chosen == plan.stages[s].schedule)
      continue;
    KernelPlan moved = plan;
    moved.stages[s].schedule = chosen;
    moved.stages[s].reason = "schedule search";
    try {
      validate_plan(moved, kernel.backend, sums);
      plan = std::move(moved);
    } catch (const std::invalid_argument &) {
    }
  }
  if (same_schedules(plan, kernel.plan) || !checked_once(kernel, plan, trial, search))
    return kernel;
  GeneratedKernel selected = kernel_detail::render_plan(std::move(plan), generate);
  selected.viz_id = kernel.viz_id;
  viz::replanned(selected);
  return selected;
}

GeneratedKernel search_compiled(GeneratedKernel kernel, CompileOptions &options,
                                const ScheduleSearchOptions &search) {
  if (kernel.backend == Backend::WGSL || unsearched(options))
    return kernel;
  const CompileOptions trial = trial_options(options, kernel.backend);
  if (kernel.plan.stages.size() > 1) {
    GenerateOptions generate;
    generate.backend = kernel.backend;
    generate.kernel_name = kernel.kernel_name;
    generate.x86_abi = kernel.x86_abi;
    generate.schedule = kernel.schedule;
    std::optional<program_detail::ProgramPlan> stages;
    try {
      stages = program_detail::kernel_program(kernel.plan, generate);
    } catch (const std::exception &) {
    }
    if (stages)
      return search_stages(std::move(kernel), *stages, trial, search, generate);
  }
  const KernelPlan requested = kernel.plan;
  ScheduleSearch found = search_schedule(std::move(kernel), trial, search);
  count(found);
  if (!same_schedules(found.kernel.plan, requested))
    viz::replanned(found.kernel);
  return std::move(found.kernel);
}

void search_program(program_detail::ProgramPlan &plan, CompileOptions &options,
                    const ScheduleSearchOptions &search, std::uint64_t kernel_viz_id) {
  using program_detail::ProgramStage;
  using program_detail::ValueId;
  if (plan.stages.empty() || plan.stages[0].kernel.backend == Backend::WGSL || unsearched(options))
    return;
  CompileOptions trial = trial_options(options, plan.stages[0].kernel.backend);
  // Every trial is a one-stage kernel, which has no scratch to share.
  if (trial.device && trial.device->kind() == Device::Kind::CUDA)
    trial.cuda.reuse_scratch = false;
  std::vector<size_t> producer(plan.values.size(), plan.stages.size());
  for (size_t s = 0; s < plan.stages.size(); ++s)
    for (size_t i = 0; i < plan.stages[s].kernel.bindings.size(); ++i)
      if (plan.stages[s].kernel.bindings[i].role == BufferRole::Output)
        producer[plan.stages[s].binding_values[i]] = s;
  // A stage reads an earlier stage's result through a leaf whose tensor is a
  // placeholder without storage. While a Bound lives, those leaves hold the
  // results instead, so the stage's kernel and every plan rendered from it run
  // on them; it then puts the placeholders back.
  std::vector<std::shared_ptr<const Tensor>> held(plan.values.size());
  std::function<std::shared_ptr<const Tensor>(ValueId)> value;
  struct Bound {
    std::vector<std::pair<IOpPtr, std::shared_ptr<const Tensor>>> placeholders;
    Bound(const ProgramStage &stage, const program_detail::ProgramPlan &plan,
          const std::function<std::shared_ptr<const Tensor>(ValueId)> &value) {
      const GeneratedKernel &kernel = stage.kernel;
      std::vector<std::pair<IOpPtr, std::shared_ptr<const Tensor>>> results;
      for (size_t i = 0; i < kernel.bindings.size(); ++i)
        if (kernel.bindings[i].role == BufferRole::Input && !plan.values[stage.binding_values[i]].input)
          results.emplace_back(kernel.plan.buffer_specs[i].source, value(stage.binding_values[i]));
      placeholders.reserve(results.size());
      for (auto &[leaf, result] : results) {
        placeholders.emplace_back(leaf, leaf->tensor);
        leaf->tensor = std::move(result);
      }
    }
    ~Bound() {
      for (auto &[leaf, placeholder] : placeholders)
        leaf->tensor = std::move(placeholder);
    }
    Bound(const Bound &) = delete;
    Bound &operator=(const Bound &) = delete;
  };
  value = [&](ValueId id) {
    if (!held[id]) {
      if (plan.values[id].input) {
        held[id] = plan.values[id].input;
      } else {
        const ProgramStage &stage = plan.stages.at(producer[id]);
        const Bound bound(stage, plan, value);
        GeneratedKernel kernel = stage.kernel;
        bind_plan_inputs(kernel);
        held[id] = tensor(plan.values[id].shape, Kernel::compile(std::move(kernel), trial).run());
      }
    }
    return held[id];
  };
  QuietCapture quiet;
  for (size_t s = 0; s < plan.stages.size(); ++s) {
    auto &stage = plan.stages[s];
    ScheduleSearch found = search_kernel(
        stage.kernel, trial, search, [&] { return std::make_shared<Bound>(stage, plan, value); },
        kernel_viz_id ? kernel_viz_id : stage.kernel.viz_id,
        kernel_viz_id ? std::optional(s) : std::nullopt);
    bind_plan_inputs(found.kernel);
    count(found);
    if (!same_schedules(found.kernel.plan, stage.kernel.plan))
      stage.kernel = std::move(found.kernel);
  }
}
}
