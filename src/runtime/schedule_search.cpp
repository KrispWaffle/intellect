#include "runtime/schedule_search.hpp"
#include "runtime/schedule_search_internal.hpp"
#include "cli/source_capture.hpp"
#include "compiler/kernel_internal.hpp"
#include "compiler/moves.hpp"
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
#include <cstring>
#include <numeric>
#include <set>
#include <span>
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
using schedule_search_detail::search_rounds;

namespace {
[[noreturn]] void reject(const std::string &message) {
  throw std::invalid_argument("schedule search: " + message);
}

std::string encode(const StageSchedule &s) {
  std::ostringstream out;
  out << schedule_name(s.kind) << ' ' << s.reduction_chunk;
  if (!s.transforms.empty())
    out << ' ' << transforms_text(s.transforms);
  return out.str();
}

// One line per stage: the plan's identity among plans of one kernel.
std::string encode(const KernelPlan &plan) {
  std::string text;
  for (const auto &stage : plan.stages)
    text += encode(stage.schedule) + '\n';
  return text;
}

// A cache record: this line, then encode(plan). A record without the line was
// written by a search over another set of schedules.
constexpr std::string_view record_format = "intellect-schedule-moves-1\n";

// The schedule a record's line names, or nullopt unless encode() of a
// schedule gives exactly that line.
std::optional<StageSchedule> parse(const std::string &line) {
  std::istringstream fields(line);
  std::string kind, transforms;
  StageSchedule schedule;
  if (!(fields >> kind >> schedule.reduction_chunk))
    return std::nullopt;
  fields >> transforms;
  bool known = false;
  for (auto k : {ScheduleKind::Scalar, ScheduleKind::CudaTreeRow, ScheduleKind::CpuScatter,
                 ScheduleKind::CudaScatter})
    if (schedule_name(k) == kind) {
      schedule.kind = k;
      known = true;
    }
  for (size_t at = 0; known && at < transforms.size();) {
    const size_t end = std::min(transforms.find('+', at), transforms.size());
    const std::string piece = transforms.substr(at, end - at);
    // "name(axis,amount)", accepted only as transforms_text writes it.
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

// The transformations a and b start with in common.
size_t shared_prefix(const StageSchedule &a, const StageSchedule &b) {
  const auto ends = std::mismatch(a.transforms.begin(), a.transforms.end(), b.transforms.begin(),
                                  b.transforms.end());
  return static_cast<size_t>(ends.first - a.transforms.begin());
}

// Whether at most `steps` moves lead from the schedule plan gives `stage` to
// target. Only moves toward the target are followed: one that agrees with it
// further than the schedule it leaves, or, from a schedule the target does
// not start with, a move back. Any other move would have to be undone.
bool reaches(KernelPlan &plan, size_t stage, const StageSchedule &target, Backend backend,
             SumOrder sums, int steps) {
  const StageSchedule own = plan.stages[stage].schedule;
  if (own == target)
    return true;
  if (steps == 0)
    return false;
  const size_t agreed = shared_prefix(own, target);
  const auto toward = [&](const StageSchedule &move) {
    return move == target || shared_prefix(move, target) > agreed ||
           (agreed < own.transforms.size() && move.transforms.size() < own.transforms.size());
  };
  for (auto &move : schedule_moves(plan, stage, backend, sums, toward)) {
    plan.stages[stage].schedule = std::move(move);
    const bool found = reaches(plan, stage, target, backend, sums, steps - 1);
    plan.stages[stage].schedule = own;
    if (found)
      return true;
  }
  return false;
}

// Under the strict sum order a stage whose schedule reorders a sum keeps it:
// schedule_moves gives it no move, and neither the search nor a record may
// start it over from the schedule without transformations, whose sums have
// other bits. Only a plan edited by hand is in that state.
bool frozen(const StagePlan &stage, SumOrder sums) {
  return sums == SumOrder::Strict && reassociates(stage);
}

// The plan a cache record selects, or nullopt unless the search could have
// measured it: each line names the stage's requested schedule or one that
// search_rounds moves reach from it, or from the schedule without
// transformations, where the first round also starts (see beam_search). The
// moves are schedule_moves' under the kernel's sum order, so a record selects
// nothing validate_plan rejects, no schedule built from another vocabulary,
// and no reordered sum for a kernel that keeps its bits.
std::optional<KernelPlan> decode(const std::string &record, KernelPlan plan, Backend backend,
                                 SumOrder sums) {
  if (record.compare(0, record_format.size(), record_format) != 0)
    return std::nullopt;
  std::istringstream lines(record.substr(record_format.size()));
  std::string line;
  for (size_t stage = 0; stage < plan.stages.size(); ++stage) {
    if (!std::getline(lines, line))
      return std::nullopt;
    const StageSchedule requested = plan.stages[stage].schedule;
    if (line == encode(requested))
      continue;
    const auto selected = parse(line);
    if (!selected)
      return std::nullopt;
    bool reached = reaches(plan, stage, *selected, backend, sums, search_rounds);
    if (!reached && !requested.transforms.empty() && !frozen(plan.stages[stage], sums)) {
      plan.stages[stage].schedule = {};
      reached = reaches(plan, stage, *selected, backend, sums, search_rounds);
    }
    if (!reached)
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
    text("intellect-schedule-search-2");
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

// Whether two schedules of one stage add its sums in one order: the order
// follows from the Group amounts, and in a row group from the threads of a
// block. Lanes, blocks, pads and shared chunks leave it alone.
bool same_sum_order(const StageSchedule &a, const StageSchedule &b) {
  auto groups = [](const StageSchedule &s) {
    std::vector<int> amounts;
    for (const Transform &t : s.transforms)
      if (t.kind == TransformKind::Group)
        amounts.push_back(t.amount);
    return amounts;
  };
  return a.kind == b.kind && a.reduction_chunk == b.reduction_chunk && groups(a) == groups(b);
}

// 0 when plan adds every sum in the order requested does, and always under
// the strict sum order. Else 2 n u, for the most terms n that a stage adds in
// another order (see reordered_terms).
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

// Two values no run leaves in place by chance: an element a kernel does not
// write differs between a run into each, so it cannot match one reference.
constexpr std::uint32_t poison[] = {0xdeadbeefu, 0x5eedf00du};
// A timed sample repeats a plan's run until it lasts about this long.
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
                      const Measure &measure, const std::function<bool()> &expired, SumOrder sums,
                      const Observe &observe) {
  std::vector<size_t> order(requested.stages.size());
  std::iota(order.begin(), order.end(), size_t{0});
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return work(requested.stages[a]) > work(requested.stages[b]);
  });
  Selection result{requested};
  std::vector<KernelPlan> kept{requested};
  // The round and stage whose moves are being measured, for observe.
  int round_now = 0;
  size_t stage_now = 0;
  // Every plan a batch held. One that was dropped lost to the plans kept
  // then, so it is not measured again.
  std::set<std::string> tried{encode(requested)};
  // Measures the requested plan, the kept plans and `moved` together and
  // keeps the `beam` fastest. False when the budget ran out: the batch is
  // dropped and the selection so far stands.
  auto keep_fastest = [&](std::span<KernelPlan> moved) {
    std::vector<KernelPlan> batch{requested};
    for (const auto &plan : kept)
      if (!same_schedules(plan, requested))
        batch.push_back(plan);
    for (auto &plan : moved)
      batch.push_back(std::move(plan));
    const auto times = expired() ? std::vector<std::optional<double>>{} : measure(batch);
    if (times.empty())
      return false;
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
  // One round: each stage in turn moves every kept plan one step. False when
  // the budget ran out.
  auto run_round = [&](bool first, bool &measured) {
    for (size_t stage : order) {
      stage_now = stage;
      std::vector<KernelPlan> moved;
      auto expand = [&](const KernelPlan &from) {
        for (auto &schedule : schedule_moves(from, stage, backend, sums)) {
          KernelPlan plan = from;
          const StagePlan &asked = requested.stages[stage];
          plan.stages[stage].reason = schedule == asked.schedule ? asked.reason : "schedule search";
          plan.stages[stage].schedule = std::move(schedule);
          if (tried.insert(encode(plan)).second)
            moved.push_back(std::move(plan));
        }
      };
      for (const auto &plan : kept) {
        expand(plan);
        // The first round also starts the stage without transformations,
        // where the seeds are: a requested recipe is one of them or near one,
        // and the scalar stage between two recipes is rarely fast enough to
        // be kept until the next round.
        if (first && !plan.stages[stage].schedule.transforms.empty() &&
            !frozen(plan.stages[stage], sums)) {
          KernelPlan scratch = plan;
          scratch.stages[stage].schedule = {};
          expand(scratch);
        }
      }
      // In batches, so that a budget that runs out among a stage's moves
      // keeps what the batches before found.
      for (size_t at = 0; at < moved.size(); at += batch_moves) {
        if (!keep_fastest(std::span(moved).subspan(at, std::min(batch_moves, moved.size() - at))))
          return false;
        measured = true;
      }
    }
    return true;
  };
  // The requested plan's time over the fastest plan's, after the last round.
  double gain = 1;
  for (int round = 0; round < search_rounds; ++round) {
    round_now = round + 1;
    bool measured = false;
    result.complete = run_round(round == 0, measured);
    result.rounds += measured;
    if (!result.complete || !measured)
      break;
    const double now = result.requested_ms / result.selected_ms;
    if (now < gain * 1.02)
      break;
    gain = now;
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

  // Whether a plan's element agrees with the reference: in every bit, or,
  // for a plan that reorders a sum, within tolerance of the larger of the
  // reference element and the output's largest magnitude. A sum whose terms
  // cancel can round further apart than that; such a plan is rejected.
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
      const double tolerance = reorder_tolerance(
          requested.plan, plan, sum_order(requested.schedule, requested.backend));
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
      // A plan that fails says nothing about the requested kernel.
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
  // live[0] is the requested plan, which prepare() admitted. Each plan
  // repeats by its own time: a batch may hold a plan thousands of times
  // slower than its fastest, and repeating that one as often would spend the
  // budget.
  std::vector<size_t> repetitions;
  for (const Kernel *kernel : live)
    repetitions.push_back(static_cast<size_t>(
        std::clamp(sample_ms / std::max(p.time_once(*kernel), 1e-6), 1.0, double(max_repetitions))));
  std::vector<std::vector<double>> samples(live.size());
  for (int round = 0; round < rounds; ++round) {
    if (p.expired())
      return {};
    // Rotating the order spreads warm-up and frequency drift over the plans.
    for (size_t position = 0; position < live.size(); ++position) {
      const size_t i = (position + round) % live.size();
      double total = 0;
      for (size_t r = 0; r < repetitions[i]; ++r)
        total += p.time_once(*live[i]);
      samples[i].push_back(total / double(repetitions[i]));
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
    reject("options.cuda.tune.enabled would tune every plan again; leave it off");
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
  // element to check a plan against.
  if (requested.plan.stages.empty() || requested.bindings.empty() ||
      requested.bindings.back().numel == 0) {
    result.kernel = std::move(requested);
    return result;
  }
  // One context for the search: its name keys the cache and every plan reads
  // the same device inputs.
  if (device.kind() == Device::Kind::CUDA && !options.cuda.context)
    options.cuda.context = CudaContext::create(device.ordinal());

  // The viewer's "schedule search" step of this kernel lists what follows.
  const std::uint64_t traced = viz::search_begin(requested.viz_id);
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
          viz::search_end(traced, 0, 0, 0, 0, 0, true, true);
          return result;
        }
      } catch (const std::exception &) {
        // A record this build cannot apply is searched again and replaced.
      }

  const auto selection = beam_search(
      requested.plan, backend, search.beam,
      [&](const std::vector<KernelPlan> &plans) { return bench.measure(plans); }, expired, sums,
      [&](int round, size_t stage, const std::vector<KernelPlan> &plans,
          const std::vector<std::optional<double>> &times, const std::vector<size_t> &kept) {
        if (!traced)
          return;
        std::vector<viz::SearchPlan> rows;
        for (size_t i = 0; i < plans.size(); ++i) {
          viz::SearchPlan row;
          for (const auto &planned : plans[i].stages)
            row.schedules.push_back(schedule_text(planned.schedule));
          row.ms = times[i];
          row.kept = std::find(kept.begin(), kept.end(), i) != kept.end();
          rows.push_back(std::move(row));
        }
        viz::search_batch(traced, round, stage, std::move(rows));
      });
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
    module_cache::store_bytes(search.cache_directory, *key,
                              std::string(record_format) + encode(selection.plan));
  return result;
}
