// Compare scheduling, scratch reuse, and host/device-resident execution.
// kernel_analysis [--cuda] [--require]
//                 [--case all|matmul|norm|attention|attention_exp_log_softmax|loss|
//                         embedding|embedding_onehot]
//                 [--size N] [--heads N] [--samples N] [--out DIRECTORY]
#include "intellect.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
using T = std::shared_ptr<Tensor>;
using Clock = std::chrono::steady_clock;
struct Options {
  bool cuda = false, required = false;
  // Below about N=256 CUDA calls are launch-bound, and fewer samples leave
  // schedule differences inside run-to-run noise.
  int size = 256, heads = 1, samples = 100;
  std::string selected = "all";
  std::filesystem::path out;
};
struct Input { std::string name; T tensor; };
struct Workload {
  std::string name;
  T expression;
  std::vector<Input> inputs;
  std::vector<double> expected;
};

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
int number(const std::string &text, int low, int high) {
  int value = 0;
  auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size() || value < low || value > high)
    throw std::invalid_argument("expected integer in [" + std::to_string(low) + "," +
                                std::to_string(high) + "], got " + text);
  return value;
}
void save(const std::filesystem::path &path, const std::string &text) {
  std::ofstream file(path);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  file << text;
  file.close();
}
T input(Workload &w, const std::string &name, std::vector<int> shape) {
  auto t = nn::uniform(std::move(shape), -0.5f, 0.5f);
  w.inputs.push_back({name, t});
  return t;
}

Workload workload(const std::string &name, int n, int heads) {
  nn::manual_seed(42);
  Workload w;
  w.name = name;
  const bool embedding = name == "embedding" || name == "embedding_onehot";
  const bool attention = name == "attention" || name == "attention_exp_log_softmax";
  auto x = input(w, attention ? "query" : embedding ? "table" : "x", {n, n});
  auto a = x->values();
  if (name == "matmul") {
    auto weights = input(w, "weights", {n, n});
    auto bias = input(w, "bias", {n});
    w.expression = matmul(x, weights) + bias;
    w.expected.resize(n * n);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        double value = bias->values()[j];
        for (int k = 0; k < n; ++k)
          value += double(a[i * n + k]) * weights->values()[k * n + j];
        w.expected[i * n + j] = value;
      }
  } else if (name == "norm") {
    auto gain = input(w, "gain", {n}), bias = input(w, "bias", {n});
    auto centered = x - mean(x, {-1}, true);
    w.expression = centered / sqrt(mean(centered * centered, {-1}, true) +
                                  tensor(1e-5f)) * gain + bias;
    w.expected.resize(n * n);
    for (int i = 0; i < n; ++i) {
      double avg = 0, variance = 0;
      for (int j = 0; j < n; ++j) avg += a[i * n + j] / double(n);
      for (int j = 0; j < n; ++j) {
        double centered_value = a[i * n + j] - avg;
        variance += centered_value * centered_value / n;
      }
      for (int j = 0; j < n; ++j)
        w.expected[i * n + j] = (a[i * n + j] - avg) / std::sqrt(variance + 1e-5f) *
                               gain->values()[j] + bias->values()[j];
    }
  } else if (attention) {
    auto keys = input(w, "key", {n, n}), values = input(w, "value", {n, n});
    const int d = n / heads;
    // Splits features into [heads, N, d] as MultiheadAttention splits its
    // projections, so the matmuls are batched over heads.
    auto split = [&](const T &t) {
      return heads == 1 ? t : permute(reshape(t, {n, heads, d}), {1, 0, 2});
    };
    auto mask = where(less(reshape(arange(n), {n, 1}), arange(n)), tensor(-1e9f), tensor(0.0f));
    float scale = std::sqrt(float(d));
    auto scores = matmul(split(x), transpose(split(keys))) / tensor(scale) + mask;
    auto weights = name == "attention" ? nn::softmax(scores) : exp(nn::log_softmax(scores));
    auto heads_out = matmul(weights, split(values));
    w.expression = heads == 1 ? heads_out : reshape(permute(heads_out, {1, 0, 2}), {n, n});
    w.expected.resize(n * n);
    for (int row = 0; row < heads * n; ++row) {
      const int h = row / n, i = row % n;
      std::vector<double> scores_ref(i + 1, 0);
      for (int j = 0; j <= i; ++j)
        for (int k = h * d; k < (h + 1) * d; ++k)
          scores_ref[j] += double(a[i * n + k]) * keys->values()[j * n + k] / scale;
      double highest = *std::max_element(scores_ref.begin(), scores_ref.end());
      double denominator = 0;
      for (double &value : scores_ref) denominator += (value = std::exp(value - highest));
      for (int j = h * d; j < (h + 1) * d; ++j) {
        double value = 0;
        for (int k = 0; k <= i; ++k)
          value += scores_ref[k] / denominator * values->values()[k * n + j];
        w.expected[i * n + j] = value;
      }
    }
  } else if (name == "loss") {
    std::vector<float> labels(n);
    for (int i = 0; i < n; ++i) labels[i] = float(i % n);
    auto y = tensor({n}, labels);
    w.inputs.push_back({"labels", y});
    w.expression = nn::sparse_categorical_crossentropy(x, y);
    double loss = 0;
    for (int i = 0; i < n; ++i) {
      double highest = *std::max_element(a.begin() + i * n, a.begin() + (i + 1) * n);
      double denominator = 0;
      for (int j = 0; j < n; ++j) denominator += std::exp(a[i * n + j] - highest);
      loss += (std::log(denominator) + highest - a[i * n + i]) / n;
    }
    w.expected = {loss};
  } else if (embedding) {
    std::vector<float> ids(n), one_hot(n * n, 0);
    for (int i = 0; i < n; ++i) {
      ids[i] = float(i * i % n);
      one_hot[i * n + i * i % n] = 1;
    }
    T lookup;
    if (name == "embedding") {
      auto tokens = tensor({n}, ids);
      w.inputs.push_back({"ids", tokens});
      lookup = gather(x, tokens);
    } else {
      auto rows = tensor({n, n}, one_hot);
      w.inputs.push_back({"one_hot", rows});
      lookup = matmul(rows, x);
    }
    w.expression = gradients(sum(lookup * lookup), {x})[0];
    w.expected.assign(n * n, 0);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        w.expected[(i * i % n) * n + j] += 2.0 * a[(i * i % n) * n + j];
  } else throw std::invalid_argument("unknown case: " + name);
  return w;
}

// Double-precision host calculations are independent of intellect's graph.
double verify(const std::vector<float> &actual, const std::vector<double> &expected,
              const std::string &what) {
  if (actual.size() != expected.size()) throw std::runtime_error(what + ": reference size mismatch");
  double max_error = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    double error = std::abs(double(actual[i]) - expected[i]);
    if (!std::isfinite(actual[i]) || error > 2e-4 + 2e-4 * std::abs(expected[i]))
      throw std::runtime_error(what + ": reference mismatch at element " + std::to_string(i));
    max_error = std::max(max_error, error);
  }
  return max_error;
}

// Nearest rank.
double percentile(std::vector<double> values, double p) {
  std::sort(values.begin(), values.end());
  return values[static_cast<size_t>(std::ceil(p * values.size())) - 1];
}
struct Measurements {
  // gpu holds CUDA event time for the launch sequence. It excludes host
  // launch overhead and synchronization wake-up, the noisiest parts of wall.
  std::vector<double> wall, gpu;
  double allocation = 0, upload = 0, execution = 0, download = 0;
  double percentile(double p) const { return ::percentile(wall, p); }
};
// One timed call. CUDA paths also accumulate the executor's breakdown, and
// stage-timed paths collect CudaTimings::stage_ms per launch.
struct Path {
  std::function<void()> run;
  const CudaJitKernel *cuda = nullptr;
  Measurements m;
  std::vector<std::vector<double>> stage_ms;
};
// Samples all paths round-robin, rotating which goes first each round. Bursts
// of interference and clock changes then hit every variant alike instead of
// whichever one happened to be measured at the time.
void measure(const std::vector<Path *> &paths, int samples) {
  for (int i = 0; i < 2; ++i)
    for (auto *p : paths) p->run();
  for (int i = 0; i < samples; ++i)
    for (size_t j = 0; j < paths.size(); ++j) {
      auto &p = *paths[(i + j) % paths.size()];
      auto start = Clock::now();
      p.run();
      p.m.wall.push_back(elapsed(start));
      if (!p.cuda) continue;
      const auto &t = p.cuda->timings();
      p.m.allocation += t.allocation_ms / samples;
      p.m.upload += t.upload_ms / samples;
      p.m.execution += t.execution_ms / samples;
      p.m.gpu.push_back(t.execution_ms);
      p.m.download += t.download_ms / samples;
      if (t.stage_ms.empty()) continue;
      if (p.stage_ms.empty()) p.stage_ms.resize(t.stage_ms.size());
      if (p.stage_ms.size() != t.stage_ms.size()) throw std::runtime_error("missing stage timings");
      for (size_t k = 0; k < t.stage_ms.size(); ++k) p.stage_ms[k].push_back(t.stage_ms[k]);
    }
}
void timing(std::ostream &out, const std::string &mode, const Measurements &m, bool cuda) {
  out << mode << " wall ms: min=" << *std::min_element(m.wall.begin(), m.wall.end())
      << " median=" << m.percentile(0.5) << " p95=" << m.percentile(0.95) << '\n';
  if (!cuda) return;
  out << "  GPU execution ms: min=" << *std::min_element(m.gpu.begin(), m.gpu.end())
      << " median=" << percentile(m.gpu, 0.5) << " p95=" << percentile(m.gpu, 0.95) << '\n'
      << "  mean CUDA ms: allocation=" << m.allocation << " upload=" << m.upload
      << " execution=" << m.execution << " download=" << m.download << '\n';
}

struct Lifetime { int producer = -1, last_read = -1; size_t readers = 0; };
struct Memory { size_t inputs = 0, scratch = 0, output = 0, peak_live = 0; };
Memory describe(std::ostream &out, const GeneratedKernel &g, const Workload &w) {
  std::vector<Lifetime> life(g.bindings.size());
  Memory memory;
  for (size_t i = 0; i < g.plan.stages.size(); ++i) {
    const auto &s = g.plan.stages[i];
    auto &destination = life.at(s.destination_buffer);
    destination.producer = int(i);
    for (size_t buffer : s.read_buffers) {
      life.at(buffer).last_read = int(i);
      ++life.at(buffer).readers;
    }
  }
  for (const auto &b : g.bindings) {
    if (b.role == BufferRole::Input) memory.inputs += b.byte_size;
    else if (b.role == BufferRole::Scratch) memory.scratch += b.byte_size;
    else memory.output += b.byte_size;
  }
  for (int i = 0; i < int(g.plan.stages.size()); ++i) {
    size_t live = 0;
    for (const auto &b : g.bindings) {
      const auto &l = life.at(b.argument_index);
      if (b.role == BufferRole::Scratch && l.producer <= i &&
          i <= std::max(l.producer, l.last_read))
        live += b.byte_size;
    }
    memory.peak_live = std::max(memory.peak_live, live);
  }
  out << "Stages=" << g.plan.stages.size() << " CUDA launches=" << g.launches.size()
      << " signature buffers=" << g.bindings.size() << " source bytes=" << g.source.size() << '\n'
      << "Logical bytes: input=" << memory.inputs << " scratch=" << memory.scratch
      << " output=" << memory.output << " peak live scratch=" << memory.peak_live << '\n'
      << "Peak live scratch includes both reads and writes at a stage; it is not an allocation measurement.\n"
      << "Stages: used args include reads and destination; footprint counts each referenced buffer once,\n"
      << "not actual memory traffic.\n";
  for (size_t i = 0; i < g.plan.stages.size(); ++i) {
    const auto &s = g.plan.stages[i];
    // compute identifies a matmul/reduction boundary; elementwise stages
    // intentionally leave it empty and describe their expression in value.
    const auto &operation = s.compute ? s.compute : s.value;
    size_t used = s.read_buffers.size() + 1;
    size_t footprint = g.bindings.at(s.destination_buffer).byte_size;
    out << "  " << i << ' ' << op_to_str(operation->op);
    if (operation != s.value) out << "+" << op_to_str(s.value->op);
    out << " shape=" << shape_to_str(s.value->shape)
        << " schedule=" << schedule_name(s.schedule.kind) << " reads=[";
    for (size_t j = 0; j < s.read_buffers.size(); ++j) {
      out << (j ? "," : "") << s.read_buffers[j];
      footprint += g.bindings.at(s.read_buffers[j]).byte_size;
    }
    out << "] writes=" << s.destination_buffer << " used_args=" << used << '/' << g.bindings.size()
        << " footprint_bytes=" << footprint;
    if (operation->op == Op::REDUCE)
      out << " reduction=" << reduce_kind_to_str(operation->reduction.kind)
          << " axes=" << shape_to_str(operation->reduction.axes);
    if (i < g.launches.size()) {
      const auto &l = g.launches[i];
      out << " launch=" << l.entry_name << " grid=" << l.grid_x << " block=" << l.block_x
          << " outputs=" << l.output_numel << " shared_bytes=" << l.shared_bytes;
      if (l.schedule.kind == ScheduleKind::Scalar) {
        auto threads = uint64_t(l.grid_x) * l.block_x;
        out << " output_threads=" << l.output_numel << '/' << threads;
      }
    }
    out << '\n';
  }
  out << "Buffers: producer/last-read are stage indices; -1 means no stage.\n";
  for (const auto &b : g.bindings) {
    const auto &l = life.at(b.argument_index);
    out << "  " << b.argument_index << ' '
        << (b.role == BufferRole::Input ? "input" : b.role == BufferRole::Scratch ? "scratch" : "output")
        << " shape=" << shape_to_str(b.shape) << " bytes=" << b.byte_size;
    if (b.role == BufferRole::Input) {
      auto found = std::find_if(w.inputs.begin(), w.inputs.end(),
          [&](const Input &input) { return input.tensor == b.input; });
      out << " name=" << (found == w.inputs.end() ? "generated_constant" : found->name);
    }
    out << " producer=" << l.producer << " last_read=" << l.last_read
        << " reader_stages=" << l.readers << '\n';
  }
  return memory;
}

struct Stage { size_t index; double median, p95; };
// Returns stages slowest first.
std::vector<Stage> stage_summary(const std::vector<std::vector<double>> &samples) {
  std::vector<Stage> stages;
  for (size_t i = 0; i < samples.size(); ++i)
    stages.push_back({i, percentile(samples[i], 0.5), percentile(samples[i], 0.95)});
  std::stable_sort(stages.begin(), stages.end(),
                   [](const Stage &a, const Stage &b) { return a.median > b.median; });
  return stages;
}
std::string stage_operation(const GeneratedKernel &g, size_t i) {
  const auto &stage = g.plan.stages[i];
  return op_to_str((stage.compute ? stage.compute : stage.value)->op);
}
void stage_report(std::ostream &out, const GeneratedKernel &g, const std::vector<Stage> &stages) {
  double total = 0;
  for (const auto &s : stages) total += s.median;
  out << "Per-stage GPU ms (resident, stage-timed build), slowest first; sum of medians=" << total << '\n';
  for (const auto &s : stages)
    out << "  " << s.index << ' ' << stage_operation(g, s.index) << " launch="
        << g.launches[s.index].entry_name << " median=" << s.median << " p95=" << s.p95
        << " share=" << std::setprecision(1) << 100 * s.median / (total > 0 ? total : 1) << '%'
        << std::setprecision(6) << '\n';
}

// Everything one schedule variant needs to be sampled alongside the others.
// Paths capture references into the variant, so it must not move.
struct Variant {
  std::string name;
  Kernel kernel;
  double compile_ms;
  std::vector<float> result;
  double error = 0;
  Path host, resident, staged;
  // CUDA only. The resident and stage-timed paths share input buffers but
  // write separate outputs, so each path's results are validated on their own.
  std::optional<Kernel> profiled;
  std::vector<CudaDeviceBuffer> buffers;
  std::vector<CudaDeviceInput> inputs;
  std::optional<CudaDeviceBuffer> output, staged_output;
  double setup_ms = 0;
};

std::string label(const Workload &w, const Variant &v, const std::string &path) {
  return w.name + " / " + v.name + " / " + path;
}
// NaN everywhere, so validation catches a path that left its output unwritten.
void poison(CudaDeviceBuffer &output, size_t size) {
  output.upload(std::vector<float>(size, std::numeric_limits<float>::quiet_NaN()));
}
double check_device(const Workload &w, const Variant &v, const CudaDeviceBuffer &output,
                    const std::string &path) {
  std::vector<float> result(v.result.size());
  output.download(result);
  return verify(result, w.expected, label(w, v, path));
}

CompileOptions variant_options(const Options &o, const std::string &variant,
                               const std::optional<CudaContext> &context) {
  CompileOptions options{o.cuda ? Device::cuda(0) : Device::cpu()};
  options.graph = GraphCompileOptions{};
  options.graph->schedule = variant == "baseline" ? ScheduleMode::Baseline
                            : variant == "fast"    ? ScheduleMode::Fast
                                                   : ScheduleMode::Default;
  if (o.cuda) {
    options.cuda.context = context;
    options.cuda.reuse_scratch = variant == "default-reuse";
  }
  return options;
}

void prepare(const Options &o, const Workload &w, Variant &v, const std::optional<CudaContext> &context) {
  v.result = v.kernel.run();
  v.error = verify(v.result, w.expected, label(w, v, "host run()"));
  v.host.run = [&v] { v.kernel.run_into(v.result); };
  // Reset before sampling, so the final check covers the sampled calls.
  std::fill(v.result.begin(), v.result.end(), std::numeric_limits<float>::quiet_NaN());
  if (!o.cuda) return;
  v.host.cuda = &v.kernel.cuda();
  // A second build with an event after each launch, so the event overhead
  // stays out of the whole-call samples.
  auto options = variant_options(o, v.name, context);
  options.cuda.stage_timing = true;
  v.profiled = Kernel::compile(w.expression, options);
  const auto &g = v.kernel.generated();
  if (v.profiled->generated().source != g.source)
    throw std::runtime_error("stage-timed build generated different code");
  v.buffers.reserve(g.bindings.size());
  auto start = Clock::now();
  for (const auto &b : g.bindings) {
    if (b.role != BufferRole::Input) continue;
    v.buffers.push_back(context->allocate(b.shape));
    v.buffers.back().upload(std::span<const float>(std::get<float *>(b.input->data), b.numel));
    v.inputs.push_back({b.argument_index, &v.buffers.back()});
  }
  v.output = context->allocate(g.bindings.back().shape);
  v.staged_output = context->allocate(g.bindings.back().shape);
  v.setup_ms = elapsed(start);
  v.resident.cuda = &v.kernel.cuda();
  v.resident.run = [&v] { v.kernel.cuda().run_device(v.inputs, *v.output); };
  v.staged.cuda = &v.profiled->cuda();
  v.staged.run = [&v] { v.profiled->cuda().run_device(v.inputs, *v.staged_output); };
  // Check each path's first call, then poison again so the final check
  // covers only the sampled calls.
  for (auto [path, output, name] : {std::tuple{&v.resident, &*v.output, "resident run_device()"},
                                    std::tuple{&v.staged, &*v.staged_output, "stage-timed run_device()"}}) {
    poison(*output, v.result.size());
    path->run();
    v.error = std::max(v.error, check_device(w, v, *output, name));
    poison(*output, v.result.size());
  }
}

void report_variant(const Options &o, const Workload &w, Variant &v, const std::string *baseline_source,
                    std::ostream &out, std::ostream &csv, std::ostream &stage_csv) {
  // Validation transfers are outside the timed samples.
  v.error = std::max(v.error, verify(v.result, w.expected, label(w, v, "sampled host run_into()")));
  const auto &g = v.kernel.generated();
  out << "\n=== " << w.name << " / " << v.name << " / " << (o.cuda ? "CUDA" : "CPU") << " ===\n"
      << "Compile wall ms=" << v.compile_ms << " (graph lowering, source generation, compilation, loading)\n";
  if (o.cuda) {
    const auto &t = v.kernel.cuda().timings();
    out << "NVRTC ms=" << t.nvrtc_ms << " module load ms=" << t.module_load_ms << '\n';
  }
  auto memory = describe(out, g, w);
  // Identical code can still time differently; that difference is the noise floor.
  bool same_source = baseline_source && *baseline_source == g.source;
  if (same_source)
    out << "Generated source is identical to baseline"
        << (v.name != "default-reuse" ? "; timing differences from baseline are measurement noise.\n"
                                : "; only scratch storage differs.\n");
  timing(out, "Host run_into()", v.host.m, o.cuda);
  size_t physical_scratch = memory.scratch;
  std::vector<Stage> stages;
  if (o.cuda) {
    const auto &scratch = v.kernel.cuda().scratch_info();
    physical_scratch = scratch.physical_bytes;
    out << "CUDA scratch plan: logical_bytes=" << scratch.logical_bytes
        << " physical_bytes=" << scratch.physical_bytes << " allocations=" << scratch.allocations
        << " verified_access=" << scratch.verified_access << '\n'
        << "Resident buffer setup/upload ms=" << v.setup_ms << " (excluded from samples)\n";
    v.error = std::max(v.error, check_device(w, v, *v.output, "sampled resident run_device()"));
    v.error = std::max(v.error, check_device(w, v, *v.staged_output, "sampled stage-timed run_device()"));
    if (v.resident.m.upload != 0 || v.resident.m.download != 0)
      throw std::runtime_error("resident execution unexpectedly transferred data");
    timing(out, "Device-resident run_device()", v.resident.m, true);
    out << "Host/resident median ratio=" << v.host.m.percentile(0.5) / v.resident.m.percentile(0.5) << '\n';
    stages = stage_summary(v.staged.stage_ms);
    if (stages.size() != g.launches.size()) throw std::runtime_error("missing stage timings");
    stage_report(out, g, stages);
  }
  out << "Reference check passed; max absolute error=" << std::scientific << v.error << std::fixed << '\n';
  csv << w.name << ',' << o.size << ',' << (o.cuda ? "cuda" : "cpu") << ',' << v.name
      << ',' << g.plan.stages.size() << ',' << g.launches.size() << ',' << g.bindings.size()
      << ',' << memory.inputs << ',' << memory.scratch << ',' << memory.peak_live
      << ',' << physical_scratch << ',' << v.compile_ms << ',' << v.host.m.percentile(0.5)
      << ',' << v.host.m.percentile(0.95) << ',';
  if (o.cuda) csv << v.resident.m.percentile(0.5);
  csv << ',';
  if (o.cuda) csv << v.resident.m.percentile(0.95);
  csv << ',';
  if (o.cuda) csv << percentile(v.resident.m.gpu, 0.5);
  csv << ',';
  if (o.cuda) csv << percentile(v.resident.m.gpu, 0.95);
  csv << ',';
  if (!stages.empty()) csv << stages.front().index << ',' << stages.front().median;
  else csv << ',';
  csv << ',' << same_source << ',' << std::scientific << v.error << std::fixed << '\n';
  for (const auto &s : stages)
    stage_csv << w.name << ',' << o.size << ',' << v.name << ',' << s.index << ','
              << stage_operation(g, s.index) << ',' << g.launches[s.index].entry_name << ','
              << s.median << ',' << s.p95 << '\n';
  if (!o.out.empty()) {
    auto stem = w.name + "-" + v.name;
    save(o.out / (stem + (o.cuda ? ".cu" : ".c")), g.source);
    save(o.out / (stem + "-plan.txt"), pretty_print_plan(g.plan));
  }
}

void analyze(const Options &o, const Workload &w, const std::vector<std::string> &names,
             const std::optional<CudaContext> &context,
             std::ostream &out, std::ostream &csv, std::ostream &stage_csv) {
  std::deque<Variant> variants;
  std::vector<Path *> paths;
  for (const auto &name : names) {
    std::cout << "Compiling " << w.name << " / " << name << "..." << std::endl;
    auto start = Clock::now();
    auto kernel = Kernel::compile(w.expression, variant_options(o, name, context));
    auto &v = variants.emplace_back(Variant{name, std::move(kernel), elapsed(start)});
    prepare(o, w, v, context);
    paths.push_back(&v.host);
    if (o.cuda) {
      paths.push_back(&v.resident);
      paths.push_back(&v.staged);
    }
  }
  std::cout << "Sampling " << w.name << "..." << std::endl;
  measure(paths, o.samples);
  for (auto &v : variants)
    report_variant(o, w, v, &v == &variants.front() ? nullptr : &variants.front().kernel.generated().source,
                   out, csv, stage_csv);
}
} // namespace

int main(int argc, char **argv) try {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--cuda") o.cuda = true;
    else if (arg == "--require") o.required = true;
    else if (arg == "--help") {
      std::cout << "usage: kernel_analysis [--cuda] [--require]\n"
                << "                       [--case all|matmul|norm|attention|attention_exp_log_softmax|\n"
                << "                               loss|embedding|embedding_onehot]\n"
                << "                       [--size 2..2048] [--heads N] [--samples 1..1000] [--out DIRECTORY]\n"
                << "Defaults: CPU, all cases, size 256, one head, 100 samples after two warmups.\n"
                << "--heads splits the attention cases into N heads of size/N features each.\n"
                << "Compares Baseline/Default schedules; CUDA also compares scratch reuse,\n"
                << "host transfers versus resident buffers, and per-stage GPU time.\n"
                << "Without a usable GPU, --cuda exits with 77, or 1 with --require.\n"
                << "--out saves report.txt, summary.csv, stages.csv (CUDA), source and stage\n"
                << "plans; generated files at that destination are overwritten.\n";
      return 0;
    } else if ((arg == "--case" || arg == "--size" || arg == "--heads" || arg == "--samples" ||
                arg == "--out") && i + 1 < argc) {
      std::string value = argv[++i];
      if (arg == "--case") o.selected = value;
      else if (arg == "--size") o.size = number(value, 2, 2048);
      else if (arg == "--heads") o.heads = number(value, 1, 2048);
      else if (arg == "--samples") o.samples = number(value, 1, 1000);
      else {
        if (value.empty()) throw std::invalid_argument("--out needs a directory");
        o.out = value;
      }
    } else throw std::invalid_argument("unknown or incomplete argument: " + arg + "; use --help");
  }
  if (o.size % o.heads)
    throw std::invalid_argument("--heads must divide --size");
  const std::vector<std::string> cases{"matmul", "norm", "attention", "attention_exp_log_softmax",
                                       "loss", "embedding", "embedding_onehot"};
  if (o.selected != "all" && std::find(cases.begin(), cases.end(), o.selected) == cases.end())
    throw std::invalid_argument("unknown case: " + o.selected);
  std::optional<CudaContext> context;
  if (o.cuda) {
    auto available = CudaJitKernel::availability();
    if (!available.available) {
      std::cerr << "kernel_analysis: " << available.reason << '\n';
      return o.required ? 1 : 77;
    }
    context = CudaContext::create(0);
  }
  if (!o.out.empty()) std::filesystem::create_directories(o.out);
  std::ostringstream report, csv, stage_csv;
  report << std::fixed << std::setprecision(6);
  csv << std::fixed << std::setprecision(6)
      << "case,size,device,variant,stages,launches,arguments,input_bytes,scratch_bytes,peak_live_scratch_bytes,"
      << "physical_scratch_bytes,compile_ms,host_median_ms,host_p95_ms,resident_median_ms,resident_p95_ms,"
      << "resident_gpu_median_ms,resident_gpu_p95_ms,slowest_stage,slowest_stage_median_ms,source_matches_baseline,max_abs_error\n";
  stage_csv << std::fixed << std::setprecision(6)
            << "case,size,variant,stage,operation,launch,median_ms,p95_ms\n";
  report << "Kernel analysis: N=" << o.size << " heads=" << o.heads << " samples=" << o.samples
         << ", two warmups per path\n"
         << "Forward operations, and the embedding table gradient; size N means NxN\n"
         << "activations/weights, N tokens and N features, and a vocabulary of N.\n"
         << "Wall timings are whole-call measurements, not arithmetic costs or GPU occupancy.\n"
         << "CUDA execution events span all launches and any gaps between them. Compare schedules by\n"
         << "GPU execution medians: wall times add host launch and synchronization jitter.\n"
         << "Host calls compare inputs with their last upload and download output; resident calls exclude both.\n"
         << "Allocation buffers persist across warm calls; scratch reuse shares storage across nonoverlapping lifetimes.\n"
         << "Samples interleave every variant and path round-robin, so interference spreads evenly;\n"
         << "consecutive calls of one path do not share warm caches.\n"
         << "Percentiles use nearest rank; small sample sets and GPU clocks can make comparisons noisy.\n"
         << "Per-stage CUDA times come from a separate build with an event after each launch;\n"
         << "each includes any idle gap while the host issued that launch. CPU has no stage times.\n"
         << "Correctness: independent double host reference, abs/rel tolerance 2e-4.\n";
  if (o.size < 256 || o.samples < 100)
    report << "WARNING: below N=256 or 100 samples, launch overhead and noise can exceed\n"
           << "schedule differences; compare variants only when their gap is well above it.\n";
  const std::vector<std::string> variants = o.cuda
      ? std::vector<std::string>{"baseline", "default", "default-reuse", "fast"}
      : std::vector<std::string>{"baseline", "default"};
  for (const auto &name : cases) {
    if (o.selected != "all" && o.selected != name) continue;
    analyze(o, workload(name, o.size, o.heads), variants, context, report, csv, stage_csv);
  }
  report << "\nAll reference checks passed.\n";
  std::cout << report.str();
  if (!o.out.empty()) {
    save(o.out / "report.txt", report.str());
    save(o.out / "summary.csv", csv.str());
    if (o.cuda) save(o.out / "stages.csv", stage_csv.str());
    std::cout << "Saved reports to " << o.out.string() << '\n';
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << "kernel_analysis: " << e.what() << '\n';
  return 1;
}
