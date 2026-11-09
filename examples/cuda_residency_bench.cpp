#include "intellect.hpp"
#include "backends/cuda/render.hpp"
#include "support/numeric_cases.hpp"
#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace {
using Clock = std::chrono::steady_clock;
struct Options {
  int device = 0, warmups = 1, samples = 3;
  uint32_t seed = 20261018;
  bool required = false, smoke = false, self_test = false;
  std::string selected, label;
  std::filesystem::path directory;
};
struct Workload {
  NumericCase numeric;
  bool chain = false, reusable = false;
  std::vector<std::string> policies{"baseline"};
};
struct Stage {
  Tensors inputs;
  GeneratedKernel generated;
  HostTensor expected;
  double reference_ms = 0, codegen_ms = 0;
};
struct Lifetime {
  size_t argument, bytes, producer, last_read;
};
struct Sample {
  double wall_ms = 0, check_prepare_ms = 0, check_download_ms = 0, compare_ms = 0;
  CudaTimings times;
};

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
uint32_t number(std::string_view text, uint32_t minimum, uint32_t maximum) {
  uint32_t value = 0;
  auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size() ||
      value < minimum || value > maximum)
    throw std::invalid_argument("invalid numeric argument: " + std::string(text));
  return value;
}
std::ofstream file(const std::filesystem::path &path) {
  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.open(path, std::ios::binary);
  out << std::fixed << std::setprecision(9);
  return out;
}
std::string quoted(const std::string &text) {
  std::string result = "\"";
  for (char c : text) {
    if (c == '"') result += '"';
    result += c;
  }
  return result + '"';
}
void check(std::span<const float> actual, std::span<const float> expected,
           const std::string &name) {
  if (actual.size() != expected.size())
    throw std::runtime_error(name + ": incorrect output size");
  for (size_t i = 0; i < actual.size(); ++i)
    if (!(std::isnan(actual[i]) && std::isnan(expected[i])) &&
        std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(expected[i])) {
      std::ostringstream message;
      message << name << ": bitwise mismatch at " << i << ", actual=0x" << std::hex
              << std::bit_cast<uint32_t>(actual[i]) << ", expected=0x"
              << std::bit_cast<uint32_t>(expected[i]);
      throw std::runtime_error(message.str());
    }
}
void checker_self_test() {
  const auto test = [](std::vector<float> a, std::vector<float> b, bool equal) {
    bool accepted = true;
    try { check(a, b, "checker self-test"); }
    catch (const std::runtime_error &) { accepted = false; }
    if (accepted != equal) throw std::runtime_error("bitwise checker self-test failed");
  };
  test({-0.0f}, {0.0f}, false);
  test({1.0f}, {std::bit_cast<float>(0x3f800001u)}, false);
  test({std::bit_cast<float>(0x7fc00001u)}, {std::bit_cast<float>(0xffc00002u)}, true);
  test({std::numeric_limits<float>::quiet_NaN()}, {1.0f}, false);
  test({}, {0.0f}, false);
  test({-0.0f, std::bit_cast<float>(1u)}, {-0.0f, std::bit_cast<float>(1u)}, true);
}
uint64_t fingerprint(const std::vector<float> &values) {
  uint64_t hash = 14695981039346656037ull;
  for (float value : values) {
    uint32_t bits = std::bit_cast<uint32_t>(value);
    for (int shift = 0; shift < 32; shift += 8) {
      hash ^= (bits >> shift) & 255u;
      hash *= 1099511628211ull;
    }
  }
  return hash;
}
std::vector<Lifetime> lifetimes(const GeneratedKernel &g) {
  std::vector<Lifetime> result;
  for (const auto &b : g.bindings) {
    if (b.role != BufferRole::Scratch || !b.byte_size) continue;
    Lifetime life{b.argument_index, b.byte_size, g.launches.size(), 0};
    for (size_t i = 0; i < g.launches.size(); ++i) {
      const auto &launch = g.launches[i];
      if (launch.destination_buffer == b.argument_index) {
        if (life.producer != g.launches.size())
          throw std::runtime_error("scratch has multiple producers");
        life.producer = life.last_read = i;
      }
      if (std::find(launch.read_buffers.begin(), launch.read_buffers.end(), b.argument_index) !=
          launch.read_buffers.end()) {
        if (life.producer >= i) throw std::runtime_error("scratch read before a prior producer");
        life.last_read = i;
      }
    }
    if (life.producer == g.launches.size()) throw std::runtime_error("scratch has no producer");
    result.push_back(life);
  }
  return result;
}
bool reusable_pair(const std::vector<Lifetime> &lives) {
  for (const auto &a : lives)
    for (const auto &b : lives)
      if (a.last_read < b.producer) return true;
  return false;
}

std::vector<Workload> workloads(const Options &o) {
  HostRandom rng(o.seed);
  std::vector<Workload> cases;
  const int n = o.smoke ? 257 : 65537;
  Hosts point{host_random(rng, {n}), host_random(rng, {n}), host_random(rng, {n})};
  point[0].values[0] = -0.0f;
  point[1].values[0] = 1.0f;
  point[2].values[0] = -0.0f;
  point[0].values[1] = std::bit_cast<float>(0x3f800001u);
  point[1].values[1] = std::bit_cast<float>(0x3f7ffffeu);
  point[2].values[1] = -1.0f;
  point[0].values[2] = std::bit_cast<float>(1u);
  point[1].values[2] = 1.0f;
  point[2].values[2] = -0.0f;
  point[0].values[3] = std::numeric_limits<float>::quiet_NaN();
  cases.push_back({{"elementwise", std::move(point),
      [](const Tensors &t) { return t[0] * t[1] + t[2]; },
      [](const Hosts &h) { return host_binary('+', host_binary('*', h[0], h[1]), h[2]); }}});
  const int m = o.smoke ? 17 : 65, k = o.smoke ? 31 : 129, cols = o.smoke ? 33 : 81;
  cases.push_back({{"matmul-bias", {host_random(rng, {m, k}), host_random(rng, {k, cols}),
                                  host_random(rng, {cols})},
      [](const Tensors &t) { return matmul(t[0], t[1]) + t[2]; },
      [](const Hosts &h) { return host_binary('+', host_matmul(h[0], h[1]), h[2]); }},
      false, false, {"baseline", "fused-scalar", "tile16"}});
  const int rows = o.smoke ? 33 : 257, width = o.smoke ? 65 : 513;
  cases.push_back({{"row-sum", {host_random(rng, {rows, width})},
      [](const Tensors &t) { return sum(t[0], {1}); },
      [](const Hosts &h) { return host_reduce(h[0], ReduceKind::Sum, {1}, false); }},
      false, false, {"baseline", "staged32"}});
  const std::vector<int> shape = o.smoke ? std::vector<int>{5, 7, 9, 11}
                                        : std::vector<int>{17, 19, 23, 29};
  cases.push_back({{"nested-sums", {host_random(rng, shape)},
      [](const Tensors &t) {
        auto a = sum(t[0], {3});
        auto b = sum(a, {2});
        auto c = sum(b, {1});
        return c * tensor(0.5f);
      },
      [](const Hosts &h) {
        auto a = host_reduce(h[0], ReduceKind::Sum, {3}, false);
        auto b = host_reduce(a, ReduceKind::Sum, {2}, false);
        auto c = host_reduce(b, ReduceKind::Sum, {1}, false);
        return host_binary('*', c, host_scalar(0.5f));
      }}, false, true});
  cases.push_back({{"device-chain", {host_random(rng, {rows, width}), host_random(rng, {width})},
      [](const Tensors &t) { return t[0] * t[1] + t[0]; },
      [](const Hosts &h) { return host_binary('+', host_binary('*', h[0], h[1]), h[0]); }}, true});
  return cases;
}
Stage stage(const NumericCase &c, const std::string &policy, const std::string &name) {
  Stage s;
  auto start = Clock::now();
  s.expected = c.ref(c.inputs);
  s.reference_ms = elapsed(start);
  for (const auto &h : c.inputs)
    s.inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
  auto graph = c.build(s.inputs);
  GenerateOptions generate_options{genType::CUDA};
  generate_options.kernel_name = name;
  generate_options.schedule = policy == "baseline" ? ScheduleMode::Baseline : ScheduleMode::Default;
  start = Clock::now();
  s.generated = generate(graph, generate_options);
  size_t tiled = 0, fused = 0, reduced = 0;
  for (auto &p : s.generated.plan.stages) {
    if (p.compute && p.compute != p.value) ++fused;
    if (policy == "tile16" && p.compute && p.compute->op == Op::MATMUL) {
      p.schedule = {ScheduleKind::CudaMatmul, 16, 16, 16};
      p.reason = "explicit strict tile16; fused matmul epilogue";
      ++tiled;
    } else if (policy == "staged32" && p.compute && p.compute->op == Op::REDUCE) {
      p.schedule = {ScheduleKind::CudaReduction, 0, 0, 0, 32, 32};
      p.reason = "explicit strict staged suffix reduction";
      ++reduced;
    } else {
      p.schedule = {};
    }
  }
  auto code = generate_cuda(s.generated.plan, s.generated.kernel_name);
  s.generated.source = std::move(code.source);
  s.generated.launches = std::move(code.launches);
  s.codegen_ms = elapsed(start);
  if (graph->shape != s.expected.shape || s.generated.bindings.back().shape != s.expected.shape)
    throw std::runtime_error(name + ": independent reference shape mismatch");
  if ((policy == "baseline" && fused) || (policy == "fused-scalar" && fused != 1) ||
      (policy == "tile16" && (tiled != 1 || fused != 1)) ||
      (policy == "staged32" && reduced != 1))
    throw std::runtime_error(c.name + "/" + policy + ": requested schedule or fusion was not selected");
  size_t next = 0;
  for (const auto &p : s.generated.plan.stages) {
    if (!checked_numel(p.value->shape)) continue;
    const auto &launch = s.generated.launches.at(next++);
    const auto &a = p.schedule, &b = launch.schedule;
    if (p.destination_buffer != launch.destination_buffer || p.read_buffers != launch.read_buffers ||
        a.kind != b.kind || a.tile_m != b.tile_m || a.tile_n != b.tile_n ||
        a.tile_k != b.tile_k || a.output_block != b.output_block ||
        a.reduction_chunk != b.reduction_chunk)
      throw std::runtime_error(name + ": launch schedule differs from plan");
  }
  if (next != s.generated.launches.size()) throw std::runtime_error(name + ": extra launch");
  return s;
}
std::vector<Stage> stages(const Workload &work, const std::string &policy) {
  std::vector<Stage> result;
  result.push_back(stage(work.numeric, policy, "residency_first"));
  if (work.reusable && !reusable_pair(lifetimes(result.front().generated)))
    throw std::runtime_error("nested-sums has no strictly disjoint scratch lifetimes");
  if (work.chain) {
    NumericCase second{"chain-row-sum", {result.front().expected},
        [](const Tensors &t) { return sum(t[0], {1}); },
        [](const Hosts &h) { return host_reduce(h[0], ReduceKind::Sum, {1}, false); }};
    result.push_back(stage(second, policy, "residency_second"));
  }
  return result;
}
void self_test(const Options &o) {
  checker_self_test();
  for (const auto &work : workloads(o))
    for (const auto &policy : work.policies) {
      auto pipeline = stages(work, policy);
      if (pipeline.empty()) throw std::runtime_error("empty benchmark pipeline");
    }
  std::cout << "Residency benchmark checker and planning self-test passed\n";
}

struct DeviceSetup {
  std::vector<std::vector<CudaDeviceBuffer>> external;
  std::vector<CudaDeviceBuffer> outputs;
  std::vector<std::vector<CudaDeviceInput>> inputs;
  double allocate_ms = 0, upload_ms = 0;
  size_t upload_bytes = 0;
};
DeviceSetup setup(const CudaContext &context, const std::vector<Stage> &pipeline) {
  DeviceSetup d;
  d.external.resize(pipeline.size());
  d.inputs.resize(pipeline.size());
  d.outputs.reserve(pipeline.size());
  auto start = Clock::now();
  for (size_t i = 0; i < pipeline.size(); ++i) {
    const auto &g = pipeline[i].generated;
    d.outputs.push_back(context.allocate(g.bindings.back().shape));
    if (i == 0) {
      d.external[i].reserve(pipeline[i].inputs.size());
      for (const auto &b : g.bindings)
        if (b.role == BufferRole::Input) d.external[i].push_back(context.allocate(b.shape));
    }
  }
  d.allocate_ms = elapsed(start);
  for (size_t i = 0; i < pipeline.size(); ++i) {
    size_t input = 0;
    for (const auto &b : pipeline[i].generated.bindings) {
      if (b.role != BufferRole::Input) continue;
      if (i) {
        if (input || b.shape != pipeline[i - 1].expected.shape)
          throw std::runtime_error("chain must have exactly one matching intermediate input");
        d.inputs[i].push_back({b.argument_index, &d.outputs[i - 1]});
      } else {
        const auto &owners = pipeline[i].inputs;
        auto owner = std::find(owners.begin(), owners.end(), b.input);
        if (owner == owners.end()) throw std::runtime_error("unknown benchmark input owner");
        const float *values = std::get<float *>((*owner)->data);
        start = Clock::now();
        d.external[i][input].upload(std::span<const float>(values, b.numel));
        d.upload_ms += elapsed(start);
        d.upload_bytes += b.byte_size;
        d.inputs[i].push_back({b.argument_index, &d.external[i][input]});
      }
      ++input;
    }
    if (i && input != 1) throw std::runtime_error("chain has missing intermediate input");
  }
  return d;
}
void add(CudaTimings &total, const CudaTimings &t) {
  total.nvrtc_ms += t.nvrtc_ms;
  total.module_load_ms += t.module_load_ms;
  total.allocation_ms += t.allocation_ms;
  total.upload_ms += t.upload_ms;
  total.execution_ms += t.execution_ms;
  total.download_ms += t.download_ms;
}
Sample call(const std::vector<CudaJitKernel> &kernels, const std::vector<Stage> &pipeline,
            DeviceSetup &device, std::vector<std::vector<float>> &host, bool resident) {
  for (auto &values : host)
    std::fill(values.begin(), values.end(), std::numeric_limits<float>::quiet_NaN());
  Sample result;
  auto start = Clock::now();
  if (resident) {
    for (size_t i = 0; i < kernels.size(); ++i) device.outputs[i].upload(host[i]);
    result.check_prepare_ms = elapsed(start);
  }
  start = Clock::now();
  for (size_t i = 0; i < kernels.size(); ++i) {
    if (resident) kernels[i].run_device(device.inputs[i], device.outputs[i]);
    else kernels[i].run_into(host[i]);
  }
  result.wall_ms = elapsed(start);
  for (const auto &k : kernels) add(result.times, k.timings());
  if (resident) {
    if (result.times.upload_ms != 0 || result.times.download_ms != 0)
      throw std::runtime_error("run_device reported implicit transfers");
    start = Clock::now();
    for (size_t i = 0; i < kernels.size(); ++i) device.outputs[i].download(host[i]);
    result.check_download_ms = elapsed(start);
  }
  start = Clock::now();
  for (size_t i = 0; i < kernels.size(); ++i)
    check(host[i], pipeline[i].expected.values, resident ? "resident" : "host");
  result.compare_ms = elapsed(start);
  return result;
}
double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const size_t middle = values.size() / 2;
  return values.size() % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2;
}
Sample medians(const std::vector<Sample> &values) {
  auto get = [&](auto member) {
    std::vector<double> v;
    for (const auto &s : values) v.push_back(member(s));
    return median(std::move(v));
  };
  Sample s;
  s.wall_ms = get([](const auto &v) { return v.wall_ms; });
  s.times.allocation_ms = get([](const auto &v) { return v.times.allocation_ms; });
  s.times.upload_ms = get([](const auto &v) { return v.times.upload_ms; });
  s.times.execution_ms = get([](const auto &v) { return v.times.execution_ms; });
  s.times.download_ms = get([](const auto &v) { return v.times.download_ms; });
  s.check_prepare_ms = get([](const auto &v) { return v.check_prepare_ms; });
  s.check_download_ms = get([](const auto &v) { return v.check_download_ms; });
  s.compare_ms = get([](const auto &v) { return v.compare_ms; });
  return s;
}
void timing_csv(std::ostream &out, const Sample &s) {
  out << s.times.allocation_ms << ',' << s.times.upload_ms << ',' << s.times.execution_ms << ','
      << s.times.download_ms << ',' << s.wall_ms << ',' << s.check_prepare_ms << ','
      << s.check_download_ms << ',' << s.compare_ms;
}
void measure(const Workload &work, const std::string &policy, const std::vector<Stage> &pipeline,
             const CudaContext &context, DeviceSetup &device, const Options &o,
             std::ostream &summary, std::ostream &raw, std::ostream &scratch) {
  for (bool retain : {false, true})
    for (bool share : {false, true}) {
      CudaJitOptions options;
      options.context = context;
      options.reuse_device_buffers = retain;
      options.reuse_scratch = share;
      std::vector<CudaJitKernel> kernels;
      std::vector<std::vector<float>> host;
      for (const auto &p : pipeline) host.emplace_back(p.expected.values.size());
      double compile_ms = 0;
      CudaTimings compile;
      CudaScratchInfo total;
      total.verified_access = true;
      size_t logical_slots = 0;
      for (size_t i = 0; i < pipeline.size(); ++i) {
        const auto &p = pipeline[i];
        auto start = Clock::now();
        kernels.push_back(CudaJitKernel::compile(p.generated, options));
        compile_ms += elapsed(start);
        add(compile, kernels.back().timings());
        if (i) kernels.back().bind_input(device.inputs[i].front().argument_index,
                                        std::span<const float>(host[i - 1]));
        const auto &info = kernels.back().scratch_info();
        const auto lives = lifetimes(p.generated);
        size_t bytes = 0;
        for (const auto &life : lives) bytes += life.bytes;
        if (info.logical_bytes != bytes || info.verified_access != share ||
            (!share && (info.physical_bytes != bytes || info.allocations != lives.size())))
          throw std::runtime_error("scratch_info disagrees with the requested allocation policy");
        if (work.reusable && share &&
            (info.physical_bytes >= bytes || info.allocations >= lives.size()))
          throw std::runtime_error("verified nested-sums did not reuse scratch");
        logical_slots += lives.size();
        total.logical_bytes += info.logical_bytes;
        total.physical_bytes += info.physical_bytes;
        total.allocations += info.allocations;
        total.verified_access = total.verified_access && info.verified_access;
        scratch << work.numeric.name << ',' << policy << ',' << retain << ',' << share << ',' << i
                << ',' << info.logical_bytes << ',' << info.physical_bytes << ',' << lives.size()
                << ',' << info.allocations << ',' << info.verified_access << '\n';
      }
      Sample first[2];
      std::vector<Sample> samples[2];
      const auto checked_call = [&](bool resident) { return call(kernels, pipeline, device, host, resident); };
      for (size_t p = 0; p < 2; ++p) {
        const bool resident = bool((p + size_t(retain) + size_t(share)) % 2);
        first[resident] = checked_call(resident);
      }
      for (size_t i = 0; i < size_t(o.warmups); ++i)
        for (size_t p = 0; p < 2; ++p) checked_call(bool((i + p) % 2));
      for (size_t i = 0; i < size_t(o.samples); ++i)
        for (size_t p = 0; p < 2; ++p) {
          const bool resident = bool((i + p) % 2);
          auto s = checked_call(resident);
          samples[resident].push_back(s);
          raw << work.numeric.name << ',' << policy << ',' << retain << ',' << share << ','
              << (resident ? "resident" : "host") << ',' << i << ',' << p << ',';
          timing_csv(raw, s);
          raw << '\n';
        }
      for (bool resident : {false, true}) {
        std::ostringstream row;
        row << std::fixed << std::setprecision(9) << work.numeric.name << ',' << policy << ','
            << retain << ',' << share << ',' << (resident ? "resident" : "host") << ','
            << o.warmups << ',' << o.samples << ',' << pipeline.size() << ',' << total.logical_bytes
            << ',' << total.physical_bytes << ',' << logical_slots << ',' << total.allocations
            << ',' << total.verified_access << ',' << compile_ms << ',' << compile.nvrtc_ms << ','
            << compile.module_load_ms << ',';
        timing_csv(row, first[resident]);
        row << ',';
        timing_csv(row, medians(samples[resident]));
        row << ",passed\n";
        summary << row.str();
        std::cout << row.str();
      }
    }
}
} // namespace

int main(int argc, char **argv) {
  Options o;
  try {
    for (int i = 1; i < argc; ++i) {
      std::string key = argv[i];
      if (key == "--require") { o.required = true; continue; }
      if (key == "--smoke") { o.smoke = true; continue; }
      if (key == "--self-test") { o.self_test = true; continue; }
      if (key == "--help") {
        std::cout << "usage: cuda_residency_bench [--require] [--smoke] [--self-test]\n"
                     "  [--warmups N] [--samples N] [--seed N] [--device N] [--case NAME]\n"
                     "  [--output-dir NEW_OR_EMPTY_DIRECTORY] [--label TEXT]\n";
        return 0;
      }
      if (i + 1 == argc) throw std::invalid_argument("missing value for " + key);
      const std::string value = argv[++i];
      if (key == "--warmups") o.warmups = number(value, 0, 100);
      else if (key == "--samples") o.samples = number(value, 1, 1000);
      else if (key == "--seed") o.seed = number(value, 0, UINT32_MAX);
      else if (key == "--device") o.device = number(value, 0, INT32_MAX);
      else if (key == "--case") o.selected = value;
      else if (key == "--output-dir") o.directory = value;
      else if (key == "--label") o.label = value;
      else throw std::invalid_argument("unknown argument: " + key);
    }
    auto cases = workloads(o);
    if (!o.selected.empty()) {
      std::erase_if(cases, [&](const auto &w) { return w.numeric.name != o.selected; });
      if (cases.empty()) throw std::invalid_argument("unknown case: " + o.selected);
    }
    if (!o.directory.empty() && std::filesystem::exists(o.directory) &&
        !std::filesystem::is_empty(o.directory))
      throw std::invalid_argument("output directory must be new or empty");
    if (o.self_test) { self_test(o); return 0; }
  } catch (const std::invalid_argument &e) {
    std::cerr << "cuda_residency_bench: " << e.what() << '\n';
    return 2;
  } catch (const std::exception &e) {
    std::cerr << "cuda_residency_bench: " << e.what() << '\n';
    return 1;
  }
  try {
    checker_self_test();
    const auto available = CudaJitKernel::availability(o.device);
    if (!available.available) {
      std::cerr << "CUDA unavailable: " << available.reason << '\n';
      return o.required ? 1 : 77;
    }
    if (o.directory.empty()) {
      const auto stamp = std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::system_clock::now().time_since_epoch()).count();
      o.directory = std::filesystem::path("build") / ("cuda-residency-" + std::to_string(stamp));
    }
    std::filesystem::create_directories(o.directory);
    auto config = file(o.directory / "config.txt");
    config << "format=intellect-cuda-residency-1\nseed=" << o.seed << "\ndevice=" << o.device
           << "\nwarmups=" << o.warmups << "\nsamples=" << o.samples << "\nsmoke=" << o.smoke
           << "\nlabel=" << o.label << "\ncompiler=" <<
#ifdef _MSC_VER
        "MSVC " << _MSC_FULL_VER
#else
        __VERSION__
#endif
           << "\nbuild=" << __DATE__ << ' ' << __TIME__ << "\ncommand=";
    for (int i = 0; i < argc; ++i) config << (i ? " " : "") << quoted(argv[i]);
    config << "\nstrict_host_flags=fp:strict or fno-fast-math,ffp-contract=off\n"
              "nvrtc_flags=--fmad=false --ftz=false --prec-div=true\n"
              "reference=tests/support/reference.hpp\n"
              "pairing=host/resident rotate; retention/sharing false then true\n"
              "compile_scope=one pipeline shared by paired host/resident rows\n"
              "timing=milliseconds; chain execution=sum of per-kernel GPU event intervals\n"
              "resident_wall=public calls only; setup uploads and check transfers excluded\n"
              "checks=poison output uploads and full output downloads outside each resident call; reported separately\n"
              "artifact_scope=standalone format; no existing manifest validator\n";
    auto summary = file(o.directory / "summary.csv");
    auto raw = file(o.directory / "samples.csv");
    auto setup_costs = file(o.directory / "setup.csv");
    auto scratch = file(o.directory / "scratch.csv");
    auto lives_file = file(o.directory / "lifetimes.csv");
    const std::string timing = "allocation_ms,upload_ms,gpu_ms,download_ms,wall_ms,check_prepare_ms,check_download_ms,compare_ms";
    const std::string header = "case,policy,retain_allocations,share_scratch,api,warmups,samples,kernels,"
        "logical_scratch_bytes,physical_scratch_bytes,logical_scratch_slots,physical_scratch_slots,"
        "verified_access,compile_wall_ms,nvrtc_ms,module_load_ms,"
        "first_allocation_ms,first_upload_ms,first_gpu_ms,first_download_ms,first_wall_ms,"
        "first_check_prepare_ms,first_check_download_ms,first_compare_ms," + timing + ",correctness\n";
    summary << header;
    std::cout << header;
    raw << "case,policy,retain_allocations,share_scratch,api,sample,position," << timing << '\n';
    setup_costs << "case,policy,reference_ms,codegen_ms,buffer_allocate_ms,upload_once_ms,upload_once_bytes,"
                   "input_check_download_ms,input_compare_ms\n";
    scratch << "case,policy,retain_allocations,share_scratch,kernel,logical_bytes,physical_bytes,"
               "logical_slots,physical_slots,verified_access\n";
    lives_file << "case,policy,kernel,argument,bytes,producer,last_read\n";
    auto start = Clock::now();
    auto context = CudaContext::create(o.device);
    config << "context_owner_create_ms=" << elapsed(start) << '\n';
    for (const auto &work : workloads(o)) {
      if (!o.selected.empty() && work.numeric.name != o.selected) continue;
      for (const auto &policy : work.policies) {
        auto pipeline = stages(work, policy);
        double reference_ms = 0, codegen_ms = 0;
        for (size_t i = 0; i < pipeline.size(); ++i) {
          const auto &p = pipeline[i];
          reference_ms += p.reference_ms;
          codegen_ms += p.codegen_ms;
          const std::string stem = work.numeric.name + "." + policy + "." + std::to_string(i);
          file(o.directory / (stem + ".cu")) << p.generated.source;
          auto plan = file(o.directory / (stem + ".plan.txt"));
          plan << pretty_print_plan(p.generated.plan);
          for (const auto &b : p.generated.bindings) {
            plan << "arg=" << b.argument_index << " role=" << int(b.role) << " shape=";
            for (int dim : b.shape) plan << dim << ',';
            plan << " bytes=" << b.byte_size;
            if (b.input) {
              auto owner = std::find(p.inputs.begin(), p.inputs.end(), b.input);
              if (owner == p.inputs.end()) throw std::runtime_error("unrecorded input");
              const float *data = std::get<float *>((*owner)->data);
              plan << " input_fnv1a64=" << fingerprint(std::vector<float>(data, data + b.numel));
            }
            plan << '\n';
          }
          for (const auto &l : p.generated.launches)
            plan << l.entry_name << " grid=" << l.grid_x << " block=" << l.block_x
                 << " shared=" << l.shared_bytes << " schedule=" << schedule_name(l.schedule.kind)
                 << " tile=" << l.schedule.tile_m << ',' << l.schedule.tile_n << ',' << l.schedule.tile_k
                 << " output_block=" << l.schedule.output_block
                 << " reduction_chunk=" << l.schedule.reduction_chunk << '\n';
          for (const auto &life : lifetimes(p.generated))
            lives_file << work.numeric.name << ',' << policy << ',' << i << ',' << life.argument
                       << ',' << life.bytes << ',' << life.producer << ',' << life.last_read << '\n';
        }
        auto device = setup(context, pipeline);
        measure(work, policy, pipeline, context, device, o, summary, raw, scratch);
        double download_ms = 0, compare_ms = 0;
        size_t input = 0;
        for (const auto &b : pipeline.front().generated.bindings) {
          if (b.role != BufferRole::Input) continue;
          std::vector<float> values(b.numel);
          start = Clock::now();
          device.external.front()[input++].download(values);
          download_ms += elapsed(start);
          start = Clock::now();
          check(values, std::span<const float>(std::get<float *>(b.input->data), b.numel), "input unchanged");
          compare_ms += elapsed(start);
        }
        setup_costs << work.numeric.name << ',' << policy << ',' << reference_ms << ',' << codegen_ms
                    << ',' << device.allocate_ms << ',' << device.upload_ms << ',' << device.upload_bytes
                    << ',' << download_ms << ',' << compare_ms << '\n';
      }
    }
    std::cerr << "Residency benchmark passed; artifacts: " << o.directory.string() << '\n';
  } catch (const std::exception &e) {
    std::cerr << "cuda_residency_bench: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
