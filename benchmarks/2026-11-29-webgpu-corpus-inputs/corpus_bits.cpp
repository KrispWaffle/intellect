// Run with a build tree's CLI, which compiles this file with that tree's C++
// compiler, so the corpus below draws its inputs the way that tree's tests do:
//   build/<tree>/intellect corpus_bits.cpp margins
//   build/<tree>/intellect corpus_bits.cpp conv conv2d_padded_bias 147
//   build/<tree>/intellect corpus_bits.cpp inputs
#include "intellect.hpp"
#include "backends/webgpu/jit.hpp"
#include "backends/webgpu/runtime_test.hpp"
#include "../../tests/support/numeric_cases.cpp"
#include "../../tests/support/poison.hpp"
#include "../../tests/support/schedule_cases.hpp"
#include <cinttypes>
#include <cstring>
#include <iostream>

static uint32_t bits(float v) { return std::bit_cast<uint32_t>(v); }

static uint64_t fnv(const Hosts &hosts) {
  uint64_t h = 1469598103934665603ull;
  for (const auto &t : hosts)
    for (float v : t.values) h = (h ^ bits(v)) * 1099511628211ull;
  return h;
}

static std::vector<float> gpu(const NumericCase &c, ScheduleMode mode, Device device = Device::webgpu()) {
  Tensors inputs;
  for (const auto &h : c.inputs) inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
  CompileOptions options{device};
  options.graph = GraphCompileOptions{};
  options.graph->schedule = mode;
  return run_poisoned(Kernel::compile(c.build(inputs), options), c.name);
}

// The largest |got - want| over the corpus's allowance 1e-6 + relative * |want|.
// Above 1 fails the plain check in tests/webgpu/hardware_tests.cpp.
static void margins() {
  std::printf("case inputs baseline_margin default_margin worst_index got_bits want_bits\n");
  for (const auto &c : numeric_cases()) {
    const auto want = c.ref(c.inputs).values;
    const float relative = c.calls_math_library ? 1e-4f : 1e-5f;
    std::printf("%s %016" PRIx64, c.name.c_str(), fnv(c.inputs));
    size_t worst_index = 0;
    float worst_got = 0, worst = -1;
    for (ScheduleMode mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      double margin = 0;
      try {
        const auto got = gpu(c, mode);
        for (size_t i = 0; i < want.size() && i < got.size(); ++i) {
          if (!std::isfinite(want[i])) continue;
          const double m = std::fabs(double(got[i]) - want[i]) / (1e-6 + relative * std::fabs(want[i]));
          if (std::isnan(m) || m > margin) margin = std::isnan(m) ? INFINITY : m;
          if (margin > worst) worst = static_cast<float>(margin), worst_index = i, worst_got = got[i];
        }
        std::printf(" %.3f", margin);
      } catch (const std::exception &) {
        std::printf(" threw");
      }
    }
    std::printf(" %zu %08x %08x\n", worst_index, bits(worst_got),
                want.empty() ? 0u : bits(want[worst_index]));
  }
}

// One output of a corpus conv2d with stride 1, padding 1 and a 3x3 kernel, as
// conv2d_padded_bias and conv2d_lanes_8 have: every term, then the sum in each order.
static void conv(const NumericCase &c, size_t index) {
  const HostTensor &x = c.inputs[0], &w = c.inputs[1];
  const HostTensor *bias = c.inputs.size() > 2 ? &c.inputs[2] : nullptr;
  const int ch = x.shape[1], h = x.shape[2], wd = x.shape[3], o = w.shape[0];
  const int z = int(index % wd), y = int(index / wd % h), f = int(index / wd / h % o), b = int(index / wd / h / o);
  std::vector<float> terms;
  for (int k = 0; k < ch; k++)
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) {
        const int ih = y - 1 + i, iw = z - 1 + j;
        const float in = ih < 0 || ih >= h || iw < 0 || iw >= wd ? 0.0f : x.values[((size_t(b) * ch + k) * h + ih) * wd + iw];
        const float wv = w.values[((size_t(f) * ch + k) * 3 + i) * 3 + j];
        volatile float product = in * wv;
        terms.push_back(static_cast<float>(product));
        std::printf("term %2zu  x %12.6f  w %12.6f  x*w %14.6f\n", terms.size() - 1, in, wv, float(product));
      }
  const float b0 = bias ? bias->values[f] : 0.0f;
  float sequential = 0, fused = 0, magnitude = 0, peak = 0;
  double exact = 0;
  size_t t = 0;
  for (int k = 0; k < ch; k++)
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++, t++) {
        const int ih = y - 1 + i, iw = z - 1 + j;
        const float in = ih < 0 || ih >= h || iw < 0 || iw >= wd ? 0.0f : x.values[((size_t(b) * ch + k) * h + ih) * wd + iw];
        const float wv = w.values[((size_t(f) * ch + k) * 3 + i) * 3 + j];
        sequential = sequential + terms[t];
        fused = std::fma(in, wv, fused);
        exact += double(in) * double(wv);
        magnitude += std::fabs(terms[t]);
        peak = std::max(peak, std::fabs(sequential));
      }
  const auto want = c.ref(c.inputs).values.at(index);
  auto row = [](const char *what, float v) { std::printf("%-44s %08x %.6f\n", what, bits(v), v); };
  std::printf("output %zu: batch %d, filter %d, row %d, column %d; bias %.6f\n", index, b, f, y, z, b0);
  row("host reference (the corpus's ref)", want);
  row("sequential float sum + bias", sequential + b0);
  row("sequential fma(x, w, acc) + bias", fused + b0);
  row("double sum of exact products + bias, rounded", static_cast<float>(exact + b0));
  for (ScheduleMode mode : {ScheduleMode::Baseline, ScheduleMode::Default})
    row(mode == ScheduleMode::Baseline ? "webgpu baseline" : "webgpu default", gpu(c, mode).at(index));
#if INTELLECT_ENABLE_CUDA
  for (ScheduleMode mode : {ScheduleMode::Baseline, ScheduleMode::Default})
    row(mode == ScheduleMode::Baseline ? "cuda baseline" : "cuda default", gpu(c, mode, Device::cuda()).at(index));
#endif
  const double n = terms.size() + (bias ? 1 : 0), u = std::ldexp(1.0, -24);
  const double gamma = (n + 1) * u / (1 - (n + 1) * u);
  std::printf("sum |x*w| %.3f, largest partial sum %.3f, |result| %.3f\n", magnitude, peak, std::fabs(want));
  std::printf("|webgpu - reference| %.6g; allowance 1e-6 + 1e-5 * |want| = %.6g; "
              "2 gamma_%g (sum |x*w| + |bias|) = %.6g\n",
              std::fabs(double(gpu(c, ScheduleMode::Baseline).at(index)) - want), 1e-6 + 1e-5 * std::fabs(want),
              n + 1, 2 * gamma * (magnitude + std::fabs(b0)));
  auto abs_inputs = c.inputs, unit_inputs = c.inputs;
  for (auto &hh : abs_inputs)
    for (float &v : hh.values) v = std::fabs(v);
  for (auto &hh : unit_inputs)
    std::fill(hh.values.begin(), hh.values.end(), 1.0f);
  const double counted = c.ref(unit_inputs).values.at(index), summed = c.ref(abs_inputs).values.at(index);
  const double nu = (counted + 1) * u;
  std::printf("the case's references: %g terms, sum of magnitudes %.3f, bound %.6g\n", counted, summed,
              2 * nu / (1 - nu) * summed);
  GenerateOptions options{genType::WGSL};
  options.schedule = ScheduleMode::Baseline;
  Tensors inputs;
  for (const auto &hh : c.inputs) inputs.push_back(std::make_shared<Tensor>(hh.shape, hh.values));
  std::printf("--- baseline WGSL\n%s\n", generate(c.build(inputs), options).source.c_str());
}

// A digest of each case's input bits, to compare the numbers two builds draw.
static void inputs() {
  for (const auto &c : numeric_cases()) std::printf("%s %016" PRIx64 "\n", c.name.c_str(), fnv(c.inputs));
  for (const auto &c : strict_schedule_cases())
    std::printf("%s %016" PRIx64 "\n", c.numeric.name.c_str(), fnv(c.numeric.inputs));
}

int main(int argc, char **argv) {
  webgpu_detail::test::upload_output_before_run(true);
  if (argc > 1 && std::strcmp(argv[1], "inputs") == 0) return inputs(), 0;
  if (argc > 1 && std::strcmp(argv[1], "margins") == 0) return margins(), 0;
  if (argc > 3 && std::strcmp(argv[1], "conv") == 0)
    for (const auto &c : numeric_cases())
      if (c.name == argv[2]) return conv(c, std::stoul(argv[3])), 0;
  std::fprintf(stderr, "usage: corpus_bits.cpp margins | conv CASE INDEX | inputs\n");
  return 2;
}
