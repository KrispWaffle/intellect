// Times the two C forms of the bf16 load on SmolLM2-1.7B's decode
// matrix-vector kernels, compiled by clang (#169). src/render/cstyle.cpp
// builds the float from two 16-bit halves; the comment there says that form
// kept the decode kernels at 224 ms per token under GCC 15 -O2, against 284 ms
// for a shift.
//
// Each case is one kernel as Default plans it, sum(W * x, 1) with W bf16
// [out, in] as Hugging Face stores it and x float32 [1, in]: the row-dot
// reduction each SmolLM2 decode stage that reads a weight runs (captured with
// `intellect emit` on benchmarks/2026-11-17-narrow-weights/decode.cpp), where
// a kernel of x @ transpose(W) alone would first copy W transposed into
// float32 scratch. On the 1.7B checkpoint at this program's commit, each of
// decode's 169 stages that loads bf16 has the text of one of these cases'
// stage functions. One weight per layer, random, so a pass streams every
// layer's weights from memory as a decoded token does (the 7800X3D's L3 is
// 96 MB). `halves` compiles the rendered source; `shift`
// compiles it with intellect_bf16's definition replaced by
// `(unsigned int)h << 16`. Both widen exactly, so their outputs must match bit
// for bit.
//
// A sample is one pass over the layers per variant, the order alternating;
// the median pass is reported. Before each pass the output is NaN-poisoned and
// after it must equal the variant's first result, which must match a host
// reference, and the layers must give different outputs. `token` adds the
// cases as one decoded token reads them: 4 attention projections, gate and
// up, the down projection and the tied lm_head.
//   intellect bf16_load.cpp --samples 51 --out pass1.csv
//   intellect bf16_load.cpp --case "q/k/v/o" --layers 2 --samples 1 --threads 1
#include "intellect.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using TensorPtr = std::shared_ptr<Tensor>;

const std::string halves_head = "static inline float intellect_bf16(unsigned short h) {\n";
const std::string shift_body = "static inline float intellect_bf16(unsigned short h) {\n"
                               "  union { unsigned int u; float f; } o;\n"
                               "  o.u = (unsigned int)h << 16;\n"
                               "  return o.f;\n"
                               "}\n";

std::string shifted(std::string source) {
  size_t replaced = 0;
  for (size_t at = source.find(halves_head); at != std::string::npos; at = source.find(halves_head, at + 1)) {
    const size_t end = source.find("\n}\n", at);
    if (end == std::string::npos) throw std::runtime_error("intellect_bf16's definition has no end");
    source.replace(at, end + 3 - at, shift_body);
    ++replaced;
  }
  if (!replaced || source.find("o.s[1] = h") != std::string::npos)
    throw std::runtime_error("the source has no halves form of intellect_bf16 to replace");
  return source;
}

std::uint32_t lcg = 20261122;
float next_uniform(float scale) {
  lcg = lcg * 1664525u + 1013904223u;
  return scale * (float(lcg >> 8) / float(1u << 24) * 2.0f - 1.0f);
}

// bf16 patterns, truncated from uniform floats in [-scale, scale].
TensorPtr bf16_matrix(int rows, int cols, float scale) {
  std::vector<std::uint16_t> bits(size_t(rows) * cols);
  for (auto &b : bits) b = std::uint16_t(std::bit_cast<std::uint32_t>(next_uniform(scale)) >> 16);
  return tensor({rows, cols}, StorageType::BF16, std::move(bits));
}

TensorPtr float_vector(int n, float scale) {
  std::vector<float> v(n);
  for (auto &x : v) x = next_uniform(scale);
  return tensor({1, n}, std::move(v));
}

float widen(std::uint16_t h) { return std::bit_cast<float>(std::uint32_t(h) << 16); }

struct Case {
  std::string name;
  int out, in, layers, per_token;
};

double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
} // namespace

int main(int argc, char **argv) try {
  std::string out_path, only;
  int samples = 51, layers = 24, threads = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--samples") samples = std::stoi(argv[i + 1]);
    else if (o == "--layers") layers = std::stoi(argv[i + 1]);
    else if (o == "--threads") threads = std::stoi(argv[i + 1]);
    else if (o == "--case") only = argv[i + 1];
    else if (o == "--out") out_path = argv[i + 1];
    else throw std::invalid_argument("unknown option " + o);
  }
  if (argc % 2 == 0) throw std::invalid_argument(std::string("option ") + argv[argc - 1] + " has no value");
  if (samples < 1 || layers < 2) throw std::invalid_argument("--samples must be at least 1 and --layers at least 2");
  if (threads) set_cpu_threads(unsigned(threads));

  const std::vector<Case> cases = {
      {"q/k/v/o 2048x2048", 2048, 2048, layers, 4},
      {"gate/up 8192x2048", 8192, 2048, layers, 2},
      {"down 2048x8192", 2048, 8192, layers, 1},
      {"lm_head 49152x2048", 49152, 2048, 2, 0},
  };
  std::ofstream file;
  if (!out_path.empty()) file.open(out_path);
  std::ostream &csv = out_path.empty() ? std::cout : file;
  csv << "case,variant,threads,layers,samples,median_ms,min_ms,max_ms,per_token_ms,plan\n";
  std::map<std::string, double> token;
  int ran = 0;

  for (const Case &c : cases) {
    if (!only.empty() && c.name.find(only) == std::string::npos) continue;
    ++ran;
    const auto started = Clock::now();
    std::vector<TensorPtr> weights;
    for (int l = 0; l < c.layers; ++l) weights.push_back(bf16_matrix(c.out, c.in, 0.05f));
    const TensorPtr x = float_vector(c.in, 1.0f);
    const TensorPtr output = sum(weights[0] * x, {1});
    const GeneratedKernel g = generate(output, GenerateOptions{});
    std::string plan;
    for (const auto &stage : g.plan.stages)
      if (stage.compute) plan += (plan.empty() ? "" : "; ") + schedule_text(stage.schedule);
    size_t weight_index = SIZE_MAX;
    for (const auto &b : g.bindings)
      if (b.role == BufferRole::Input && b.input == weights[0]) weight_index = b.argument_index;
    if (weight_index == SIZE_MAX) throw std::runtime_error(c.name + ": no binding reads the weight");

    // The host reference for the last layer, in double.
    const auto last = std::as_const(*weights.back()).bytes();
    std::vector<std::uint16_t> wbits(size_t(c.out) * c.in);
    std::memcpy(wbits.data(), last.data(), wbits.size() * 2);
    const auto a = std::as_const(*x).values();
    std::vector<double> ref(c.out), bound(c.out);
    for (int r = 0; r < c.out; ++r)
      for (int k = 0; k < c.in; ++k) {
        const double p = double(a[k]) * widen(wbits[size_t(r) * c.in + k]);
        ref[r] += p;
        bound[r] += std::abs(p);
      }

    JitOptions options;
    options.compile_cache_directory.clear();
    struct Variant {
      std::string name;
      JitKernel kernel;
      std::vector<float> first, want;
      std::vector<double> ms;
    };
    GeneratedKernel shift_kernel = g;
    shift_kernel.source = shifted(g.source);
    std::vector<Variant> variants;
    variants.push_back({"halves", JitKernel::compile(g, options), {}, {}, {}});
    variants.push_back({"shift", JitKernel::compile(std::move(shift_kernel), options), {}, {}, {}});
    std::vector<float> out(c.out);
    auto poison = [&] { std::fill(out.begin(), out.end(), std::numeric_limits<float>::quiet_NaN()); };
    auto pass = [&](Variant &v) {
      poison();
      const auto start = Clock::now();
      for (int l = 0; l < c.layers; ++l) {
        v.kernel.bind_input(weight_index, weights[size_t(l)]);
        v.kernel.run_into(out);
      }
      const double ms = ms_since(start);
      if (std::memcmp(out.data(), v.want.data(), out.size() * sizeof(float)) != 0)
        throw std::runtime_error(c.name + ": " + v.name + " changed its output between passes");
      return ms;
    };
    for (Variant &v : variants) {
      poison();
      v.kernel.bind_input(weight_index, weights[0]);
      v.kernel.run_into(out);
      v.first = out;
      poison();
      v.kernel.bind_input(weight_index, weights.back());
      v.kernel.run_into(out);
      v.want = out;
      for (int r = 0; r < c.out; ++r)
        if (!(std::abs(double(v.want[r]) - ref[r]) <= c.in * 0x1p-24 * bound[r] + 1e-6))
          throw std::runtime_error(c.name + ": " + v.name + " output " + std::to_string(r) + " is " +
                                   std::to_string(v.want[r]) + ", host reference " + std::to_string(ref[r]));
      if (v.first == v.want) throw std::runtime_error(c.name + ": " + v.name + " gives one output for every layer");
    }
    if (std::memcmp(variants[0].want.data(), variants[1].want.data(), out.size() * sizeof(float)) != 0 ||
        std::memcmp(variants[0].first.data(), variants[1].first.data(), out.size() * sizeof(float)) != 0)
      throw std::runtime_error(c.name + ": shift and halves give different bits");
    for (Variant &v : variants) pass(v);
    for (int s = 0; s < samples; ++s)
      for (size_t p = 0; p < variants.size(); ++p) {
        Variant &v = variants[(size_t(s) + p) % variants.size()];
        v.ms.push_back(pass(v));
      }
    for (Variant &v : variants) {
      const auto [lo, hi] = std::minmax_element(v.ms.begin(), v.ms.end());
      const double per_layer = median(v.ms) / c.layers;
      const double per_token = per_layer * (c.per_token ? c.per_token * 24 : 1);
      token[v.name] += per_token;
      csv << '"' << c.name << "\"," << v.name << ',' << cpu_threads() << ',' << c.layers << ',' << samples
          << std::fixed << std::setprecision(3) << ',' << median(v.ms) << ',' << *lo << ',' << *hi << ','
          << per_token << std::defaultfloat << ",\"" << plan << '"' << std::endl;
    }
    std::cerr << "# " << c.name << ": " << std::setprecision(3) << ms_since(started) / 1000.0 << " s" << std::endl;
  }
  if (!ran) throw std::invalid_argument("no case matches " + only);
  if (only.empty())
    for (const auto &[name, ms] : token)
      csv << "token," << name << ',' << cpu_threads() << ",24," << samples << ",,,," << std::fixed
          << std::setprecision(3) << ms << std::defaultfloat << ",\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << "bf16_load: " << e.what() << '\n';
  return 1;
}
