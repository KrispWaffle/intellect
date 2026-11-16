// Tensor cores against today's 64x64 CUDA matmul tile (#100).
//
// Each case's source is the one Default generates, shared_tile(stage, 4). The
// other variants keep that source's launch, buffers and shared-memory copies
// and replace two pieces: the 16-step product loop becomes warp-level
// mma.sync on the tile already in shared memory, and the 16 per-thread stores
// become the mma accumulator layout's stores. tf32 rounds each operand with
// cvt.rna.tf32.f32 as it reads the tile and runs m16n8k8; tf32_copy rounds
// each element once as it copies it into the tile instead; half rounds each
// operand pair with cvt.rn.f16x2.f32 and runs m16n8k16. All accumulate in
// float32. Inline PTX needs no header, so NVRTC compiles it with the
// runtime's own options.
//
// Times are medians of `samples` batches after one warm-up, the variant order
// rotating each sample, each batch one GPU-event pair around
// run_batched_into. Each variant first runs once per input set through
// run_device into a device output poisoned with NaN, which must come back
// finite; the first case run also checks that a tf32 kernel without its last
// store fails this. Timed batches alternate the two input sets, and each must
// equal that variant's checked output for its set bit for bit. Errors on the
// first input set are against a float64 host reference: every other variant
// must change some of today's bits, and every variant's largest error over
// sum_k |a||b| must stay under 2^-8, which a wrong fragment layout breaks.
// tf32_copy must equal tf32 bit for bit.
//   intellect tc_sweep.cpp --out pass1.csv [--dump DIR]
#include "intellect.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <regex>
#include <span>
#include <string>
#include <vector>

namespace {
using TensorPtr = std::shared_ptr<Tensor>;
using Inputs = std::vector<std::vector<float>>;

struct Case {
  std::string name, tag;
  int b, m, k, n;
  bool transposed;
};

const std::vector<Case> cases = {
    {"matmul 1024^3", "1024", 1, 1024, 1024, 1024, false},
    {"matmul 2048^3", "2048", 1, 2048, 2048, 2048, false},
    {"attention QK^T 12x512x64x512", "qkt", 12, 512, 64, 512, true},
    {"attention PV 12x512x512x64", "pv", 12, 512, 512, 64, false},
};

void matmul64(const Inputs &x, const Case &c, std::vector<double> &out, std::vector<double> &abs_sum) {
  out.assign(size_t(c.b) * c.m * c.n, 0.0);
  abs_sum.assign(out.size(), 0.0);
  for (int p = 0; p < c.b; ++p)
    for (int i = 0; i < c.m; ++i)
      for (int q = 0; q < c.k; ++q) {
        const double a = x[0][(size_t(p) * c.m + i) * c.k + q];
        const size_t row = (size_t(p) * c.m + i) * c.n;
        for (int j = 0; j < c.n; ++j) {
          const double v = a * (c.transposed ? x[1][(size_t(p) * c.n + j) * c.k + q]
                                             : x[1][(size_t(p) * c.k + q) * c.n + j]);
          out[row + j] += v;
          abs_sum[row + j] += std::fabs(v);
        }
      }
}

std::string at(const std::string &s, const std::regex &re, const std::string &what) {
  std::smatch m;
  if (!std::regex_search(s, m, re)) throw std::runtime_error("tile source has no " + what);
  return m[1];
}

enum class Variant { Today, Tf32, Half, Tf32Copy };
constexpr int variants = 4;

std::string tensorize(std::string source, Variant variant, int n) {
  const bool half = variant == Variant::Half;
  if (variant == Variant::Tf32Copy) {
    static const std::regex copy(R"(\(shared \+ (0|1024)\)\[(v\d+)\] = (v\d+);)");
    const std::string rounded = std::regex_replace(source, copy, "(shared + $1)[$2] = __uint_as_float(tf32_($3));");
    if (rounded == source) throw std::runtime_error("tile source copies no operand");
    source = rounded;
  }
  const std::string row = at(source, std::regex(R"(int (i\d+) = \(int\)\(lid / 16ull\);)"), "row digit");
  const std::string col = at(source, std::regex(R"(int (i\d+) = \(int\)\(lid % 16ull\);)"), "column digit");
  const std::string first = at(source, std::regex(R"(\n  output\[(v\d+)\] = )"), "store");
  const size_t loop = source.find("    #pragma unroll 16\n");
  const size_t loop_end = source.find("    __syncthreads();\n  }\n", loop);
  const size_t stores = source.find("\n  float v", loop_end);
  const size_t first_zero = source.find("  float v");
  const size_t zeros_end = source.find("  for (int i", first_zero);
  if (loop == std::string::npos || loop_end == std::string::npos || stores == std::string::npos ||
      zeros_end == std::string::npos)
    throw std::runtime_error("tile source has an unexpected shape");
  const std::string zeros = source.substr(first_zero, zeros_end - first_zero);
  if (std::count(zeros.begin(), zeros.end(), '\n') != 16 || zeros.find("0x00000000u") == std::string::npos)
    throw std::runtime_error("tile source does not start 16 accumulators at 0");
  const std::string products = source.substr(loop, loop_end - loop);
  static const std::regex left_tile_by_step(R"(for \(int (i\d+) = 0; \1 < 16; \1\+\+\) \{\n      int (v\d+) = v\d+ \+ \1;\n      float v\d+ = \(shared \+ 0\)\[\2\];)");
  if (!std::regex_search(products, left_tile_by_step)) throw std::runtime_error("tile source reads its left tile another way");
  const bool skewed_rhs_tile = products.find(" % 16;") != std::string::npos;

  const std::string helpers = std::string(R"(__device__ __forceinline__ unsigned tf32_(float x) {
  unsigned r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return r;
}
// The pair's first element goes to the low half, as an mma fragment wants it.
__device__ __forceinline__ unsigned half2_(float lo, float hi) {
  unsigned r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float lhs_(const float *s, int m, int k) { return s[m * 16 + k]; }
)") + (skewed_rhs_tile ? R"(__device__ __forceinline__ float rhs_(const float *s, int k, int n) {
  return s[1024 + n / 16 * 256 + k * 16 + (n % 16 + k) % 16];
}
)"
              : R"(__device__ __forceinline__ float rhs_(const float *s, int k, int n) { return s[1024 + k * 64 + n]; }
)");
  const std::string cvt = variant == Variant::Tf32Copy ? "__float_as_uint" : "tf32_";
  const std::string body = half ? R"(
    {
      const int m_ = 16 * wm_ + g_, k_ = 2 * t_;
      const unsigned a0 = half2_(lhs_(shared, m_, k_), lhs_(shared, m_, k_ + 1));
      const unsigned a1 = half2_(lhs_(shared, m_ + 8, k_), lhs_(shared, m_ + 8, k_ + 1));
      const unsigned a2 = half2_(lhs_(shared, m_, k_ + 8), lhs_(shared, m_, k_ + 9));
      const unsigned a3 = half2_(lhs_(shared, m_ + 8, k_ + 8), lhs_(shared, m_ + 8, k_ + 9));
      #pragma unroll
      for (int j_ = 0; j_ < 4; ++j_) {
        const int n_ = 32 * wn_ + 8 * j_ + g_;
        const unsigned b0 = half2_(rhs_(shared, k_, n_), rhs_(shared, k_ + 1, n_));
        const unsigned b1 = half2_(rhs_(shared, k_ + 8, n_), rhs_(shared, k_ + 9, n_));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(acc_[j_][0]), "+f"(acc_[j_][1]), "+f"(acc_[j_][2]), "+f"(acc_[j_][3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
)"
                                : R"(
    #pragma unroll
    for (int s_ = 0; s_ < 16; s_ += 8) {
      const int m_ = 16 * wm_ + g_, k_ = s_ + t_;
      const unsigned a0 = )" + cvt + R"((lhs_(shared, m_, k_)), a1 = )" + cvt + R"((lhs_(shared, m_ + 8, k_));
      const unsigned a2 = )" + cvt + R"((lhs_(shared, m_, k_ + 4)), a3 = )" + cvt + R"((lhs_(shared, m_ + 8, k_ + 4));
      #pragma unroll
      for (int j_ = 0; j_ < 4; ++j_) {
        const int n_ = 32 * wn_ + 8 * j_ + g_;
        const unsigned b0 = )" + cvt + R"((rhs_(shared, k_, n_)), b1 = )" + cvt + R"((rhs_(shared, k_ + 4, n_));
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(acc_[j_][0]), "+f"(acc_[j_][1]), "+f"(acc_[j_][2]), "+f"(acc_[j_][3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
)";
  const std::string N = std::to_string(n);
  const std::string store = "\n  {\n    const int origin_ = " + first + " - " + row + " * " + N + " - " + col + R"(;
    #pragma unroll
    for (int j_ = 0; j_ < 4; ++j_) {
      const int at_ = origin_ + (16 * wm_ + g_) * )" + N + R"( + 32 * wn_ + 8 * j_ + 2 * t_;
      output[at_] = acc_[j_][0];
      output[at_ + 1] = acc_[j_][1];
      output[at_ + 8 * )" + N + R"(] = acc_[j_][2];
      output[at_ + 8 * )" + N + R"( + 1] = acc_[j_][3];
    }
  }
}
)";
  const std::string setup = R"(  const int w_ = (int)(lid / 32ull), lane_ = (int)(lid % 32ull);
  const int wm_ = w_ / 2, wn_ = w_ % 2, g_ = lane_ / 4, t_ = lane_ % 4;
  float acc_[4][4] = {};
)";
  return helpers + source.substr(0, first_zero) + setup + source.substr(zeros_end, loop - zeros_end) + body +
         source.substr(loop_end, stores - loop_end) + store;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
} // namespace

int main(int argc, char **argv) try {
  std::string out_path, only, dump;
  int samples = 7;
  double target_ms = 20.0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--samples") samples = std::stoi(argv[i + 1]);
    else if (o == "--target-ms") target_ms = std::stod(argv[i + 1]);
    else if (o == "--case") only = argv[i + 1];
    else if (o == "--out") out_path = argv[i + 1];
    else if (o == "--dump") dump = argv[i + 1];
    else throw std::invalid_argument("unknown option " + o);
  }
  if (!CudaJitKernel::availability(0).available) {
    std::cerr << "no CUDA\n";
    return 77;
  }
  std::ofstream file;
  if (!out_path.empty()) file.open(out_path);
  std::ostream &csv = out_path.empty() ? std::cout : file;
  csv << "case,variant,reps,ms,over_today,tflops,changed,outputs,max_abs_err,max_rel_err,max_scaled_err,"
         "mean_abs_err,plan\n";

  bool rejection_checked = false;
  for (const Case &c : cases) {
    if (!only.empty() && c.tag != only) continue;
    nn::manual_seed(42);
    std::vector<TensorPtr> sets[2];
    Inputs host[2];
    const std::vector<int> left = {c.b, c.m, c.k}, right = c.transposed ? std::vector<int>{c.b, c.n, c.k}
                                                                          : std::vector<int>{c.b, c.k, c.n};
    for (int s : {0, 1})
      for (auto shape : {left, right}) {
        if (c.b == 1) shape.erase(shape.begin());
        sets[s].push_back(nn::uniform(shape, -1.0f, 1.0f));
        auto v = std::as_const(*sets[s].back()).values();
        host[s].emplace_back(v.begin(), v.end());
      }
    const auto build = [&](const std::vector<TensorPtr> &x) {
      return matmul(x[0], c.transposed ? permute(x[1], {0, 2, 1}) : x[1]);
    };
    const GeneratedKernel g = generate(build(sets[0]), GenerateOptions{genType::CUDA});
    std::string plan;
    for (const auto &stage : g.plan.stages)
      if (stage.compute) plan += (plan.empty() ? "" : "; ") + schedule_text(stage.schedule);
    if (plan.find("unroll(") == std::string::npos || plan.find("share(") == std::string::npos ||
        g.plan.stages.size() != 1)
      throw std::runtime_error(c.name + ": Default did not pick one register-tiled stage: " + plan);

    const char *names[] = {"today", "tf32", "half", "tf32_copy"};
    std::vector<CudaJitKernel> kernels;
    kernels.reserve(variants);
    for (int v = 0; v < variants; ++v) {
      GeneratedKernel variant = g;
      if (v) variant.source = tensorize(g.source, Variant(v), c.n);
      if (!dump.empty()) std::ofstream(std::filesystem::path(dump) / (c.tag + "-" + names[v] + ".cu")) << variant.source;
      kernels.push_back(CudaJitKernel::compile(variant));
    }
    const auto bind = [&](CudaJitKernel &k, int set) {
      for (const auto &binding : g.bindings) {
        if (binding.role != BufferRole::Input) continue;
        const auto it = std::find(sets[0].begin(), sets[0].end(), binding.input);
        if (it == sets[0].end()) throw std::runtime_error("unexpected input binding");
        k.bind_input(binding.argument_index, sets[set][size_t(it - sets[0].begin())]);
      }
    };
    const size_t count = g.bindings.back().numel;
    std::vector<float> output(count);
    auto run = [&](int v, int set, size_t reps) {
      bind(kernels[v], set);
      kernels[v].run_batched_into(output, reps);
      return kernels[v].timings().execution_ms / double(reps);
    };
    auto run_poisoned = [&](const CudaJitKernel &k, int set, const std::string &what) {
      const CudaContext context = k.context();
      std::vector<CudaDeviceBuffer> inputs;
      std::vector<CudaDeviceInput> args;
      inputs.reserve(g.bindings.size());
      for (const auto &binding : g.bindings) {
        if (binding.role != BufferRole::Input) continue;
        const auto it = std::find(sets[0].begin(), sets[0].end(), binding.input);
        if (it == sets[0].end()) throw std::runtime_error("unexpected input binding");
        inputs.push_back(context.allocate(binding.shape));
        inputs.back().upload(host[set][size_t(it - sets[0].begin())]);
        args.push_back({binding.argument_index, &inputs.back()});
      }
      CudaDeviceBuffer device = context.allocate(g.bindings.back().shape);
      std::vector<float> got(count, std::numeric_limits<float>::quiet_NaN());
      device.upload(got);
      k.run_device(args, device);
      device.download(got);
      if (!std::all_of(got.begin(), got.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error(c.name + ": " + what + " left an output unwritten or nonfinite");
      return got;
    };
    if (!rejection_checked) {
      rejection_checked = true;
      GeneratedKernel omitted = g;
      omitted.source = tensorize(g.source, Variant::Tf32, c.n);
      const std::string last = "      output[at_ + 8 * " + std::to_string(c.n) + " + 1] = acc_[j_][3];\n";
      const size_t at = omitted.source.find(last);
      if (at == std::string::npos) throw std::runtime_error("tf32 source has no last store");
      omitted.source.erase(at, last.size());
      bool rejected = false;
      try {
        run_poisoned(CudaJitKernel::compile(omitted), 0, "tf32 without its last store");
      } catch (const std::runtime_error &e) {
        rejected = std::string(e.what()).find("unwritten") != std::string::npos;
      }
      if (!rejected) throw std::runtime_error(c.name + ": a kernel that skips a store passed the check");
    }
    std::vector<float> expected[2][variants];
    for (int set : {0, 1})
      for (int v = 0; v < variants; ++v) expected[set][v] = run_poisoned(kernels[v], set, names[v]);

    if (expected[0][int(Variant::Tf32Copy)] != expected[0][int(Variant::Tf32)])
      throw std::runtime_error(c.name + ": tf32_copy differs from tf32");
    std::vector<double> exact, abs_sum;
    matmul64(host[0], c, exact, abs_sum);
    struct Error { size_t changed = 0; double abs = 0, rel = 0, scaled = 0, mean = 0; } err[variants];
    for (int v = 0; v < variants; ++v) {
      const std::vector<float> &got = expected[0][v];
      for (size_t i = 0; i < count; ++i) {
        if (std::memcmp(&got[i], &expected[0][0][i], sizeof(float)) != 0) ++err[v].changed;
        const double e = std::fabs(double(got[i]) - exact[i]);
        err[v].abs = std::max(err[v].abs, e);
        if (exact[i] != 0) err[v].rel = std::max(err[v].rel, e / std::fabs(exact[i]));
        err[v].scaled = std::max(err[v].scaled, e / abs_sum[i]);
        err[v].mean += e / double(count);
      }
      if (v && !err[v].changed) throw std::runtime_error(c.name + ": " + names[v] + " changed no output");
      if (!(err[v].scaled < 1.0 / 256)) throw std::runtime_error(c.name + ": " + names[v] + " is wrong");
    }

    auto batch = [&](int v, int set, size_t reps) {
      const double ms = run(v, set, reps);
      if (std::memcmp(output.data(), expected[set][v].data(), count * sizeof(float)) != 0)
        throw std::runtime_error(std::string("MISMATCH ") + names[v] + " " + c.name);
      return ms;
    };
    double single = std::numeric_limits<double>::infinity();
    for (int v = 0; v < variants; ++v) single = std::min(single, batch(v, 0, 1));
    const size_t reps = std::clamp<size_t>(size_t(target_ms / std::max(single, 1e-4)), 1, 2000);
    std::vector<double> times[variants];
    for (int i = -1; i < samples; ++i)
      for (int p = 0; p < variants; ++p) {
        const int v = (i + 1 + p) % variants;
        const double t = batch(v, (i + 2) % 2, reps);
        if (i >= 0) times[v].push_back(t);
      }
    const double today = median(times[0]);
    for (int v = 0; v < variants; ++v) {
      const double ms = median(times[v]);
      csv << '"' << c.name << "\"," << names[v] << ',' << reps << std::setprecision(6) << ',' << ms
          << std::setprecision(4) << ',' << ms / today << ',' << 2.0 * c.b * c.m * c.n * c.k / ms / 1e9 << ','
          << err[v].changed << ',' << count << std::setprecision(3) << ',' << err[v].abs << ',' << err[v].rel
          << ',' << err[v].scaled << ',' << err[v].mean << ",\"" << plan << '"' << std::endl;
      if (!out_path.empty()) std::cout << c.name << ' ' << names[v] << ' ' << ms << " ms" << std::endl;
    }
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << "tc_sweep: " << e.what() << '\n';
  return 1;
}
