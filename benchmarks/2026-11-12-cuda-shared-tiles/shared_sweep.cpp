// The handwritten CUDA matmul tiles against the same tiles written as loop
// transformations (#93 step 3): scalar, tile16 and tile64, and the recipes
// shared16, shared32 and shared64, which are shared_tile(stage, R) for R = 1,
// 2 and 4: the low 16 rows and the low 16 columns of a tile are a block's
// threads (Local), each thread keeps R x R outputs 16 apart in registers
// (Unroll), and each chunk of 16 steps of K is staged in shared memory (Share). GPU-event medians of 7 samples
// with the variant order rotating, the output of every call compared bitwise
// with the scalar result. A recipe needs 16 R to divide M and N, so it is left
// out of other rows (nan); a variant that fails on a shape it is legal for
// ends the run. The "2d" family multiplies rank 2 operands; every
// other family is rank 3.
//   intellect shared_sweep.cpp --set all --out shared-pass1.csv
//   python analyze_shared.py shared-pass1.csv shared-pass2.csv
// --set is all, attention, square, irregular, table or smoke. Run it with
// nothing else on the GPU; run_gpu_passes.sh holds the machine's GPU lock.
// --view right or left stores that operand transposed and reads it in place
// through transpose (permute for a batch), as attention's QK^T reads K; a
// shape whose view Default copies instead is left out.
#include "intellect.hpp"
#include "backends/cuda/render.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace {
struct Shape { int b, m, k, n; std::string family; };

std::vector<Shape> shapes(const std::string &set) {
  std::vector<Shape> r;
  auto attention = [&](std::vector<int> heads, std::vector<int> dims, std::vector<int> lengths) {
    for (int h : heads) for (int d : dims) for (int t : lengths) {
      r.push_back({h, t, d, t, "qk"});
      r.push_back({h, t, t, d, "pv"});
    }
  };
  if (set == "attention" || set == "all")
    attention({4, 8, 12, 16}, {32, 64, 128}, {32, 64, 128, 256, 512, 1024, 2048});
  if (set == "square" || set == "all")
    for (int b : {1, 2, 4, 8, 16})
      for (int s : {16, 32, 48, 64, 96, 127, 128, 192, 256, 384, 512})
        r.push_back({b, s, s, s, "square"});
  if (set == "irregular" || set == "all")
    for (int b : {1, 2, 4, 8, 16})
      for (auto [m, k, n] : std::vector<std::tuple<int, int, int>>{
               {127, 129, 65}, {63, 127, 95}, {65, 97, 81}, {31, 47, 29}, {23, 37, 19},
               {129, 65, 127}, {200, 300, 100}, {7, 13, 11}, {1, 512, 512}, {512, 512, 1},
               {64, 784, 256}, {300, 17, 300}})
        r.push_back({b, m, k, n, "irregular"});
  if (set == "table" || set == "all")
    for (auto [m, k, n] : std::vector<std::tuple<int, int, int>>{
             {256, 256, 256}, {512, 512, 512}, {1024, 1024, 1024}, {2048, 2048, 2048},
             {1024, 128, 1024}, {4096, 64, 4096}, {512, 1024, 512}, {1024, 4096, 1024}})
      r.push_back({1, m, k, n, "2d"});
  if (set == "smoke") {
    r.push_back({1, 1024, 1024, 1024, "2d"});
    r.push_back({4, 127, 129, 65, "irregular"});
    r.push_back({12, 512, 64, 512, "qk"});
  }
  return r;
}

// lanes is R of a recipe; 0 for a handwritten tile or the scalar stage.
struct Variant {
  const char *name;
  int tile = 0, lanes = 0;
};
const Variant variants[] = {
    {"scalar"}, {"tile16", 16}, {"tile64", 64}, {"shared16", 0, 1}, {"shared32", 0, 2}, {"shared64", 0, 4},
};

// Throws std::invalid_argument when the variant is not legal for the shape.
GeneratedKernel forced(GeneratedKernel g, const Variant &v) {
  int changed = 0;
  for (auto &s : g.plan.stages)
    if (s.compute && s.compute->op == Op::MATMUL) {
      s.schedule = {};
      if (v.tile) s.schedule = StageSchedule{ScheduleKind::CudaMatmul, v.tile, v.tile, 16};
      if (v.lanes) s.schedule = shared_tile(s, v.lanes);
      ++changed;
    }
  if (changed != 1) throw std::runtime_error("expected exactly one matmul stage");
  auto code = generate_cuda(g.plan, g.kernel_name);
  g.source = std::move(code.source);
  g.launches = std::move(code.launches);
  return g;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
} // namespace

int main(int argc, char **argv) {
  std::string set = "all", out_path, view = "none";
  int samples = 7;
  double target_ms = 3.0;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string o = argv[i];
    if (o == "--set") set = argv[i + 1];
    else if (o == "--samples") samples = std::stoi(argv[i + 1]);
    else if (o == "--target-ms") target_ms = std::stod(argv[i + 1]);
    else if (o == "--out") out_path = argv[i + 1];
    else if (o == "--view") view = argv[i + 1];
    else { std::cerr << "unknown option " << o << '\n'; return 2; }
  }
  if (!CudaJitKernel::availability(0).available) { std::cerr << "no CUDA\n"; return 77; }
  std::ofstream file;
  if (!out_path.empty()) file.open(out_path);
  std::ostream &csv = out_path.empty() ? std::cout : file;
  csv << "family,b,m,k,n,reps";
  for (const Variant &v : variants) csv << ',' << v.name << "_ms";
  csv << ",default_reason\n";
  for (const auto &s : shapes(set)) {
    nn::manual_seed(42);
    const bool flat = s.family == "2d";
    // The shapes the operands are stored in: the last two axes swapped under a view.
    std::vector<int> a_shape = flat ? std::vector<int>{s.m, s.k} : std::vector<int>{s.b, s.m, s.k};
    std::vector<int> b_shape = flat ? std::vector<int>{s.k, s.n} : std::vector<int>{s.b, s.k, s.n};
    if (view == "left") std::swap(a_shape[a_shape.size() - 2], a_shape.back());
    if (view == "right") std::swap(b_shape[b_shape.size() - 2], b_shape.back());
    auto a = nn::uniform(a_shape, -1.0f, 1.0f);
    auto b = nn::uniform(b_shape, -1.0f, 1.0f);
    auto turned = [](const std::shared_ptr<Tensor> &t) {
      return t->shape.size() == 3 ? permute(t, {0, 2, 1}) : transpose(t);
    };
    GenerateOptions options{genType::CUDA};
    options.schedule = ScheduleMode::Default;
    GeneratedKernel g = generate(matmul(view == "left" ? turned(a) : a, view == "right" ? turned(b) : b), options);
    if (view != "none" && g.plan.stages.size() != 1) continue;
    std::string reason;
    for (const auto &st : g.plan.stages) if (st.compute && st.compute->op == Op::MATMUL) reason = st.reason;
    std::vector<CudaJitKernel> kernels;
    std::vector<size_t> which; // which[i] is the variant kernels[i] runs
    for (size_t v = 0; v < std::size(variants); ++v) {
      const int tile = 16 * variants[v].lanes;
      if (tile && (s.m % tile || s.n % tile)) continue;
      kernels.push_back(CudaJitKernel::compile(forced(g, variants[v])));
      which.push_back(v);
    }
    // Host poisoning cannot reach the kernel's device output, so each checked
    // call reads the other input set than that kernel's call before it: a call
    // that launches nothing returns the previous set's result and fails.
    const std::shared_ptr<const Tensor> sets[2][2] = {
        {a, b}, {nn::uniform(a_shape, -1.0f, 1.0f), nn::uniform(b_shape, -1.0f, 1.0f)}};
    auto bind = [&](CudaJitKernel &kernel, int set) {
      for (const auto &binding : g.bindings) {
        if (binding.role != BufferRole::Input) continue;
        const int operand = binding.input == a ? 0 : binding.input == b ? 1 : -1;
        if (operand < 0) throw std::runtime_error("unexpected input binding");
        kernel.bind_input(binding.argument_index, sets[set][operand]);
      }
    };
    const size_t count = size_t(s.b) * s.m * s.n;
    std::vector<float> reference[2] = {std::vector<float>(count), std::vector<float>(count)};
    std::vector<float> output(count);
    for (int set : {0, 1}) {
      bind(kernels[0], set);
      kernels[0].run_into(reference[set]);
    }
    if (std::memcmp(reference[0].data(), reference[1].data(), count * sizeof(float)) == 0)
      throw std::runtime_error("both input sets give the same result");
    auto poison = [&] { std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN()); };
    auto check = [&](size_t v, int set) {
      if (std::memcmp(output.data(), reference[set].data(), count * sizeof(float)) != 0) {
        std::cerr << "MISMATCH " << variants[which[v]].name << " b" << s.b << " " << s.m << "x" << s.k << "x" << s.n << '\n';
        std::exit(1);
      }
    };
    double single = std::numeric_limits<double>::infinity();
    for (size_t v = 0; v < kernels.size(); ++v) {
      bind(kernels[v], 0);
      poison();
      kernels[v].run_into(output);
      check(v, 0);
      single = std::min(single, kernels[v].timings().execution_ms);
    }
    const size_t reps = std::clamp<size_t>(size_t(target_ms / std::max(single, 1e-4)), 1, 20000);
    std::vector<std::vector<double>> times(kernels.size());
    for (int i = -1; i < samples; ++i)
      for (size_t p = 0; p < kernels.size(); ++p) {
        const size_t v = (size_t(i + 1) + p) % kernels.size();
        const int set = (i + 2) % 2;
        bind(kernels[v], set);
        poison();
        kernels[v].run_batched_into(output, reps);
        check(v, set);
        if (i >= 0) times[v].push_back(kernels[v].timings().execution_ms / double(reps));
      }
    double t[std::size(variants)];
    std::fill(std::begin(t), std::end(t), std::numeric_limits<double>::quiet_NaN());
    for (size_t i = 0; i < kernels.size(); ++i) t[which[i]] = median(times[i]);
    csv << s.family << ',' << s.b << ',' << s.m << ',' << s.k << ',' << s.n << ',' << reps
        << std::fixed << std::setprecision(5);
    for (double ms : t) csv << ',' << ms;
    csv << ",\"" << reason << "\"\n";
    csv.flush();
    if (!out_path.empty()) {
      std::cout << s.family << " b" << s.b << " " << s.m << "x" << s.k << "x" << s.n << std::setprecision(4);
      for (size_t v = 0; v < std::size(variants); ++v) std::cout << ' ' << variants[v].name << ' ' << t[v];
      std::cout << std::endl;
    }
  }
  return 0;
}
