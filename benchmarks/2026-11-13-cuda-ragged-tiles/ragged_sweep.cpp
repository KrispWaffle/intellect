// The handwritten CUDA matmul tiles against the same tiles written as loop
// transformations, on outputs the tile does not divide (#93): scalar, tile16
// and tile64, and the recipes shared16 and shared64, which are
// shared_tile(stage, R) for R = 1 and 4. The recipe pads M and N up to a
// multiple of the tile (Pad): a lane past the output stores nothing, and a
// copy into a shared tile past an operand takes its row or column 0. The
// handwritten tile masks the same rows and columns. GPU-event medians of 7
// samples with the variant order rotating, the output of every call compared
// bitwise with the scalar result over two alternating input sets; a variant
// that fails ends the run. The "2d" families multiply rank 2 operands; every
// other family is rank 3.
//   intellect ragged_sweep.cpp --set all --out ragged-pass1.csv
//   python analyze_ragged.py ragged-pass1.csv ragged-pass2.csv
// --set is all, small, edges, large, batched, cited, chunks or smoke. Run it with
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
  using Triples = std::vector<std::tuple<int, int, int>>;
  // Outputs of a few tiles, where the padded part is a large share.
  if (set == "small" || set == "all")
    for (int b : {1, 4, 16})
      for (auto [m, k, n] : Triples{{17, 64, 17}, {33, 64, 33}, {100, 100, 100}, {127, 129, 65},
                                    {65, 97, 81}, {63, 127, 95}, {31, 47, 29}, {23, 37, 19},
                                    {129, 65, 127}, {200, 300, 100}, {7, 13, 11}, {300, 17, 300},
                                    {127, 127, 127}, {127, 65, 129}, {50, 200, 70}, {90, 33, 150}})
        r.push_back({b, m, k, n, b == 1 ? "small-2d" : "small"});
  // M only, N only and both, 1, 8, 17 and 63 past a multiple of 64.
  if (set == "edges" || set == "all")
    for (int base : {256, 512, 1024})
      for (int past : {1, 8, 17, 63}) {
        r.push_back({1, base + past, base, base, "m-2d"});
        r.push_back({1, base, base, base + past, "n-2d"});
        r.push_back({1, base + past, base, base + past, "both-2d"});
      }
  if (set == "large" || set == "all")
    for (auto [m, k, n] : Triples{{520, 500, 517}, {1000, 1000, 1000}, {1030, 512, 1030},
                                  {1000, 64, 1000}, {2000, 2000, 2000}, {1500, 300, 700},
                                  {700, 300, 1500}, {4000, 64, 4000}, {300, 3000, 300},
                                  {777, 777, 777}})
      r.push_back({1, m, k, n, "large-2d"});
  if (set == "batched" || set == "all") {
    for (int h : {4, 12})
      for (int d : {32, 64})
        for (int t : {100, 200, 300, 500, 1000}) {
          r.push_back({h, t, d, t, "qk"});
          r.push_back({h, t, t, d, "pv"});
        }
    for (int b : {2, 8})
      for (auto [m, k, n] : Triples{{520, 500, 517}, {250, 784, 250}, {65, 784, 256}, {64, 784, 250},
                                    {300, 300, 300}, {513, 64, 513}})
        r.push_back({b, m, k, n, "batched"});
  }
  // The ragged shapes that the threshold comments of schedule.cpp and the
  // tables of docs/performance.md cite.
  if (set == "cited" || set == "all") {
    for (auto [m, k, n] : Triples{{127, 65, 129}, {520, 500, 517}, {300, 300, 300}})
      r.push_back({1, m, k, n, "cited-2d"});
    for (auto [b, m, k, n] : std::vector<std::tuple<int, int, int, int>>{
             {8, 127, 127, 127}, {4, 127, 129, 65}, {2, 64, 784, 256}, {16, 300, 17, 300}})
      r.push_back({b, m, k, n, "cited"});
  }
  // A last chunk of 1 step and none, on an output the 16x16 tile divides and
  // on one it does not, and K below one chunk.
  if (set == "chunks" || set == "all") {
    for (int k : {64, 65, 80, 81, 96, 97, 112, 113, 128, 129}) {
      r.push_back({1, 64, k, 80, "chunks-2d"});
      r.push_back({1, 65, k, 81, "chunks-2d"});
    }
    for (int k : {1, 2, 5, 13, 17, 18, 24, 31, 66, 72})
      r.push_back({1, 65, k, 81, "chunks-2d"});
  }
  if (set == "smoke") {
    r.push_back({1, 520, 500, 517, "large-2d"});
    r.push_back({1, 127, 129, 65, "small-2d"});
    r.push_back({1, 1000, 1000, 1000, "large-2d"});
    r.push_back({1, 1025, 1024, 1025, "both-2d"});
    r.push_back({4, 127, 129, 65, "small"});
    r.push_back({12, 500, 64, 500, "qk"});
  }
  return r;
}

// lanes is R of a recipe; 0 for a handwritten tile or the scalar stage.
struct Variant {
  const char *name;
  int tile = 0, lanes = 0;
};
const Variant variants[] = {
    {"scalar"}, {"tile16", 16}, {"tile64", 64}, {"shared16", 0, 1}, {"shared64", 0, 4},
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
    const bool flat = s.family.ends_with("2d");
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
