// CUDA scatter sweep (#41): GPU time of scatter_add(expand(0), ids, values, 0)
// for a table of 2^20 elements as [rows, width], across row widths and id
// counts, with the scatter stage forced to Scalar (the per-element kernel on
// main) and to CudaScatter, plus the schedule the planner selects. The ids are
// (i * 7919) % max(1, rows / 3), so narrow tables repeat ids heavily: at 4
// rows every id names row 0. Two extra shapes are a 1-D table of 1,000,000
// with 64 ids and [4, 65536] with 16 ids.
// Samples alternate the two variants. Each sample is one run_batched_into
// batch of about 20 ms; its output is poisoned first and checked bit for bit
// against a host loop. Rows are medians of N samples of GPU-event ms per call.
//   intellect scatter_sweep.cpp [--samples N] > sweep.csv
#include "intellect.hpp"
#include "backends/cuda/render.hpp"
#include <algorithm>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {
double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct Shape { std::vector<int> table; int ids; };

GeneratedKernel forced(GeneratedKernel k, ScheduleKind kind) {
  for (auto &stage : k.plan.stages)
    if (stage.compute && stage.compute->op == Op::SCATTER_ADD) stage.schedule = {kind};
  auto code = generate_cuda(k.plan, k.kernel_name);
  k.source = std::move(code.source);
  k.launches = std::move(code.launches);
  return k;
}
} // namespace

int main(int argc, char **argv) try {
  int samples = 7;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string o = argv[i];
    if (o == "--samples") samples = std::stoi(argv[i + 1]);
    else throw std::invalid_argument("unknown option " + o);
  }
  std::vector<Shape> shapes;
  for (int ids : {16, 64, 256, 1024})
    for (int width = 1; width <= 262144; width *= 2)
      shapes.push_back({{(1 << 20) / width, width}, ids});
  shapes.push_back({{1000000}, 64});
  shapes.push_back({{4, 65536}, 16});
  std::cout << "ids,rows,width,selected,scalar_ms,cuda_scatter_ms,ratio\n";
  for (const auto &s : shapes) {
    const int rows = s.table[0], width = s.table.size() > 1 ? s.table[1] : 1;
    std::vector<float> ids(size_t(s.ids)), values(size_t(s.ids) * width);
    for (int i = 0; i < s.ids; i++) ids[i] = float((i * 7919) % std::max(1, rows / 3));
    std::mt19937 rng(41);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    for (auto &v : values) v = uniform(rng);
    std::vector<int> value_shape{s.ids};
    if (s.table.size() > 1) value_shape.push_back(width);
    std::vector<float> ref(size_t(rows) * width, 0.0f);
    for (int p = 0; p < s.ids; p++)
      for (int c = 0; c < width; c++) {
        float &e = ref[size_t(ids[p]) * width + c];
        e = e + values[size_t(p) * width + c];
      }
    auto out_tensor = scatter_add(expand(tensor(0.0f), s.table), tensor(std::vector<int>{s.ids}, ids),
                                  tensor(value_shape, values));
    auto generated = generate(out_tensor, GenerateOptions{genType::CUDA});
    std::string selected;
    for (const auto &stage : generated.plan.stages)
      if (stage.compute && stage.compute->op == Op::SCATTER_ADD) selected = schedule_name(stage.schedule.kind);
    CudaJitKernel kernels[2] = {CudaJitKernel::compile(forced(generated, ScheduleKind::Scalar)),
                                CudaJitKernel::compile(forced(generated, ScheduleKind::CudaScatter))};
    std::vector<float> out(ref.size());
    auto batch = [&](int v, size_t reps) {
      std::fill(out.begin(), out.end(), std::numeric_limits<float>::quiet_NaN());
      kernels[v].run_batched_into(out, reps);
      if (std::memcmp(out.data(), ref.data(), out.size() * sizeof(float)) != 0)
        throw std::runtime_error("output differs from the host loop");
      return kernels[v].timings().execution_ms / double(reps);
    };
    size_t reps[2];
    for (int v : {0, 1}) reps[v] = std::clamp<size_t>(size_t(20.0 / std::max(batch(v, 1), 1e-4)), 1, 20000);
    std::vector<double> times[2];
    for (int i = 0; i < samples; i++)
      for (int v : {i % 2, 1 - i % 2}) times[v].push_back(batch(v, reps[v]));
    const double a = median(times[0]), b = median(times[1]);
    std::cout << s.ids << ',' << rows << ',' << width << ',' << selected << ',' << std::fixed
              << std::setprecision(4) << a << ',' << b << ',' << std::setprecision(3) << b / a
              << std::endl;
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << "scatter_sweep: " << e.what() << '\n';
  return 1;
}
