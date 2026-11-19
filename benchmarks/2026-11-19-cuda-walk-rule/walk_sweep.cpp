//   intellect walk_sweep.cpp [--samples N] [--chunk K --chunks N] [--reject | --none] > pass.csv
// --chunk K --chunks N runs the shapes whose place in the list is K modulo N;
// --reject runs the walk with its add made a multiply, which must fail;
// --none runs no shape. README.md describes the method.
#include "intellect.hpp"
#include "backends/cuda/render.hpp"
#include "backends/cuda/runtime_test.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Shape {
  std::vector<int> table;
  int axis, ids;
  long long slices() const { return axis == 0 ? 1 : table[0]; }
  int rows() const { return table[size_t(axis)]; }
  long long width() const {
    long long w = 1;
    for (size_t d = size_t(axis) + 1; d < table.size(); d++) w *= table[d];
    return w;
  }
};

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

GeneratedKernel forced(const GeneratedKernel &generated, ScheduleKind kind) {
  GeneratedKernel k = generated;
  for (auto &stage : k.plan.stages)
    if (stage.compute && stage.compute->op == Op::SCATTER_ADD) stage.schedule = {kind};
  auto code = generate_cuda(k.plan, k.kernel_name);
  k.source = std::move(code.source);
  k.launches = std::move(code.launches);
  return k;
}

constexpr long long max_elements = 1 << 23;

std::vector<Shape> first_axis() {
  std::vector<Shape> s;
  for (int width : {1, 2, 3, 4, 5, 6, 7, 8, 12, 16}) {
    std::vector<int> rows;
    for (long long r = 1 << 13; r * width <= max_elements; r *= 2) rows.push_back(int(r));
    for (int vocabulary : {32000, 50257, 128256, 151936})
      if (static_cast<long long>(vocabulary) * width <= max_elements) rows.push_back(vocabulary);
    for (int r : rows)
      for (int ids : {4, 8, 16, 64, 256, 1024, 2048, 4096}) s.push_back({{r, width}, 0, ids});
  }
  return s;
}

std::vector<Shape> later_axes() {
  std::vector<Shape> s;
  for (int slices : {2, 8, 32, 128})
    for (int width : {1, 2, 4, 8, 16})
      for (long long r = 1 << 10; slices * r * width <= max_elements; r *= 4)
        for (int ids : {16, 256, 1024}) s.push_back({{slices, int(r), width}, 1, ids});
  for (int batch : {8, 64})
    for (int vocabulary : {32000, 50257})
      for (int ids : {16, 256, 1024}) s.push_back({{batch, vocabulary}, 1, ids});
  return s;
}
} // namespace

int main(int argc, char **argv) try {
  int samples = 7, chunk = 0, chunks = 1;
  bool reject = false, none = false;
  for (int i = 1; i < argc; i++) {
    const std::string option = argv[i];
    if (option == "--samples" && i + 1 < argc) samples = std::stoi(argv[++i]);
    else if (option == "--chunk" && i + 1 < argc) chunk = std::stoi(argv[++i]);
    else if (option == "--chunks" && i + 1 < argc) chunks = std::stoi(argv[++i]);
    else if (option == "--reject") reject = true;
    else if (option == "--none") none = true;
    else throw std::invalid_argument("unknown option " + option);
  }
  if (chunks < 1 || chunk < 0 || chunk >= chunks) throw std::invalid_argument("need 0 <= chunk < chunks");
  cuda_detail::test::poison_device_memory(true);
  std::printf("S,R,D,axis,ids,selected,kernel,ms\n");
  std::vector<Shape> all = first_axis(), later = later_axes();
  all.insert(all.end(), later.begin(), later.end());
  std::vector<Shape> mine;
  for (size_t i = 0; i < all.size(); i++)
    if (!none && int(i % size_t(chunks)) == chunk) mine.push_back(all[i]);
  for (const Shape &s : mine) {
    const long long slices = s.slices(), width = s.width();
    const int rows = s.rows();
    std::vector<float> ids(size_t(s.ids)), values(size_t(slices * s.ids * width));
    for (int i = 0; i < s.ids; i++) ids[size_t(i)] = float(i * 7919LL % std::max(1, rows / 3));
    for (size_t i = 0; i < values.size(); i++)
      values[i] = float(int(i * 2654435761u % 2001) - 1000) / 997.0f;
    std::vector<float> reference(size_t(slices * rows * width), 0.0f);
    for (int p = 0; p < s.ids; p++)
      for (long long a = 0; a < slices; a++)
        for (long long c = 0; c < width; c++) {
          float &e = reference[size_t((a * rows + (long long)ids[size_t(p)]) * width + c)];
          e = e + values[size_t((a * s.ids + p) * width + c)];
        }
    std::vector<int> value_shape = s.table;
    value_shape[size_t(s.axis)] = s.ids;
    auto out = scatter_add(expand(tensor(0.0f), s.table), tensor(std::vector<int>{s.ids}, ids),
                           tensor(value_shape, values), s.axis);
    const GeneratedKernel generated = generate(out, GenerateOptions{genType::CUDA});
    std::string selected;
    for (const auto &stage : generated.plan.stages)
      if (stage.compute && stage.compute->op == Op::SCATTER_ADD) selected = schedule_name(stage.schedule.kind);

    struct Kernel {
      std::string name;
      CudaJitKernel kernel;
    };
    std::vector<Kernel> kernels;
    kernels.push_back({"scalar", CudaJitKernel::compile(forced(generated, ScheduleKind::Scalar))});
    kernels.push_back({"cuda_scatter", CudaJitKernel::compile(forced(generated, ScheduleKind::CudaScatter))});
    GeneratedKernel walk = forced(generated, ScheduleKind::CudaWalk);
    if (reject) {
      const auto add = walk.source.find("__fadd_rn(");
      if (add == std::string::npos) throw std::runtime_error("the walk has no __fadd_rn");
      walk.source.replace(add, 10, "__fmul_rn(");
    }
    kernels.push_back({"cuda_walk", CudaJitKernel::compile(std::move(walk))});

    const std::string name = std::to_string(slices) + "x" + std::to_string(rows) + "x" + std::to_string(width) +
                             " along axis " + std::to_string(s.axis) + " with " + std::to_string(s.ids) + " ids";
    std::vector<float> got(reference.size());
    auto time = [&](Kernel &k, size_t calls) {
      std::fill(got.begin(), got.end(), std::numeric_limits<float>::quiet_NaN());
      k.kernel.run_batched_into(got, calls);
      if (std::memcmp(got.data(), reference.data(), got.size() * sizeof(float)) != 0)
        throw std::runtime_error(k.name + ": output differs from the host loop for " + name);
      return k.kernel.timings().execution_ms / double(calls);
    };
    std::vector<size_t> calls;
    for (Kernel &k : kernels) {
      time(k, 1);
      calls.push_back(std::clamp<size_t>(size_t(20.0 / std::max(time(k, 3), 1e-4)), 1, 20000));
    }
    std::vector<std::vector<double>> times(kernels.size());
    for (int i = 0; i < samples; i++)
      for (size_t turn = 0; turn < kernels.size(); turn++) {
        const size_t k = (turn + size_t(i)) % kernels.size();
        times[k].push_back(time(kernels[k], calls[k]));
      }
    for (size_t k = 0; k < kernels.size(); k++)
      std::printf("%lld,%d,%lld,%d,%d,%s,%s,%.5f\n", slices, rows, width, s.axis, s.ids, selected.c_str(),
                  kernels[k].name.c_str(), median(times[k]));
    std::fflush(stdout);
  }
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "walk_sweep: %s\n", e.what());
  return 1;
}
