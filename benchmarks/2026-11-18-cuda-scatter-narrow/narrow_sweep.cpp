//   intellect narrow_sweep.cpp [--samples N] [--reject | --none] > pass.csv
// --reject runs the walk with its add made a multiply, which must fail;
// --none runs no shape. README.md describes the method.
#include "intellect.hpp"
#include "backends/cuda/render.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Shape {
  int rows, width, ids;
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

// The walk as the renderer would write it if it put a select's single-use
// sum inside the select, where nvcc loads the value only for the arm it takes.
std::string sum_in_select(std::string source) {
  const std::regex sum(R"(\n *float (v\d+) = (__fadd_rn\((v\d+), v\d+\));)");
  std::smatch m;
  if (!std::regex_search(source, m, sum)) throw std::runtime_error("the walk has no sum");
  const std::string name = m[1], expression = m[2], current = m[3];
  source.erase(size_t(m.position(0)), size_t(m.length(0)));
  const std::string select = ") ? " + name + " : " + current + ";";
  const size_t at = source.find(select);
  if (at == std::string::npos) throw std::runtime_error("the walk's select is not sum : element");
  source.replace(at, select.size(), ") ? " + expression + " : " + current + ";");
  return source;
}

std::vector<Shape> walk_range() {
  std::vector<Shape> s;
  for (int width : {1, 2, 3, 4, 6, 8, 16})
    for (int rows = 1 << 15; static_cast<long long>(rows) * width <= 1 << 22; rows *= 2)
      for (int ids : {16, 64, 256, 1024}) s.push_back({rows, width, ids});
  return s;
}

std::vector<Shape> outside_rule() {
  std::vector<Shape> s;
  for (int ids : {8, 2048}) {
    s.push_back({1 << 20, 1, ids});
    s.push_back({1 << 19, 2, ids});
  }
  s.push_back({1 << 23, 1, 256});
  s.push_back({1 << 22, 2, 256});
  for (int width : {1, 2}) s.push_back({50257, width, 1024});
  s.push_back({131071, 1, 256});
  s.push_back({200000, 1, 256});
  s.push_back({3 << 17, 2, 256});
  s.push_back({300000, 3, 256});
  return s;
}
} // namespace

int main(int argc, char **argv) try {
  int samples = 7;
  bool reject = false, none = false;
  for (int i = 1; i < argc; i++) {
    const std::string option = argv[i];
    if (option == "--samples" && i + 1 < argc) samples = std::stoi(argv[++i]);
    else if (option == "--reject") reject = true;
    else if (option == "--none") none = true;
    else throw std::invalid_argument("unknown option " + option);
  }
  std::printf("rows,width,ids,selected,kernel,ms\n");
  std::vector<Shape> all = walk_range();
  for (const Shape &s : outside_rule()) all.push_back(s);
  for (const Shape &s : none ? std::vector<Shape>{} : all) {
    std::vector<float> ids(size_t(s.ids)), values(size_t(s.ids) * size_t(s.width));
    for (int i = 0; i < s.ids; i++) ids[size_t(i)] = float(i * 7919LL % std::max(1, s.rows / 3));
    for (size_t i = 0; i < values.size(); i++)
      values[i] = float(int(i * 2654435761u % 2001) - 1000) / 997.0f;
    std::vector<float> reference(size_t(s.rows) * size_t(s.width), 0.0f);
    for (int p = 0; p < s.ids; p++)
      for (int c = 0; c < s.width; c++) {
        float &e = reference[size_t(ids[size_t(p)]) * size_t(s.width) + size_t(c)];
        e = e + values[size_t(p) * size_t(s.width) + size_t(c)];
      }
    auto id_tensor = tensor(std::vector<int>{s.ids}, ids);
    auto value_tensor = tensor(std::vector<int>{s.ids, s.width}, values);
    auto out = scatter_add(expand(tensor(0.0f), {s.rows, s.width}), id_tensor, value_tensor);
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
    if (cuda_walk_columns(*generated.plan.stages.back().compute)) {
      GeneratedKernel walk = forced(generated, ScheduleKind::CudaWalk), in_select = walk;
      in_select.source = sum_in_select(walk.source);
      if (reject) {
        const auto add = walk.source.find("__fadd_rn(");
        if (add == std::string::npos) throw std::runtime_error("the walk has no __fadd_rn");
        walk.source.replace(add, 10, "__fmul_rn(");
      }
      kernels.push_back({"cuda_walk", CudaJitKernel::compile(std::move(walk))});
      kernels.push_back({"walk_sum_in_select", CudaJitKernel::compile(std::move(in_select))});
    }

    std::vector<float> got(reference.size());
    auto check = [&](Kernel &k) {
      const CudaContext context = k.kernel.context();
      std::vector<CudaDeviceBuffer> inputs;
      inputs.reserve(k.kernel.generated().bindings.size());
      std::vector<CudaDeviceInput> args;
      for (const auto &binding : k.kernel.generated().bindings) {
        if (binding.role != BufferRole::Input) continue;
        inputs.push_back(context.allocate(binding.shape));
        inputs.back().upload(binding.input == id_tensor ? ids : values);
        args.push_back({binding.argument_index, &inputs.back()});
      }
      if (inputs.size() != 2) throw std::runtime_error("expected the ids and values as inputs");
      CudaDeviceBuffer device = context.allocate({s.rows, s.width});
      std::fill(got.begin(), got.end(), std::numeric_limits<float>::quiet_NaN());
      device.upload(got);
      k.kernel.run_device(args, device);
      device.download(got);
      if (std::memcmp(got.data(), reference.data(), got.size() * sizeof(float)) != 0)
        throw std::runtime_error(k.name + ": output differs from the host loop for " +
                                 std::to_string(s.rows) + "x" + std::to_string(s.width) + " with " +
                                 std::to_string(s.ids) + " ids");
    };
    auto time = [&](Kernel &k, size_t calls) {
      check(k);
      k.kernel.run_batched_into(got, calls);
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
      std::printf("%d,%d,%d,%s,%s,%.5f\n", s.rows, s.width, s.ids, selected.c_str(), kernels[k].name.c_str(),
                  median(times[k]));
    std::fflush(stdout);
  }
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "narrow_sweep: %s\n", e.what());
  return 1;
}
