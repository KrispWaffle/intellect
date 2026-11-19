// Times Nerve calls with stage timing off, or on when built with -DSTAGE_TIMING
// and given "on": one launch, a 64-launch chain, and a resident training step.
//   bench chain <stages> [on]   median us per run_device call of an N-stage kernel
//   bench step <layers> [on]    median us per training step of an MLP of that depth
#include "intellect.hpp"
#include "backends/nerve/jit.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
constexpr int rounds = 7;

template <class F> std::vector<double> sample(int runs, F call) {
  std::vector<double> t;
  for (int r = 0; r < rounds; ++r) {
    const auto a = std::chrono::steady_clock::now();
    for (int i = 0; i < runs; ++i) call();
    t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / runs);
  }
  std::sort(t.begin(), t.end());
  return t;
}

void report(const std::string &what, const std::vector<double> &t) {
  std::printf("%s: median %.2f us (min %.2f, max %.2f)\n", what.c_str(), t[rounds / 2], t[0], t[rounds - 1]);
}

int chain(int stages, bool timed) {
  const int runs = 2000, warmup = 200;
  GeneratedKernel k;
  k.backend = genType::CUDA;
  k.kernel_name = "chain";
  for (int s = 0; s < stages; ++s)
    k.source += "extern \"C\" __global__ void kernel_stage_" + std::to_string(s) +
                "(const float *in, float *out) { out[threadIdx.x] += in[0]; }\n";
  k.bindings.push_back({0, BufferRole::Input, Dtype::FLOAT, {1}, 1, 4, tensor({1}, {1.0f})});
  k.bindings.push_back({1, BufferRole::Output, Dtype::FLOAT, {32}, 32, 128, nullptr});
  for (int s = 0; s < stages; ++s) {
    KernelLaunch l{};
    l.entry_name = "kernel_stage_" + std::to_string(s);
    l.grid_x = 1;
    l.block_x = 32;
    k.launches.push_back(l);
  }
  auto context = NerveContext::create();
  NerveOptions o;
  o.context = context;
#ifdef STAGE_TIMING
  o.stage_timing = timed;
#else
  if (timed) { std::fprintf(stderr, "built without stage timing\n"); return 2; }
#endif
  auto kernel = NerveKernel::compile(k, o);
  auto in = context.allocate({1}), out = context.allocate({32});
  in.upload(std::vector<float>{1.0f});
  out.upload(std::vector<float>(32, 0.0f));
  NerveDeviceInput inputs[] = {{0, &in}};
  for (int i = 0; i < warmup; ++i) kernel.run_device(inputs, out);
  const auto t = sample(runs, [&] { kernel.run_device(inputs, out); });
  std::vector<float> v(32);
  out.download(v);
  const double expected = double(stages) * (warmup + rounds * runs);
  if (v[0] != float(expected)) {
    std::fprintf(stderr, "out[0] = %g, expected %g\n", v[0], expected);
    return 1;
  }
#ifdef STAGE_TIMING
  if (kernel.timings().stage_ms.size() != (timed ? size_t(stages) : 0)) {
    std::fprintf(stderr, "%zu stage times for %d stages\n", kernel.timings().stage_ms.size(), stages);
    return 1;
  }
#endif
  report(std::to_string(stages) + (stages == 1 ? " launch" : " launches") + (timed ? ", timed" : ""), t);
  return 0;
}

struct Model {
  std::vector<TensorPtr> parameters;
  TensorPtr loss;
};

Model mlp(int layers) {
  const int batch = 64, width = 32;
  std::vector<float> xs(batch * width), ys(batch);
  for (int i = 0; i < batch * width; ++i) xs[i] = std::sin(0.37f * i);
  for (int i = 0; i < batch; ++i) ys[i] = std::cos(0.11f * i);
  Model m;
  TensorPtr h = tensor({batch, width}, xs);
  for (int l = 0; l < layers; ++l) {
    std::vector<float> w(width * width);
    for (int i = 0; i < width * width; ++i) w[i] = 0.05f * std::sin(0.71f * i + l);
    m.parameters.push_back(tensor({width, width}, w));
    h = tanh(matmul(h, m.parameters.back()));
  }
  m.parameters.push_back(tensor({width, 1}, std::vector<float>(width, 0.01f)));
  TensorPtr out = matmul(h, m.parameters.back());
  m.parameters.push_back(tensor({1}, {0.0f}));
  out = out + m.parameters.back();
  const TensorPtr err = out - tensor({batch, 1}, ys);
  m.loss = mean(err * err);
  return m;
}

int step(int layers, bool timed) {
  const int runs = 500, warmup = 100;
  Model cpu = mlp(layers), gpu = mlp(layers);
  nn::Adam cpu_adam(cpu.parameters, 1e-3f), gpu_adam(gpu.parameters, 1e-3f);
  auto reference = nn::compile_resident(cpu_adam, cpu.loss, Device::cpu());
  CompileOptions options{Device::nerve()};
  options.nerve.context = NerveContext::create();
#ifdef STAGE_TIMING
  options.nerve.stage_timing = timed;
#else
  if (timed) { std::fprintf(stderr, "built without stage timing\n"); return 2; }
#endif
  auto on_gpu = nn::compile_resident(gpu_adam, gpu.loss, options);
  for (int i = 0; i < warmup; ++i) {
    const float got = on_gpu(), want = reference();
    if (!(std::fabs(got - want) <= 1e-4f * std::fabs(want))) {
      std::fprintf(stderr, "step %d: loss %.9g, CPU reference %.9g\n", i, got, want);
      return 1;
    }
  }
  const float before = on_gpu();
  float last = before;
  const auto t = sample(runs, [&] { last = on_gpu(); });
  if (!(std::fabs(last - before) > 1e-3f * std::fabs(before))) {
    std::fprintf(stderr, "the timed steps did not move the loss: %.9g from %.9g\n", last, before);
    return 1;
  }
#ifdef STAGE_TIMING
  if (timed != !on_gpu.nerve_timings().stage_ms.empty()) {
    std::fprintf(stderr, "stage times do not follow the option\n");
    return 1;
  }
#endif
  report("training step of " + std::to_string(on_gpu.info().stages) + " stages" + (timed ? ", timed" : ""), t);
  return 0;
}
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: bench chain|step <count> [on]\n");
    return 2;
  }
  const std::string what = argv[1];
  const int count = std::atoi(argv[2]);
  const bool timed = argc > 3 && std::string(argv[3]) == "on";
  try {
    return what == "chain" ? chain(count, timed) : step(count, timed);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
