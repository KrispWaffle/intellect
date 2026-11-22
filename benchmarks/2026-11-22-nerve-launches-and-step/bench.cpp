// The same kernels on Nerve, the CUDA backend (direct and with graphs) and raw
// libcuda (direct and as one graph), and the same resident Adam step on Nerve
// and the CUDA backend.
//   bench chain add <stages> [path...]   each launch adds one to the last result
//   bench chain mean <stages> [path...]  each launch reads all of the last result
//   bench step                           a 784-128-10 MLP's Adam step, batch 64
//   bench dump add|mean <stages> <dir>   writes a chain's kernel, inputs and
//                                        expected result for tinygrad_chain.py
#include "intellect.hpp"
#include "backends/cuda/jit.hpp"
#include "backends/nerve/device_internal.hpp"
#include "backends/nerve/jit.hpp"
#include "backends/nerve/program_internal.hpp"
#include "runtime/capture_hooks.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <nvrtc.h>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
constexpr int chain_rounds = 7, chain_calls = 2000, chain_warmup = 200;
constexpr int step_rounds = 9, step_calls = 300, step_warmup = 50;
constexpr int elements = 4096, block = 128;

[[noreturn]] void fail(const std::string &why) { throw std::runtime_error(why); }
void cu(CUresult r, const char *what) {
  if (r == CUDA_SUCCESS) return;
  const char *name = nullptr;
  cuGetErrorName(r, &name);
  fail(std::string(what) + ": " + (name ? name : "?"));
}
void rtc(nvrtcResult r, const char *what) {
  if (r != NVRTC_SUCCESS) fail(std::string(what) + ": " + nvrtcGetErrorString(r));
}

void report(const std::string &what, const std::vector<double> &us) {
  auto v = us;
  std::sort(v.begin(), v.end());
  std::printf("%-34s median %8.2f us  (min %.2f, max %.2f; %zu rounds)\n", what.c_str(), v[v.size() / 2], v.front(),
              v.back(), v.size());
}

struct Chain {
  bool mean;
  int stages;
  GeneratedKernel kernel;
  std::vector<std::vector<float>> inputs;
};
constexpr size_t start_input = 0, counter_input = 1, in_input = 2;

Chain make_chain(bool mean, int stages) {
  if (stages < 1) fail("a chain needs a stage");
  Chain c{mean, stages, {}, {}};
  std::vector<float> start(elements), in(elements);
  for (int i = 0; i < elements; ++i) start[i] = float(i % 97) * 0.25f;
  for (int i = 0; i < elements; ++i) in[i] = float((i * 7) % 13) - 5.5f;
  c.inputs = {start, {0.0f}};
  if (mean) c.inputs.push_back(in);
  GeneratedKernel &k = c.kernel;
  k.backend = genType::CUDA;
  k.kernel_name = mean ? "mean_chain" : "add_chain";
  std::string params;
  auto bind = [&](BufferRole role, int numel) {
    const size_t index = k.bindings.size();
    k.bindings.push_back({index, role, Dtype::FLOAT, {numel}, size_t(numel), size_t(numel) * 4, nullptr});
    params += std::string(params.empty() ? "" : ", ") + (role == BufferRole::Input ? "const float *p" : "float *p") +
              std::to_string(index);
  };
  for (const auto &v : c.inputs) bind(BufferRole::Input, int(v.size()));
  for (int s = 0; s + 1 < stages; ++s) bind(BufferRole::Scratch, elements);
  bind(BufferRole::Output, elements);
  const size_t first = c.inputs.size();
  const std::string n = std::to_string(elements), b = std::to_string(block);
  for (int s = 0; s < stages; ++s) {
    const std::string name = k.kernel_name + "_stage_" + std::to_string(s);
    const size_t from = s == 0 ? start_input : first + s - 1, to = first + s;
    const std::string src = "p" + std::to_string(from), dst = "p" + std::to_string(to);
    std::string body = "  const int i = blockIdx.x * " + b + " + threadIdx.x;\n";
    if (mean)
      body = "  __shared__ float part[" + b + "];\n  float s = 0.0f;\n  for (int j = threadIdx.x; j < " + n + "; j += " + b +
             ") s += " + src + "[j];\n  part[threadIdx.x] = s;\n  __syncthreads();\n  for (int w = " + std::to_string(block / 2) +
             "; w; w >>= 1) {\n    if (threadIdx.x < w) part[threadIdx.x] += part[threadIdx.x + w];\n    __syncthreads();\n  }\n"
             "  const float m = part[0] * (1.0f / " + n + ");\n" + body + "  " + dst + "[i] = (" + src + "[(i + 1) % " + n +
             "] - m) + p" + std::to_string(in_input) + "[i];\n";
    else
      body += "  " + dst + "[i] = " + src + "[i] + 1.0f;\n";
    if (s + 1 == stages)
      body += "  if (i == 0) ((float *)p" + std::to_string(counter_input) + ")[0] += 1.0f;\n";
    k.source += "extern \"C\" __global__ void " + name + "(" + params + ") {\n" + body + "}\n";
    KernelLaunch l{};
    l.entry_name = name;
    l.grid_x = elements / block;
    l.block_x = block;
    l.output_numel = elements;
    l.destination_buffer = to;
    l.read_buffers = mean && s == 0 ? std::vector<size_t>{start_input, in_input}
                     : mean          ? std::vector<size_t>{in_input, from}
                                     : std::vector<size_t>{from};
    k.launches.push_back(l);
  }
  return c;
}

std::vector<float> reference(const Chain &c) {
  std::vector<float> x = c.inputs[start_input];
  for (int s = 0; s < c.stages; ++s) {
    std::vector<float> next(elements);
    if (!c.mean) {
      for (int i = 0; i < elements; ++i) next[i] = x[i] + 1.0f;
    } else {
      float part[block];
      for (int t = 0; t < block; ++t) {
        float sum = 0.0f;
        for (int j = t; j < elements; j += block) sum += x[j];
        part[t] = sum;
      }
      for (int w = block / 2; w; w >>= 1)
        for (int t = 0; t < w; ++t) part[t] += part[t + w];
      const float m = part[0] * (1.0f / elements);
      for (int i = 0; i < elements; ++i) next[i] = (x[(i + 1) % elements] - m) + c.inputs[in_input][i];
    }
    x = next;
  }
  return x;
}

bool same_bits(const std::vector<float> &a, const std::vector<float> &b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}

struct Path {
  std::string name;
  std::function<void()> call, settle;
  std::function<std::vector<float>()> output;
  std::function<float()> counter;
  std::function<void()> poison, zero;
};
const std::vector<float> nans(elements, std::numeric_limits<float>::quiet_NaN());

struct Libcuda {
  CUcontext context = nullptr;
  CUmodule module = nullptr;
  CUstream stream = nullptr;
  std::vector<CUfunction> functions;
  std::vector<CUdeviceptr> buffers;
  CUgraph graph = nullptr;
  CUgraphExec exec = nullptr;
  ~Libcuda() {
    if (!context) return;
    cuCtxPushCurrent(context);
    if (exec) cuGraphExecDestroy(exec);
    if (graph) cuGraphDestroy(graph);
    for (CUdeviceptr b : buffers) cuMemFree(b);
    if (stream) cuStreamDestroy(stream);
    if (module) cuModuleUnload(module);
    CUcontext ignored;
    cuCtxPopCurrent(&ignored);
    cuDevicePrimaryCtxRelease(0);
  }
};

struct Pushed {
  explicit Pushed(CUcontext c) { cu(cuCtxPushCurrent(c), "cuCtxPushCurrent"); }
  ~Pushed() {
    CUcontext ignored;
    cuCtxPopCurrent(&ignored);
  }
};

std::vector<char> cubin_of(const std::string &source) {
  nvrtcProgram p;
  rtc(nvrtcCreateProgram(&p, source.c_str(), "chain.cu", 0, nullptr, nullptr), "nvrtcCreateProgram");
  int major = 0, minor = 0;
  CUdevice device;
  cu(cuDeviceGet(&device, 0), "cuDeviceGet");
  cu(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "cuDeviceGetAttribute");
  cu(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "cuDeviceGetAttribute");
  const std::string arch = "--gpu-architecture=sm_" + std::to_string(major) + std::to_string(minor);
  const char *options[] = {arch.c_str(), "--fmad=false", "--ftz=false", "--prec-div=true", "--std=c++11"};
  if (nvrtcCompileProgram(p, 5, options) != NVRTC_SUCCESS) {
    size_t n = 0;
    nvrtcGetProgramLogSize(p, &n);
    std::string log(n, '\0');
    nvrtcGetProgramLog(p, log.data());
    fail("nvrtcCompileProgram: " + log);
  }
  size_t bytes = 0;
  rtc(nvrtcGetCUBINSize(p, &bytes), "nvrtcGetCUBINSize");
  std::vector<char> cubin(bytes);
  rtc(nvrtcGetCUBIN(p, cubin.data()), "nvrtcGetCUBIN");
  nvrtcDestroyProgram(&p);
  return cubin;
}

void libcuda_launch(Libcuda &l, const Chain &c) {
  std::vector<void *> params;
  for (CUdeviceptr &b : l.buffers) params.push_back(&b);
  for (size_t s = 0; s < l.functions.size(); ++s)
    cu(cuLaunchKernel(l.functions[s], c.kernel.launches[s].grid_x, 1, 1, c.kernel.launches[s].block_x, 1, 1, 0, l.stream,
                      params.data(), nullptr),
       "cuLaunchKernel");
}

Path libcuda_path(Libcuda &l, const Chain &c, const std::string &name, bool graph_launch, bool waits) {
  cu(cuInit(0), "cuInit");
  CUdevice device;
  cu(cuDeviceGet(&device, 0), "cuDeviceGet");
  cu(cuDevicePrimaryCtxRetain(&l.context, device), "cuDevicePrimaryCtxRetain");
  {
    Pushed p(l.context);
    const std::vector<char> cubin = cubin_of(c.kernel.source);
    cu(cuModuleLoadData(&l.module, cubin.data()), "cuModuleLoadData");
    for (const auto &launch : c.kernel.launches) {
      CUfunction f;
      cu(cuModuleGetFunction(&f, l.module, launch.entry_name.c_str()), "cuModuleGetFunction");
      l.functions.push_back(f);
    }
    for (const auto &b : c.kernel.bindings) {
      CUdeviceptr ptr;
      cu(cuMemAlloc(&ptr, b.byte_size), "cuMemAlloc");
      l.buffers.push_back(ptr);
    }
    for (size_t i = 0; i < c.inputs.size(); ++i)
      cu(cuMemcpyHtoD(l.buffers[i], c.inputs[i].data(), c.inputs[i].size() * 4), "cuMemcpyHtoD");
    cu(cuStreamCreate(&l.stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
    cu(cuStreamBeginCapture(l.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "cuStreamBeginCapture");
    libcuda_launch(l, c);
    cu(cuStreamEndCapture(l.stream, &l.graph), "cuStreamEndCapture");
    cu(cuGraphInstantiate(&l.exec, l.graph, 0), "cuGraphInstantiate");
  }
  const CUdeviceptr out = l.buffers.back(), counter = l.buffers[counter_input];
  // Copies go on the stream, which a non-blocking stream does not order
  // against the legacy default stream's.
  auto copy = [&l](void *to, CUdeviceptr from, size_t bytes) {
    Pushed p(l.context);
    cu(cuMemcpyDtoHAsync(to, from, bytes, l.stream), "cuMemcpyDtoHAsync");
    cu(cuStreamSynchronize(l.stream), "cuStreamSynchronize");
  };
  auto fill = [&l](CUdeviceptr to, const void *from, size_t bytes) {
    Pushed p(l.context);
    cu(cuMemcpyHtoDAsync(to, from, bytes, l.stream), "cuMemcpyHtoDAsync");
    cu(cuStreamSynchronize(l.stream), "cuStreamSynchronize");
  };
  auto output = [copy, out] {
    std::vector<float> v(elements);
    copy(v.data(), out, elements * 4);
    return v;
  };
  auto count = [copy, counter] {
    float v = 0;
    copy(&v, counter, 4);
    return v;
  };
  auto poison = [fill, out] { fill(out, nans.data(), elements * 4); };
  auto zero = [fill, counter] {
    static const float v = 0;
    fill(counter, &v, 4);
  };
  auto sync = [&l] {
    Pushed p(l.context);
    cu(cuStreamSynchronize(l.stream), "cuStreamSynchronize");
  };
  auto call = [&l, &c, graph_launch, waits] {
    Pushed p(l.context);
    if (graph_launch) cu(cuGraphLaunch(l.exec, l.stream), "cuGraphLaunch");
    else libcuda_launch(l, c);
    if (waits) cu(cuStreamSynchronize(l.stream), "cuStreamSynchronize");
  };
  return {name, call, sync, output, count, poison, zero};
}

void drain(const NerveContext &context) {
  auto device = nerve_detail::ProgramAccess::state(context);
  std::lock_guard lock(device->mutex);
  device->drain();
}

template <class Context, class Buffer, class Input> struct DeviceBuffers {
  std::vector<Buffer> inputs;
  std::vector<Input> bound;
  Buffer out;
  DeviceBuffers(const Context &context, const Chain &c) : out(context.allocate({elements})) {
    for (const auto &v : c.inputs) {
      inputs.push_back(context.allocate({int(v.size())}));
      inputs.back().upload(v);
    }
    for (size_t i = 0; i < inputs.size(); ++i) bound.push_back({i, &inputs[i]});
  }
  std::function<std::vector<float>()> output() {
    return [this] {
      std::vector<float> v(elements);
      out.download(v);
      return v;
    };
  }
  std::function<float()> counter() {
    return [this] {
      std::vector<float> v(1);
      inputs[counter_input].download(v);
      return v[0];
    };
  }
  std::function<void()> poison() { return [this] { out.upload(nans); }; }
  std::function<void()> zero() { return [this] { inputs[counter_input].upload(std::vector<float>{0.0f}); }; }
};

int chain(bool mean, int stages, const std::vector<std::string> &only) {
  const Chain c = make_chain(mean, stages);

  auto nerve_context = NerveContext::create();
  NerveOptions nerve_options;
  nerve_options.context = nerve_context;
  auto nerve = NerveKernel::compile(c.kernel, nerve_options), queued = NerveKernel::compile(c.kernel, nerve_options);
  DeviceBuffers<NerveContext, NerveDeviceBuffer, NerveDeviceInput> nb(nerve_context, c), qb(nerve_context, c);

  auto cuda_context = CudaContext::create();
  auto cuda_kernel = [&](bool graphs) {
    CudaJitOptions o;
    o.context = cuda_context;
    o.graphs = graphs;
    return CudaJitKernel::compile(c.kernel, o);
  };
  CudaJitKernel direct = cuda_kernel(false), graphs = cuda_kernel(true);
  DeviceBuffers<CudaContext, CudaDeviceBuffer, CudaDeviceInput> db(cuda_context, c), gb(cuda_context, c);

  std::vector<std::unique_ptr<Libcuda>> libcuda;
  std::vector<Path> paths = {
      {"nerve, waits", [&] { nerve.run_device(nb.bound, nb.out), drain(nerve_context); }, [&] { drain(nerve_context); },
       nb.output(), nb.counter(), nb.poison(), nb.zero()},
      {"nerve, queued", [&] { queued.run_device(qb.bound, qb.out); }, [&] { drain(nerve_context); }, qb.output(),
       qb.counter(), qb.poison(), qb.zero()},
      {"cuda backend, direct", [&] { direct.run_device(db.bound, db.out); }, [] {}, db.output(), db.counter(), db.poison(),
       db.zero()},
      {"cuda backend, graphs", [&] { graphs.run_device(gb.bound, gb.out); }, [] {}, gb.output(), gb.counter(), gb.poison(),
       gb.zero()},
  };
  for (const auto &[name, graph_launch, waits] : {std::tuple{"libcuda direct, waits", false, true},
                                                  std::tuple{"libcuda direct, queued", false, false},
                                                  std::tuple{"libcuda graph, waits", true, true},
                                                  std::tuple{"libcuda graph, queued", true, false}}) {
    libcuda.push_back(std::make_unique<Libcuda>());
    paths.push_back(libcuda_path(*libcuda.back(), c, name, graph_launch, waits));
  }
  if (!only.empty())
    std::erase_if(paths, [&](const Path &p) { return std::find(only.begin(), only.end(), p.name) == only.end(); });
  if (paths.empty()) fail("no path is named " + only.front());

  const std::vector<float> want = reference(c);
  for (Path &p : paths) {
    p.poison();
    p.call();
    p.settle();
    if (!same_bits(p.output(), want)) fail(p.name + ": the result differs from the host's");
  }

  auto counted = [](Path &p, int calls) {
    if (p.counter() != float(calls)) fail(p.name + ": the GPU counted " + std::to_string(p.counter()) + " of " +
                                          std::to_string(calls) + " calls");
  };
  std::vector<std::vector<double>> us(paths.size());
  for (Path &p : paths) {
    p.zero();
    for (int i = 0; i < chain_warmup; ++i) p.call();
    p.settle();
    counted(p, chain_warmup);
  }
  for (int r = 0; r < chain_rounds; ++r)
    for (size_t i = 0; i < paths.size(); ++i) {
      Path &p = paths[i];
      p.zero();
      p.poison();
      const auto start = std::chrono::steady_clock::now();
      for (int k = 0; k < chain_calls; ++k) p.call();
      p.settle();
      us[i].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() /
                      chain_calls);
      counted(p, chain_calls);
      if (!same_bits(p.output(), want)) fail(p.name + ": round " + std::to_string(r) + "'s result differs from the host's");
    }
  std::printf("%s chain, %d launches per call: every path's every round matched the host bit for bit from a poisoned "
              "output, and the GPU counted every call\n",
              mean ? "mean" : "add", stages);
  for (size_t i = 0; i < paths.size(); ++i) report(paths[i].name, us[i]);
  return 0;
}

int dump(bool mean, int stages, const std::filesystem::path &dir) {
  const Chain c = make_chain(mean, stages);
  std::filesystem::create_directories(dir);
  std::ofstream(dir / "kernel.cu") << c.kernel.source;
  std::ofstream launches(dir / "launches.txt"), bindings(dir / "bindings.txt");
  for (const auto &l : c.kernel.launches) launches << l.entry_name << ' ' << l.grid_x << ' ' << l.block_x << '\n';
  for (const auto &b : c.kernel.bindings)
    bindings << (b.role == BufferRole::Input ? "input" : b.role == BufferRole::Scratch ? "scratch" : "output") << ' ' << b.numel
             << '\n';
  auto write = [&](const std::string &name, const std::vector<float> &v) {
    std::ofstream(dir / name, std::ios::binary).write(reinterpret_cast<const char *>(v.data()), std::streamsize(v.size() * 4));
  };
  for (size_t i = 0; i < c.inputs.size(); ++i) write("input" + std::to_string(i) + ".bin", c.inputs[i]);
  write("expected.bin", reference(c));
  if (!launches || !bindings) fail("writing " + dir.string());
  return 0;
}

TensorPtr filled(std::vector<int> shape, std::uint32_t seed, float scale) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(-scale, scale);
  size_t n = 1;
  for (int d : shape) n *= static_cast<size_t>(d);
  std::vector<float> v(n);
  for (auto &x : v) x = u(rng);
  return tensor(shape, v);
}

struct Session {
  std::string name;
  std::vector<TensorPtr> params;
  std::unique_ptr<nn::Adam> adam;
  std::unique_ptr<nn::ResidentTrainStep> step;
  std::vector<float> losses;
};

Session make_session(const std::string &name, CompileOptions options) {
  Session s;
  s.name = name;
  auto x = filled({64, 784}, 1, 1.0f);
  std::vector<float> labels(64);
  for (int i = 0; i < 64; ++i) labels[i] = static_cast<float>(i % 10);
  auto y = tensor({64}, labels);
  auto w1 = filled({784, 128}, 2, 0.05f), b1 = filled({128}, 3, 0.02f);
  auto w2 = filled({128, 10}, 4, 0.1f), b2 = filled({10}, 5, 0.02f);
  s.params = {w1, b1, w2, b2};
  auto logits = matmul(relu(matmul(x, w1) + b1), w2) + b2;
  auto loss = nn::sparse_categorical_crossentropy(logits, y);
  s.adam = std::make_unique<nn::Adam>(s.params, 1e-3f);
  s.step = std::make_unique<nn::ResidentTrainStep>(nn::compile_resident(*s.adam, loss, options));
  return s;
}

std::uint64_t next_id = 0;
std::uint64_t number(const GeneratedKernel &) { return ++next_id; }
double program_ms = 0, function_ms = 0;
int programs = 0, functions = 0;
void profiled(source_capture::Kind kind, std::uint64_t, std::uint64_t, double ms, bool) noexcept {
  if (kind == source_capture::Kind::Program) program_ms += ms, ++programs;
  if (kind == source_capture::Kind::Function) function_ms += ms, ++functions;
}

int step() {
  source_capture::on_compile = number;
  CompileOptions nerve{Device::nerve()};
  nerve.nerve.context = NerveContext::create();
  CompileOptions cuda{Device::cuda()};
  CompileOptions graphs{Device::cuda()};
  graphs.cuda.graphs = true;
  std::vector<Session> sessions;
  sessions.push_back(make_session("cuda backend, direct", cuda));
  sessions.push_back(make_session("cuda backend, graphs", graphs));
  sessions.push_back(make_session("nerve", nerve));
  Session cpu = make_session("cpu", Device::cpu());

  for (int k = 0; k < step_warmup; ++k) {
    for (Session &s : sessions) s.losses.push_back((*s.step)());
    if (k < 5) {
      const float want = (*cpu.step)(), got = sessions[0].losses.back();
      if (!(std::fabs(got - want) <= 1e-4f * std::fabs(want)))
        fail("step " + std::to_string(k) + ": loss " + std::to_string(got) + ", CPU " + std::to_string(want));
    }
  }
  std::vector<std::vector<double>> us(sessions.size()), run_us(sessions.size()), call_us(sessions.size());
  for (int r = 0; r < step_rounds; ++r)
    for (size_t i = 0; i < sessions.size(); ++i) {
      Session &s = sessions[i];
      program_ms = function_ms = 0;
      programs = functions = 0;
      source_capture::on_profile = profiled;
      const auto start = std::chrono::steady_clock::now();
      for (int k = 0; k < step_calls; ++k) s.losses.push_back((*s.step)());
      const double total = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
      source_capture::on_profile = nullptr;
      us[i].push_back(total / step_calls);
      run_us[i].push_back(program_ms * 1000 / step_calls);
      call_us[i].push_back(function_ms * 1000 / step_calls);
      if (programs != step_calls || functions != step_calls)
        fail(s.name + ": round " + std::to_string(r) + " ran " + std::to_string(functions) + " function calls and " +
             std::to_string(programs) + " programs for " + std::to_string(step_calls) + " steps");
    }
  const auto &want = sessions[0].losses;
  for (Session &s : sessions) {
    if (s.losses.size() != size_t(step_warmup + step_rounds * step_calls))
      fail(s.name + " took " + std::to_string(s.losses.size()) + " steps");
    for (size_t k = 0; k < want.size(); ++k)
      if (std::bit_cast<std::uint32_t>(s.losses[k]) != std::bit_cast<std::uint32_t>(want[k]))
        fail(s.name + " step " + std::to_string(k) + ": loss " + std::to_string(s.losses[k]) + ", CUDA " +
             std::to_string(want[k]));
  }
  if (!(want.back() < 0.5f * want.front()))
    fail("the steps did not train: the loss went from " + std::to_string(want.front()) + " to " + std::to_string(want.back()));
  std::printf("adam step, %zu stages: all %zu losses equal CUDA's bit for bit on every path, %.6g to %.6g\n",
              sessions.back().step->info().stages, want.size(), want.front(), want.back());
  for (size_t i = 0; i < sessions.size(); ++i) {
    report(sessions[i].name, us[i]);
    report(sessions[i].name + ", function call", call_us[i]);
    report(sessions[i].name + ", program run()", run_us[i]);
  }
  return 0;
}
}

int main(int argc, char **argv) {
  try {
    const std::string what = argc > 1 ? argv[1] : "";
    if (what == "step" && argc == 2) return step();
    if (what == "dump" && argc == 5) {
      const std::string kind = argv[2];
      if (kind != "add" && kind != "mean") fail("the chain is add or mean");
      return dump(kind == "mean", std::atoi(argv[3]), argv[4]);
    }
    if (what == "chain" && argc >= 4) {
      const std::string kind = argv[2];
      if (kind != "add" && kind != "mean") fail("the chain is add or mean");
      return chain(kind == "mean", std::atoi(argv[3]), std::vector<std::string>(argv + 4, argv + argc));
    }
    std::fprintf(stderr, "usage: bench chain add|mean <stages> [path...] | bench step | bench dump add|mean <stages> <dir>\n");
    return 2;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAILED: %s\n", e.what());
    return 1;
  }
}
