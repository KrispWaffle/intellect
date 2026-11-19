#include "intellect.hpp"
#include "backends/cuda/runtime_test.hpp"
#include "support/check.hpp"
#include "support/cuda_ops.hpp"
#include "support/cuda_poison.hpp"
#include "support/equal_bits.hpp"
#include "support/reference.hpp"
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>
#include <utility>

using namespace cuda_ops;
static std::filesystem::path nvrtc_cache;

static TensorPtr small(HostRandom &rng, std::vector<int> shape) {
  auto host = host_random(rng, std::move(shape));
  for (float &v : host.values) v *= 1.0f / 64.0f;
  return tensor(host.shape, host.values);
}

static CompileOptions on_cuda(ScheduleMode mode = ScheduleMode::Default) {
  CompileOptions options{Device::cuda()};
  options.graph = GraphCompileOptions{};
  options.graph->schedule = mode;
  return options;
}

static void same(const TensorPtr &op, const TensorPtr &ordinary, const CompileOptions &options,
                 const std::string &what) {
  const auto twin = Kernel::compile(ordinary, options), kernel = Kernel::compile(op, options);
  const auto want = run_poisoned(twin, what + ", ordinary ops");
  for (float v : want)
    check(std::isfinite(v), what + ": the ordinary ops give finite values");
  equal_bits(run_poisoned(kernel, what), want, what);
  equal_bits(run_cuda_poisoned(kernel.cuda(), what + " on device buffers"), want, what + " on device buffers");
}

static void forward() {
  HostRandom rng(20261118);
  auto a = small(rng, {4, 37}), x = small(rng, {4, 37}), y = small(rng, {4, 37});
  for (bool graphs : {false, true})
    for (bool sharing : {false, true}) {
      auto options = on_cuda();
      options.cuda.graphs = graphs;
      options.cuda.reuse_scratch = sharing;
      const std::string how = std::string(graphs ? " with" : " without") + " CUDA graphs" +
                              (sharing ? ", sharing scratch" : "");
      same(axpy(a, x, y), a * x + y, options, "an operation at the root" + how);
      same(exp(axpy(a, exp(x), y)) + tensor(1.0f), exp(a * exp(x) + y) + tensor(1.0f), options,
           "an operation between elementwise stages" + how);
    }
  same(times(x, x), x * x, on_cuda(), "an operation reading one input twice");
  auto e = exp(x);
  same(times(e, e), e * e, on_cuda(), "an operation reading one stored value twice");
  auto m = small(rng, {16, 33}), w = small(rng, {16, 16});
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
    same(exp(twice(sum(m, {1}))) + tensor(1.0f), exp(sum(m, {1}) * tensor(2.0f)) + tensor(1.0f),
         on_cuda(mode), "an operation after a reduction, before elementwise ops");
    same(sum(twice(m), {1}), sum(m * tensor(2.0f), {1}), on_cuda(mode), "a reduction of an operation");
    same(matmul(w, twice(m)), matmul(w, m * tensor(2.0f)), on_cuda(mode), "a matmul of an operation");
  }
  same(twice(twice(reshape(m, {33, 16}))), reshape(m, {33, 16}) * tensor(2.0f) * tensor(2.0f), on_cuda(),
       "an operation of an operation");
  same(cuda_op(elementwise("iota", {}, "(float)i", 37), {}, {37}), arange(37), on_cuda(),
       "an operation without inputs");
  const CudaOp staged{"__device__ void staged(const float *x, float *out) {\n"
                      "  extern __shared__ float tile[];\n"
                      "  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;\n"
                      "  tile[blockDim.x - 1u - threadIdx.x] = i < 148u ? x[i] : 0.0f;\n"
                      "  __syncthreads();\n"
                      "  if (i < 148u) out[i] = __fmul_rn(tile[blockDim.x - 1u - threadIdx.x], 2.0f);\n}\n",
                      "staged", 3, 64, 64 * sizeof(float)};
  same(cuda_op(staged, {x}, {4, 37}), x * tensor(2.0f), on_cuda(), "an operation using dynamic shared memory");
}

static void unwritten() {
  auto x = tensor({8}, {1, 2, 3, 4, 5, 6, 7, 8});
  const CudaOp nothing{"__device__ void nothing(const float *x, float *out) {}\n", "nothing", 1, 32, 0};
  rejects<std::runtime_error>(
      [&] { same(cuda_op(nothing, {x}, {8}), x * tensor(2.0f), on_cuda(), "unwritten output"); },
      "an operation that leaves the output unwritten");
  rejects<std::runtime_error>(
      [&] { same(exp(x) + cuda_op(nothing, {x}, {8}), exp(x) + x * tensor(2.0f), on_cuda(), "unwritten scratch"); },
      "an operation that leaves its scratch unwritten");
}

static void signatures() {
  auto x = tensor({8}, {1, 2, 3, 4, 5, 6, 7, 8});
  for (const auto &[what, signature] : std::vector<std::pair<std::string, std::string>>{
           {"a const void * input", "const void *x, float *out"},
           {"a const float * output", "const float *x, const float *out"},
           {"an extra defaulted parameter", "const float *x, float *out, int n = 8"}}) {
    const CudaOp mistyped{"__device__ void mistyped(" + signature + ") {}\n", "mistyped", 1, 32, 0};
    auto log = rejects<std::runtime_error>([&] { CudaJitKernel::compile(cuda_op(mistyped, {x}, {8}), {genType::CUDA}); },
                                           "an operation taking " + what);
    check(log.find("nvrtcCompileProgram") != std::string::npos, what + " fails in NVRTC: " + log);
  }
}

static void overloads() {
  auto x = tensor({8}, {1, 2, 3, 4, 5, 6, 7, 8});
  const CudaOp pick{"template <class T> __device__ void pick(const T *x, float *out) {\n"
                    "  out[threadIdx.x] = x[threadIdx.x] * 2.0f;\n}\n"
                    "__device__ int pick(const float *x, float *out) { out[threadIdx.x] = 0.0f; return 0; }\n",
                    "pick", 1, 8, 0};
  same(cuda_op(pick, {x}, {8}), x * tensor(2.0f), on_cuda(), "the overload of the required signature runs");
}

static void scratch_sharing() {
  HostRandom rng(7);
  auto x = small(rng, {256});
  auto options = on_cuda();
  options.cuda.reuse_scratch = true;
  const auto ids = reversed_ids(256);
  const auto op = (sequential_reverse(sequential_reverse(exp(x))) + tensor(1.0f)) * tensor(2.0f);
  const auto ordinary = (gather(gather(exp(x), ids), ids) + tensor(1.0f)) * tensor(2.0f);
  const auto kernel = Kernel::compile(op, options);
  const auto &info = kernel.cuda().scratch_info();
  check(info.verified_access && info.physical_bytes < info.logical_bytes,
        "hand-written stages share scratch: " + std::to_string(info.physical_bytes) + " of " +
            std::to_string(info.logical_bytes) + " bytes");
  same(op, ordinary, options, "operations sharing scratch");
}

static void program() {
  HostRandom rng(11);
  auto gain = small(rng, {3, 8});
  for (bool graphs : {false, true}) {
    FunctionOptions on{Device::cuda()};
    on.compile.cuda.graphs = graphs;
    auto with_op = jit([&](const TensorList &in) -> TensorList {
      return {axpy(gain, in[0], in[1]), sum(twice(in[0]), {1})};
    }, on);
    auto ordinary = jit([&](const TensorList &in) -> TensorList {
      return {gain * in[0] + in[1], sum(in[0] * tensor(2.0f), {1})};
    }, on);
    for (int call = 0; call < 2; ++call) {
      const TensorList inputs{small(rng, {3, 8}), small(rng, {3, 8})};
      const auto got = with_op(inputs), want = ordinary(inputs);
      for (size_t i = 0; i < got.size(); ++i)
        equal_bits(std::as_const(*got[i]).values(), std::as_const(*want[i]).values(),
                   "program output " + std::to_string(i) + (graphs ? " with CUDA graphs" : ""));
    }
  }
  const CudaOp nothing{"__device__ void nothing(const float *x, float *out) {}\n", "nothing", 1, 32, 0};
  auto empty = jit([&](const TensorList &in) -> TensorList { return {cuda_op(nothing, {in[0]}, {8})}; },
                   Device::cuda());
  const auto out = empty({tensor({8}, std::vector<float>(8, 1.0f))});
  for (float v : std::as_const(*out[0]).values())
    check(std::bit_cast<std::uint32_t>(v) == 0xdedededeu, "a program's unwritten output keeps its poison");
}

static void gradient_values() {
  HostRandom rng(17);
  auto a = small(rng, {4, 37}), x = small(rng, {4, 37}), y = small(rng, {4, 37});
  for (bool by_op : {false, true}) {
    const std::string how = by_op ? " from operations" : " from ordinary ops";
    auto z = axpy(a, x, y, by_op), twin = a * x + y;
    const auto got = gradients(sum(exp(z * tensor(1e-4f)) * z), {a, x, y});
    const auto want = gradients(sum(exp(twin * tensor(1e-4f)) * twin), {a, x, y});
    for (size_t i = 0; i < got.size(); ++i)
      same(got[i], want[i], on_cuda(), "gradient " + std::to_string(i) + how);
  }
  auto partial = cuda_op(elementwise("times", {"a", "b"}, "__fmul_rn(a[i], b[i])", a->numel()), {a, x}, a->shape,
                         [](const TensorList &in, const TensorPtr &, const TensorPtr &g) -> TensorList {
                           return {g * in[1], nullptr};
                         });
  const auto got = gradients(sum(partial), {a, x}), want = gradients(sum(a * detach(x)), {a, x});
  same(got[0], want[0], on_cuda(), "the gradient of an input that gets one");
  same(got[1], want[1], on_cuda(), "the zero gradient of an input given nullptr");
}

static void training() {
  HostRandom rng(19);
  const auto a0 = host_random(rng, {4, 37}), y0 = host_random(rng, {4, 37});
  auto x = small(rng, {4, 37});
  std::vector<TensorList> parameters;
  for (bool by_op : {false, true}) {
    auto a = tensor(a0.shape, a0.values), y = tensor(y0.shape, y0.values);
    auto z = by_op ? axpy(a, x, y, true) : a * x + y;
    nn::SGD sgd({a, y}, 1e-5f);
    auto step = sgd.compile(sum(z * z), Device::cuda());
    for (int i = 0; i < 3; ++i) step();
    parameters.push_back({a, y});
  }
  for (size_t i = 0; i < 2; ++i)
    equal_bits(std::as_const(*parameters[1][i]).values(), std::as_const(*parameters[0][i]).values(),
               "parameter " + std::to_string(i) + " after three SGD steps through an operation");
  const auto moved = std::as_const(*parameters[1][0]).values();
  check(std::isfinite(moved[0]) && moved[0] != a0.values[0], "the steps moved the parameters and kept them finite");
}

static void tuning() {
  HostRandom rng(13);
  auto a = small(rng, {64, 64}), b = small(rng, {64, 64});
  auto options = on_cuda();
  options.cuda.tune.enabled = true;
  const auto kernel = Kernel::compile(matmul(twice(a), b), options);
  const auto want = run_poisoned(Kernel::compile(matmul(a * tensor(2.0f), b), on_cuda()), "untuned ordinary matmul");
  equal_bits(run_poisoned(kernel, "tuning beside an operation"), want, "tuning beside an operation");
  check(kernel.cuda().tuning().state == CudaTuneState::Skipped, "a kernel with a hand-written stage is not tuned");
}

static void compile_cache() {
  auto x = tensor({8}, {1, 2, 3, 4, 5, 6, 7, 8});
  const CudaOp doubled = elementwise("f", {"x"}, "__fmul_rn(x[i], 2.0f)", 8);
  const CudaOp shifted = elementwise("f", {"x"}, "__fadd_rn(x[i], 1.0f)", 8);
  auto options = on_cuda();
  options.cuda.compile_cache_directory = nvrtc_cache;
  for (int round = 0; round < 2; ++round)
    for (const auto &[op, twin] : {std::pair{doubled, x * tensor(2.0f)}, {shifted, x + tensor(1.0f)}}) {
      const auto kernel = Kernel::compile(exp(cuda_op(op, {x}, {8})), options);
      check(kernel.cuda().timings().nvrtc_cache_hit == (round == 1), "the second round compiles from the cache");
      equal_bits(run_poisoned(kernel, "cached operation"),
                 run_poisoned(Kernel::compile(exp(twin), on_cuda()), "its ordinary twin"),
                 "operations with one entry name and different bodies each run their own");
    }
  same(cuda_op(doubled, {x}, {8}) + cuda_op(shifted, {x}, {8}), x * tensor(2.0f) + (x + tensor(1.0f)),
       options, "operations with one entry name and different bodies in one kernel");
}

int main(int argc, char **argv) {
  try {
    bool required = false;
    for (int i = 1; i < argc; ++i) {
      if (std::string(argv[i]) == "--require") required = true;
      else if (std::string(argv[i]) == "--nvrtc-cache" && i + 1 < argc)
        nvrtc_cache = std::filesystem::path(argv[++i]) /
            ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
      else throw std::invalid_argument("unknown argument: " + std::string(argv[i]));
    }
    if (nvrtc_cache.empty()) throw std::invalid_argument("missing --nvrtc-cache <directory>");
    struct Cleanup {
      ~Cleanup() { std::error_code ignored; std::filesystem::remove_all(nvrtc_cache, ignored); }
    } cleanup;
    auto available = CudaJitKernel::availability();
    if (!available.available) { std::cout << available.reason << '\n'; return required ? 1 : 77; }
    cuda_detail::test::poison_device_memory(true);
    forward();
    unwritten();
    signatures();
    overloads();
    scratch_sharing();
    program();
    gradient_values();
    training();
    tuning();
    compile_cache();
    std::cout << "CUDA operations: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "CUDA operation failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
