//   captured_copies.cpp MODEL_DIR [--context shared|own]
#include "../../examples/webgpu/gpt2.hpp"
#include "runtime/program.hpp"
#include <cuda.h>
#include <bit>
#include <iostream>
#include <set>

namespace {
void cu(CUresult r, const char *what) {
  if (r != CUDA_SUCCESS) throw std::runtime_error(std::string(what) + " failed: " + std::to_string(r));
}
double used_mib() {
  size_t free = 0, total = 0;
  cu(cuMemGetInfo(&free, &total), "cuMemGetInfo");
  return double(total - free) / (1 << 20);
}
}

int main(int argc, char **argv) try {
  if (argc < 2) throw std::invalid_argument("usage: captured_copies.cpp MODEL_DIR [--context shared|own]");
  const std::filesystem::path dir = argv[1];
  const bool shared = !(argc == 4 && std::string(argv[3]) == "own");
  cu(cuInit(0), "cuInit");
  CUdevice device;
  CUcontext primary;
  cu(cuDeviceGet(&device, 0), "cuDeviceGet");
  cu(cuDevicePrimaryCtxRetain(&primary, device), "cuDevicePrimaryCtxRetain");
  cu(cuCtxSetCurrent(primary), "cuCtxSetCurrent");
  const auto weights = nn::load(dir / "model.safetensors", nn::HalfFloats::Widen);
  CompileOptions options{Device::cuda(0)};
  if (shared) options.cuda.context = CudaContext::create(0);
  auto logits = jit([&](const TensorList &in) {
    return TensorList{gpt2::logits(weights, in[0], in[1], in[0]->shape[0])};
  }, FunctionOptions(options));
  const double start = used_mib();
  std::cout << (shared ? "shared" : "own") << " context; device memory used before compiling "
            << start << " MiB\n";
  std::vector<std::set<const Tensor *>> captured;
  int failed = 0;
  for (int context : {32, 64}) {
    std::vector<float> ids(context);
    for (int i = 0; i < context; ++i) ids[i] = float((i * 977) % 50257);
    auto tokens = tensor({context}, ids);
    auto last = tensor({1}, {float(context - 1)});
    auto out = zeros({1, 50257});
    for (auto &v : out->values()) v = std::numeric_limits<float>::quiet_NaN();
    logits.call_into({tokens, last}, {out});
    std::uint64_t hash = 0;
    bool finite = true;
    for (float v : out->values()) {
      finite = finite && std::isfinite(v);
      hash = hash * 1000003u + std::bit_cast<std::uint32_t>(v);
    }
    if (!finite) ++failed;
    const auto *plan = FunctionAccess::plan(logits, {{context}, {1}});
    if (!plan) throw std::runtime_error("no plan for context " + std::to_string(context));
    std::set<const Tensor *> inputs;
    size_t bytes = 0;
    for (const auto &value : plan->values)
      if (value.input && inputs.insert(value.input.get()).second)
        bytes += program_detail::value_bytes(value);
    size_t repeated = 0;
    for (const auto &value : plan->values)
      if (value.input && !captured.empty() && captured.front().contains(value.input.get()))
        repeated += program_detail::value_bytes(value);
    captured.push_back(std::move(inputs));
    std::cout << "context " << context << ": device memory used " << used_mib() - start
              << " MiB above the start; captured tensors " << double(bytes) / (1 << 20)
              << " MiB, of them also captured by the first specialization "
              << double(repeated) / (1 << 20) << " MiB; logits " << (finite ? "finite" : "NOT FINITE")
              << ", hash " << std::hex << hash << std::dec << '\n';
  }
  return failed ? 1 : 0;
} catch (const std::exception &e) {
  std::cerr << "captured_copies: " << e.what() << '\n';
  return 1;
}
