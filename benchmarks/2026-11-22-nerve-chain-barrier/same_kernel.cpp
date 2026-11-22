// Runs one chain that `bench dump` wrote as a libcuda graph and on Nerve,
// from the same cubin, for trace.cpp to record:
//   same_kernel <dump dir>
// Run with LD_PRELOAD=trace.so TRACE_OUT=<file>.
#include "intellect.hpp"
#include "backends/nerve/device_internal.hpp"
#include "backends/nerve/jit.hpp"
#include "backends/nerve/program_internal.hpp"
#include <cuda.h>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <nvrtc.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void cu(CUresult r, const char *what) {
  if (r != CUDA_SUCCESS) throw std::runtime_error(std::string(what) + " failed: " + std::to_string(r));
}

std::vector<char> cubin_of(const std::string &source, const std::string &arch) {
  nvrtcProgram p;
  nvrtcCreateProgram(&p, source.c_str(), "chain.cu", 0, nullptr, nullptr);
  const std::string target = "--gpu-architecture=" + arch;
  const char *options[] = {target.c_str(), "--fmad=false", "--ftz=false", "--prec-div=true", "--std=c++11"};
  if (nvrtcCompileProgram(p, 5, options) != NVRTC_SUCCESS) throw std::runtime_error("nvrtcCompileProgram failed");
  size_t bytes = 0;
  nvrtcGetCUBINSize(p, &bytes);
  std::vector<char> cubin(bytes);
  nvrtcGetCUBIN(p, cubin.data());
  nvrtcDestroyProgram(&p);
  return cubin;
}
}

int main(int argc, char **argv) {
  auto mark = reinterpret_cast<void (*)()>(dlsym(RTLD_DEFAULT, "trace_mark"));
  auto dump = reinterpret_cast<void (*)(const char *)>(dlsym(RTLD_DEFAULT, "trace_dump"));
  if (argc != 2 || !mark || !dump) {
    std::fprintf(stderr, "usage: LD_PRELOAD=trace.so same_kernel <dump dir>\n");
    return 2;
  }
  try {
    const std::filesystem::path dir = argv[1];
    std::stringstream source;
    source << std::ifstream(dir / "kernel.cu").rdbuf();
    GeneratedKernel k;
    k.backend = genType::CUDA;
    k.kernel_name = "chain";
    k.source = source.str();
    std::ifstream bindings(dir / "bindings.txt"), launches(dir / "launches.txt");
    std::string role;
    for (size_t numel; bindings >> role >> numel;)
      k.bindings.push_back({k.bindings.size(), role == "output" ? BufferRole::Output : BufferRole::Input, Dtype::FLOAT,
                            {int(numel)}, numel, numel * 4, nullptr});
    std::string entry;
    for (std::uint32_t grid, block; launches >> entry >> grid >> block;) {
      KernelLaunch l{};
      l.entry_name = entry, l.grid_x = grid, l.block_x = block;
      k.launches.push_back(l);
    }

    auto context = NerveContext::create();
    NerveOptions options;
    options.context = context;
    auto nerve = NerveKernel::compile(k, options);
    std::vector<NerveDeviceBuffer> buffers;
    std::vector<NerveDeviceInput> inputs;
    for (const auto &b : k.bindings)
      if (b.role == BufferRole::Input) {
        buffers.push_back(context.allocate({int(b.numel)}));
        buffers.back().upload(std::vector<float>(b.numel, 1.0f));
      }
    for (size_t i = 0; i < buffers.size(); ++i) inputs.push_back({i, &buffers[i]});
    auto out = context.allocate({int(k.bindings.back().numel)});
    auto drain = [&] {
      auto device = nerve_detail::ProgramAccess::state(context);
      std::lock_guard lock(device->mutex);
      device->drain();
    };

    cu(cuInit(0), "cuInit");
    CUdevice device;
    CUcontext cuda;
    cu(cuDeviceGet(&device, 0), "cuDeviceGet");
    cu(cuDevicePrimaryCtxRetain(&cuda, device), "cuDevicePrimaryCtxRetain");
    cu(cuCtxSetCurrent(cuda), "cuCtxSetCurrent");
    int major = 0, minor = 0;
    cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
    cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device);
    const auto cubin = cubin_of(k.source, "sm_" + std::to_string(major) + std::to_string(minor));
    CUmodule module;
    cu(cuModuleLoadData(&module, cubin.data()), "cuModuleLoadData");
    std::vector<CUdeviceptr> pointers;
    for (const auto &b : k.bindings) {
      CUdeviceptr p;
      cu(cuMemAlloc(&p, b.byte_size), "cuMemAlloc");
      cu(cuMemsetD32(p, 0x3f800000, b.numel), "cuMemsetD32");
      pointers.push_back(p);
    }
    std::vector<void *> params;
    for (CUdeviceptr &p : pointers) params.push_back(&p);
    CUstream stream;
    cu(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
    CUgraph graph;
    CUgraphExec exec;
    cu(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "cuStreamBeginCapture");
    for (const auto &l : k.launches) {
      CUfunction f;
      cu(cuModuleGetFunction(&f, module, l.entry_name.c_str()), "cuModuleGetFunction");
      cu(cuLaunchKernel(f, l.grid_x, 1, 1, l.block_x, 1, 1, 0, stream, params.data(), nullptr), "cuLaunchKernel");
    }
    cu(cuStreamEndCapture(stream, &graph), "cuStreamEndCapture");

    mark();
    cu(cuGraphInstantiate(&exec, graph, 0), "cuGraphInstantiate");
    cu(cuGraphLaunch(exec, stream), "cuGraphLaunch");
    cu(cuStreamSynchronize(stream), "cuStreamSynchronize");
    dump(("libcuda: instantiating and replaying a graph of " + dir.filename().string()).c_str());

    nerve.run_device(inputs, out);
    drain();
    mark();
    nerve.run_device(inputs, out);
    drain();
    dump(("nerve: " + dir.filename().string()).c_str());
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAILED: %s\n", e.what());
    return 1;
  }
}
