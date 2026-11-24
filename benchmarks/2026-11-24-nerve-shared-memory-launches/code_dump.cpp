// Records what libcuda sends to set up a context, then reads back the code it
// loaded for each kernel of a CUDA source and compares it with the cubin's own
// text, which is what Nerve loads:
//   LD_PRELOAD=trace.so TRACE_OUT=<file> code_dump <source.cu> <decode.py> <methods.py> <qmd header>
// decode.py and its arguments are the chain-barrier study's; it decodes <file>
// after the graph's instantiation is traced. libcuda writes each
// launch descriptor once, at a graph's first launch; the descriptors name
// each kernel's code address, and a kernel in libcuda's own context copies
// the bytes there.
#include "backends/nerve/cubin.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <nvrtc.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
[[noreturn]] void fail(const std::string &why) { throw std::runtime_error(why); }
void cu(CUresult r, const char *what) {
  if (r != CUDA_SUCCESS) fail(std::string(what) + " failed: " + std::to_string(r));
}

std::vector<std::uint8_t> cubin_of(const std::string &source, const std::string &arch) {
  nvrtcProgram p;
  nvrtcCreateProgram(&p, source.c_str(), "dump.cu", 0, nullptr, nullptr);
  const std::string target = "--gpu-architecture=" + arch;
  const char *options[] = {target.c_str(), "--fmad=false", "--ftz=false", "--prec-div=true", "--std=c++11"};
  if (nvrtcCompileProgram(p, 5, options) != NVRTC_SUCCESS) fail("nvrtcCompileProgram");
  size_t bytes = 0;
  nvrtcGetCUBINSize(p, &bytes);
  std::vector<std::uint8_t> cubin(bytes);
  nvrtcGetCUBIN(p, reinterpret_cast<char *>(cubin.data()));
  nvrtcDestroyProgram(&p);
  return cubin;
}

const char *reader = R"(extern "C" __global__ void read_words(const unsigned *from, unsigned *to, int words) {
  for (int i = threadIdx.x; i < words; i += blockDim.x) to[i] = from[i];
})";
}

int main(int argc, char **argv) {
  auto mark = reinterpret_cast<void (*)()>(dlsym(RTLD_DEFAULT, "trace_mark"));
  auto dump = reinterpret_cast<void (*)(const char *)>(dlsym(RTLD_DEFAULT, "trace_dump"));
  const char *trace = std::getenv("TRACE_OUT");
  if (argc != 5 || !mark || !dump || !trace) {
    std::fprintf(stderr, "usage: LD_PRELOAD=trace.so TRACE_OUT=<file> code_dump <source.cu> <decode.py> <methods.py> <qmd header>\n");
    return 2;
  }
  try {
    std::stringstream source;
    source << std::ifstream(argv[1]).rdbuf();
    cu(cuInit(0), "cuInit");
    CUdevice device;
    CUcontext context;
    cu(cuDeviceGet(&device, 0), "cuDeviceGet");
    cu(cuDevicePrimaryCtxRetain(&context, device), "cuDevicePrimaryCtxRetain");
    cu(cuCtxSetCurrent(context), "cuCtxSetCurrent");
    int major = 0, minor = 0;
    cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
    cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device);
    const std::string arch = "sm_" + std::to_string(major) + std::to_string(minor);
    const std::vector<std::uint8_t> bytes = cubin_of(source.str(), arch);
    const nerve_detail::Cubin cubin = nerve_detail::read_cubin(bytes);

    CUmodule module, read_module;
    cu(cuModuleLoadData(&module, bytes.data()), "cuModuleLoadData");
    cu(cuModuleLoadData(&read_module, cubin_of(reader, arch).data()), "cuModuleLoadData");
    dump("libcuda: creating a context and loading two modules");
    CUfunction read_words;
    cu(cuModuleGetFunction(&read_words, read_module, "read_words"), "cuModuleGetFunction");
    CUdeviceptr scratch;
    cu(cuMemAlloc(&scratch, 1 << 20), "cuMemAlloc");
    std::vector<CUdeviceptr> arguments(16, scratch);
    std::vector<void *> params;
    for (CUdeviceptr &a : arguments) params.push_back(&a);
    CUstream stream;
    cu(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
    std::vector<std::string> order;
    cu(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "cuStreamBeginCapture");
    for (const auto &[name, kernel] : cubin.kernels) {
      CUfunction f;
      cu(cuModuleGetFunction(&f, module, name.c_str()), "cuModuleGetFunction");
      cu(cuLaunchKernel(f, 1, 1, 1, 32, 1, 1, 0, stream, params.data(), nullptr), "cuLaunchKernel");
      order.push_back(name);
    }
    CUgraph graph;
    CUgraphExec exec;
    cu(cuStreamEndCapture(stream, &graph), "cuStreamEndCapture");
    mark();
    cu(cuGraphInstantiate(&exec, graph, 0), "cuGraphInstantiate");
    cu(cuGraphLaunch(exec, stream), "cuGraphLaunch");
    cu(cuStreamSynchronize(stream), "cuStreamSynchronize");
    dump("libcuda: instantiating and launching a graph that launches each kernel once");

    // Descriptors appear last launch first, each with PROGRAM_ADDRESS.
    const std::string decoded = std::string(trace) + ".decoded";
    const std::string decode = std::string("python3 ") + argv[2] + " " + trace + " " + argv[3] + " " + argv[4] + " > " + decoded;
    if (std::system(decode.c_str())) fail("decoding the trace");
    std::ifstream in(decoded);
    std::vector<std::uint64_t> programs;
    std::uint64_t low = 0;
    for (std::string line; std::getline(in, line);) {
      unsigned long long value;
      if (std::sscanf(line.c_str(), " PROGRAM_ADDRESS_LOWER = %llx", &value) == 1) low = value;
      if (std::sscanf(line.c_str(), " PROGRAM_ADDRESS_UPPER = %llx", &value) == 1) programs.push_back(value << 32 | low);
    }
    if (programs.size() < order.size()) fail("found " + std::to_string(programs.size()) + " code addresses for " +
                                             std::to_string(order.size()) + " kernels");
    std::map<std::uint64_t, std::string> by_address;
    for (size_t i = 0; i < order.size(); ++i) by_address[programs[order.size() - 1 - i]] = order[i];

    for (const auto &[address, name] : by_address) {
      const nerve_detail::CubinKernel &k = cubin.kernels.at(name);
      const int words = int((k.text_bytes + 8192) / 4);
      CUdeviceptr from = address;
      int count = words;
      void *read_params[] = {&from, &scratch, &count};
      cu(cuLaunchKernel(read_words, 1, 1, 1, 256, 1, 1, 0, stream, read_params, nullptr), "cuLaunchKernel");
      std::vector<std::uint8_t> loaded(size_t(words) * 4);
      cu(cuMemcpyDtoHAsync(loaded.data(), scratch, loaded.size(), stream), "cuMemcpyDtoHAsync");
      cu(cuStreamSynchronize(stream), "cuStreamSynchronize");
      const std::uint8_t *text = cubin.image.data() + k.text_offset;
      size_t same = 0;
      while (same < k.text_bytes && loaded[same] == text[same]) ++same;
      size_t nonzero_after = k.text_bytes;
      for (size_t i = k.text_bytes; i < loaded.size(); ++i)
        if (loaded[i]) nonzero_after = i + 1;
      std::printf("%s at 0x%llx: cubin text %llu bytes, loaded code equal to it for %zu bytes; nonzero bytes run to %zu\n",
                  name.c_str(), static_cast<unsigned long long>(address), static_cast<unsigned long long>(k.text_bytes),
                  same, nonzero_after);
      if (same < k.text_bytes)
        for (size_t i = same & ~size_t(15); i < std::min<size_t>(same + 64, k.text_bytes); i += 16) {
          std::printf("  +0x%04zx cubin ", i);
          for (int b = 15; b >= 0; --b) std::printf("%02x", text[i + b]);
          std::printf("  loaded ");
          for (int b = 15; b >= 0; --b) std::printf("%02x", loaded[i + b]);
          std::printf("\n");
        }
    }
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAILED: %s\n", e.what());
    return 1;
  }
}
