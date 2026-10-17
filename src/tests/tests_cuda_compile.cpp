#include "numeric_cases.hpp"
#include <nvrtc.h>
#include <iostream>
#include <stdexcept>

static void compile_source(const GeneratedKernel &g) {
  nvrtcProgram program = nullptr;
  auto result = nvrtcCreateProgram(&program, g.source.c_str(), "numeric.cu", 0, nullptr, nullptr);
  if (result != NVRTC_SUCCESS) throw std::runtime_error(nvrtcGetErrorString(result));
  const char *options[] = {"--gpu-architecture=compute_86", "--fmad=false", "--ftz=false", "--prec-div=true"};
  result = nvrtcCompileProgram(program, 4, options);
  size_t size = 0;
  nvrtcGetProgramLogSize(program, &size);
  std::string log(size, '\0');
  if (size) nvrtcGetProgramLog(program, log.data());
  nvrtcDestroyProgram(&program);
  if (result != NVRTC_SUCCESS)
    throw std::runtime_error(g.kernel_name + ": " + nvrtcGetErrorString(result) + "\n" + log);
}
int main(int argc, char **argv) {
  try {
    if (argc != 2 || std::string(argv[1]) != "--compile-only")
      throw std::runtime_error("usage: tests_cuda_compile --compile-only");
    size_t count = 0;
    for (const auto &c : numeric_cases()) for (bool optimize : {false, true}) {
      Tensors inputs;
      for (const auto &h : c.inputs) inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
      GenerateOptions options{genType::CUDA};
      options.optimize = optimize; options.kernel_name = "test_" + c.name;
      compile_source(generate(c.build(inputs), options));
      ++count;
    }
    std::cout << "CUDA NVRTC: " << count << " sources compiled\n";
    return 0;
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
