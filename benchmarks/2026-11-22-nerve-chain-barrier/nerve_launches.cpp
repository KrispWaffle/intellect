// The dependent launches of launches.c, on Nerve, for trace.cpp: one call of
// a kernel of four stages with grids 120-123, each stage reading what the
// one before it wrote. Run with LD_PRELOAD=trace.so TRACE_OUT=<file>.
#include "intellect.hpp"
#include "backends/nerve/device_internal.hpp"
#include "backends/nerve/jit.hpp"
#include "backends/nerve/program_internal.hpp"
#include <cstdio>
#include <dlfcn.h>
#include <string>
#include <vector>

int main() {
  auto mark = reinterpret_cast<void (*)()>(dlsym(RTLD_DEFAULT, "trace_mark"));
  auto dump = reinterpret_cast<void (*)(const char *)>(dlsym(RTLD_DEFAULT, "trace_dump"));
  if (!mark || !dump) {
    std::fprintf(stderr, "run with LD_PRELOAD=trace.so\n");
    return 1;
  }
  constexpr int stages = 4, block = 128, elements = 124 * block;
  GeneratedKernel k;
  k.backend = genType::CUDA;
  k.kernel_name = "add_one";
  k.bindings.push_back({0, BufferRole::Input, Dtype::FLOAT, {elements}, elements, elements * 4, nullptr});
  for (int s = 0; s + 1 < stages; ++s)
    k.bindings.push_back({size_t(s + 1), BufferRole::Scratch, Dtype::FLOAT, {elements}, elements, elements * 4, nullptr});
  k.bindings.push_back({stages, BufferRole::Output, Dtype::FLOAT, {elements}, elements, elements * 4, nullptr});
  for (int s = 0; s < stages; ++s) {
    const std::string name = "add_one_stage_" + std::to_string(s);
    k.source += "extern \"C\" __global__ void " + name + "(float *p0, float *p1, float *p2, float *p3, float *p4) {\n"
                "  const int i = blockIdx.x * blockDim.x + threadIdx.x;\n  p" + std::to_string(s + 1) + "[i] = p" +
                std::to_string(s) + "[i] + 1.0f;\n}\n";
    KernelLaunch l{};
    l.entry_name = name;
    l.grid_x = 120 + s;
    l.block_x = block;
    l.output_numel = elements;
    l.destination_buffer = s + 1;
    l.read_buffers = {size_t(s)};
    k.launches.push_back(l);
  }
  auto context = NerveContext::create();
  NerveOptions options;
  options.context = context;
  auto kernel = NerveKernel::compile(k, options);
  auto in = context.allocate({elements}), out = context.allocate({elements});
  in.upload(std::vector<float>(elements, 1.0f));
  NerveDeviceInput inputs[] = {{0, &in}};
  auto drain = [&] {
    auto device = nerve_detail::ProgramAccess::state(context);
    std::lock_guard lock(device->mutex);
    device->drain();
  };
  kernel.run_device(inputs, out);
  drain();
  mark();
  kernel.run_device(inputs, out);
  drain();
  dump("nerve: a kernel of 4 dependent launches, grids 120-123, second call");
  std::vector<float> v(elements);
  out.download(v);
  for (int i = 0; i < 120 * block; ++i)
    if (v[i] != 5.0f) {
      std::fprintf(stderr, "element %d is %g, not 5\n", i, v[i]);
      return 1;
    }
  return 0;
}
