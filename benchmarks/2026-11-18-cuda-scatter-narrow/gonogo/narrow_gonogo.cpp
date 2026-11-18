// Go/no-go for #121 on this GPU: scatter_add(expand(0), ids, values) into
// [rows, width] tables of narrow rows. Kernels: the scalar stage and the
// ballot kernel as generate_cuda renders them (schedule forced), and the
// hand-written walk L and fill+walk of benchmarks/2026-11-16-cuda-scatter-ir.
// Every batch poisons the device output with NaN and is compared bit for bit
// with a host loop. Rows are medians of N samples, ms per call.
#include "intellect.hpp"
#include "backends/cuda/render.hpp"
#include "backends/cuda/jit.hpp"
#include <cuda.h>
#include <nvrtc.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(call)                                                                          \
  do {                                                                                       \
    const CUresult result_ = (call);                                                         \
    if (result_ != CUDA_SUCCESS) {                                                           \
      const char *text_ = nullptr;                                                           \
      cuGetErrorString(result_, &text_);                                                     \
      throw std::runtime_error(std::string(#call) + ": " + (text_ ? text_ : "?"));           \
    }                                                                                        \
  } while (0)

namespace {
struct Launch {
  std::string entry;
  unsigned grid, block;
};
struct Variant {
  std::string name, source;
  std::vector<Launch> launches;
  CUmodule module{};
  std::vector<CUfunction> functions;
};
struct Shape {
  long long rows, width, ids;
};
const char *parameters =
    "(const float *__restrict__ ids, const float *__restrict__ values, float *out) {\n";
const char *zero = "__uint_as_float(0x00000000u)";
const char *thread_index =
    "  const unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n";

std::string walk_positions(const Shape &s, long long rows_per_thread) {
  std::ostringstream o;
  const bool whole = rows_per_thread == s.rows;
  o << "  for (int p = 0; p < " << s.ids << "; p++) {\n"
    << "    const float id = ids[p];\n"
    << "    const int row = (id >= 0.0f && id < " << s.rows << ".0f) ? __float2int_rz(id) : 0;\n";
  if (whole)
    o << "    const int k = row;\n";
  else
    o << "    const int own = (unsigned)(row - r * " << rows_per_thread << ") < " << rows_per_thread
      << "u ? row - r * " << rows_per_thread << " : 0;\n"
      << "    const int k = r * " << rows_per_thread << " + own;\n";
  o << "    const bool match = __int2float_rn(k) == id;\n"
    << "    const long long at = (long long)k * " << s.width << " + i;\n"
    << "    const float current = out[at];\n"
    << "    const float value = values[(long long)p * " << s.width << " + i];\n"
    << "    out[at] = match ? __fadd_rn(current, value) : current;\n"
    << "  }\n";
  return o.str();
}

Variant walk(const Shape &s, long long rows_per_thread) {
  const long long threads = s.rows / rows_per_thread * s.width;
  std::ostringstream o;
  o << "extern \"C\" __global__ void scatter" << parameters << thread_index
    << "  if (tid >= " << threads << "ull) return;\n"
    << "  const int i = (int)(tid % " << s.width << "ull);\n"
    << "  const int r = (int)(tid / " << s.width << "ull);\n"
    << "  for (int t = 0; t < " << rows_per_thread << "; t++)\n"
    << "    out[(long long)(r * " << rows_per_thread << " + t) * " << s.width << " + i] = " << zero
    << ";\n"
    << walk_positions(s, rows_per_thread) << "}\n";
  return {"walk " + std::to_string(rows_per_thread), o.str(),
          {{"scatter", unsigned((threads + 255) / 256), 256}}};
}

// The arrangement emit_scatter_stage would emit: thread q = r * width + i of
// groups * width owns column i of rows r, r + groups, ..., so its copy is
// coalesced across neighbouring threads.
Variant stride(const Shape &s, long long rows_per_thread, bool home) {
  const long long groups = s.rows / rows_per_thread, threads = groups * s.width;
  std::ostringstream o;
  o << "extern \"C\" __global__ void scatter" << parameters << thread_index
    << "  if (tid >= " << threads << "ull) return;\n"
    << "  const int q = (int)tid;\n"
    << "  const int i = q % " << s.width << ";\n"
    << "  const int r = q / " << s.width << ";\n"
    << "  for (int t = 0; t < " << rows_per_thread << "; t++)\n"
    << "    out[q + t * " << threads << "] = " << zero << ";\n"
    << "  for (int p = 0; p < " << s.ids << "; p++) {\n"
    << "    const float id = ids[p];\n"
    << "    const int row = (id >= 0.0f && id < " << s.rows << ".0f) ? __float2int_rz(id) : 0;\n"
    << "    const int above = (unsigned)(row - r) < " << s.rows << "u ? row - r : 0;\n"
    << (home ? "    const int x = above + (above % " + std::to_string(groups) + " + " +
                   std::to_string(groups - 1) + ") / " + std::to_string(groups) + " * " +
                   std::to_string(s.rows) + ";\n    const int own = ((unsigned)x < " +
                   std::to_string(s.rows) + "u ? x : 0) / " + std::to_string(groups) + ";\n"
             : "    const int own = above / " + std::to_string(groups) + ";\n")
    << "    const bool match = __int2float_rn(r + own * " << groups << ") == id;\n"
    << "    const int at = q + own * " << threads << ";\n"
    << "    const float current = out[at];\n"
    << "    const float value = values[p * " << s.width << " + i];\n"
    << "    out[at] = match ? __fadd_rn(current, value) : current;\n"
    << "  }\n}\n";
  return {std::string(home ? "stride0 " : "stride ") + std::to_string(rows_per_thread), o.str(),
          {{"scatter", unsigned((threads + 255) / 256), 256}}};
}

Variant fill_walk(const Shape &s) {
  std::ostringstream o;
  o << "extern \"C\" __global__ void fill" << parameters << thread_index
    << "  if (tid >= " << s.rows * s.width << "ull) return;\n"
    << "  out[tid] = " << zero << ";\n}\n"
    << "extern \"C\" __global__ void scatter" << parameters << thread_index
    << "  if (tid >= " << s.width << "ull) return;\n"
    << "  const int i = (int)tid;\n"
    << walk_positions(s, s.rows) << "}\n";
  return {"fill+walk", o.str(),
          {{"fill", unsigned((s.rows * s.width + 255) / 256), 256},
           {"scatter", unsigned((s.width + 31) / 32), 32}}};
}

Variant rendered(const GeneratedKernel &generated, ScheduleKind kind, const char *name) {
  KernelPlan plan = generated.plan;
  for (auto &stage : plan.stages)
    if (stage.compute && stage.compute->op == Op::SCATTER_ADD) stage.schedule = {kind};
  const CudaCode code = generate_cuda(plan, generated.kernel_name);
  if (code.launches.size() != 1) throw std::runtime_error("expected one launch");
  Variant v{name, code.source, {}};
  for (const auto &l : code.launches) v.launches.push_back({l.entry_name, l.grid_x, l.block_x});
  return v;
}

std::vector<std::string> options;

void compile(Variant &v) {
  nvrtcProgram program;
  if (nvrtcCreateProgram(&program, v.source.c_str(), "scatter.cu", 0, nullptr, nullptr) !=
      NVRTC_SUCCESS)
    throw std::runtime_error("nvrtcCreateProgram failed");
  std::vector<const char *> o;
  for (const auto &s : options) o.push_back(s.c_str());
  if (nvrtcCompileProgram(program, int(o.size()), o.data()) != NVRTC_SUCCESS) {
    size_t size = 0;
    nvrtcGetProgramLogSize(program, &size);
    std::string log(size, '\0');
    nvrtcGetProgramLog(program, log.data());
    throw std::runtime_error(v.name + ": " + log);
  }
  size_t size = 0;
  nvrtcGetPTXSize(program, &size);
  std::string ptx(size, '\0');
  nvrtcGetPTX(program, ptx.data());
  nvrtcDestroyProgram(&program);
  CHECK(cuModuleLoadData(&v.module, ptx.c_str()));
  for (const Launch &l : v.launches) {
    CUfunction function;
    CHECK(cuModuleGetFunction(&function, v.module, l.entry.c_str()));
    v.functions.push_back(function);
  }
}

float sweep_id(long long position, long long rows) {
  return float((position * 7919) % std::max(1ll, rows / 3));
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
} // namespace

int main(int argc, char **argv) try {
  int samples = 7;
  bool dump = false;
  bool reject = false;
  for (int i = 1; i < argc; i++) {
    const std::string option = argv[i];
    if (option == "--samples" && i + 1 < argc) samples = std::stoi(argv[++i]);
    else if (option == "--dump") dump = true;
    else if (option == "--reject") reject = true;
    else throw std::invalid_argument("unknown option " + option);
  }
  CHECK(cuInit(0));
  CUdevice device;
  CHECK(cuDeviceGet(&device, 0));
  int major = 0, minor = 0;
  CHECK(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
  CHECK(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
  options = {"--gpu-architecture=compute_" + std::to_string(major * 10 + minor), "--fmad=false",
             "--ftz=false", "--prec-div=true", "--std=c++11"};
  CUcontext context;
  CHECK(cuCtxCreate(&context, 0, device));
  CUevent begin, end;
  CHECK(cuEventCreate(&begin, CU_EVENT_DEFAULT));
  CHECK(cuEventCreate(&end, CU_EVENT_DEFAULT));

  std::vector<Shape> shapes;
  for (long long numel : {1ll << 16, 1ll << 18, 1ll << 20, 1ll << 22})
    for (long long ids : {16, 64, 256, 1024})
      for (long long width : {1, 2, 4, 8, 16}) shapes.push_back({numel / width, width, ids});
  std::printf("rows,width,ids,selected,variant,ms\n");
  for (const Shape &s : shapes) {
    const size_t numel = size_t(s.rows * s.width);
    std::vector<float> ids(size_t(s.ids)), values(size_t(s.ids * s.width));
    for (long long i = 0; i < s.ids; i++) ids[size_t(i)] = sweep_id(i, s.rows);
    for (size_t i = 0; i < values.size(); i++)
      values[i] = float(int((i * 2654435761u) % 2001) - 1000) / 997.0f;
    std::vector<float> reference(numel, 0.0f);
    for (long long p = 0; p < s.ids; p++)
      for (long long c = 0; c < s.width; c++) {
        float &e = reference[size_t(ids[size_t(p)]) * s.width + c];
        e = e + values[size_t(p * s.width + c)];
      }
    std::vector<int> table{int(s.rows), int(s.width)}, value_shape{int(s.ids), int(s.width)};
    auto result = scatter_add(expand(tensor(0.0f), table), tensor(std::vector<int>{int(s.ids)}, ids),
                              tensor(value_shape, values));
    const GeneratedKernel generated = generate(result, GenerateOptions{genType::CUDA});
    std::string selected;
    for (const auto &stage : generated.plan.stages)
      if (stage.compute && stage.compute->op == Op::SCATTER_ADD)
        selected = schedule_name(stage.schedule.kind);

    std::vector<Variant> variants{rendered(generated, ScheduleKind::Scalar, "scalar"),
                                  rendered(generated, ScheduleKind::CudaScatter, "ballot")};
    for (long long rows_per_thread : {16ll, 64ll, 256ll, 1024ll})
      if (rows_per_thread * 2 <= s.rows) {
        variants.push_back(walk(s, rows_per_thread));
        variants.push_back(stride(s, rows_per_thread, false));
        variants.push_back(stride(s, rows_per_thread, true));
        if (reject) {
          std::string &source = variants.back().source;
          source.replace(source.find("__fadd_rn(current, value)"), 25, "current");
        }
      }
    variants.push_back(fill_walk(s));
    if (dump) {
      for (const Variant &v : variants) std::fprintf(stderr, "== %s\n%s\n", v.name.c_str(), v.source.c_str());
      return 0;
    }

    CUdeviceptr device_ids, device_values, device_out;
    CHECK(cuMemAlloc(&device_ids, ids.size() * sizeof(float)));
    CHECK(cuMemAlloc(&device_values, values.size() * sizeof(float)));
    CHECK(cuMemAlloc(&device_out, numel * sizeof(float)));
    CHECK(cuMemcpyHtoD(device_ids, ids.data(), ids.size() * sizeof(float)));
    CHECK(cuMemcpyHtoD(device_values, values.data(), values.size() * sizeof(float)));
    const std::vector<float> poison(numel, std::numeric_limits<float>::quiet_NaN());
    std::vector<float> out(numel);
    void *arguments[] = {&device_ids, &device_values, &device_out};
    auto batch = [&](Variant &v, size_t calls) {
      CHECK(cuMemcpyHtoD(device_out, poison.data(), numel * sizeof(float)));
      CHECK(cuEventRecord(begin, nullptr));
      for (size_t call = 0; call < calls; call++)
        for (size_t l = 0; l < v.launches.size(); l++)
          CHECK(cuLaunchKernel(v.functions[l], v.launches[l].grid, 1, 1, v.launches[l].block, 1, 1,
                               0, nullptr, arguments, nullptr));
      CHECK(cuEventRecord(end, nullptr));
      CHECK(cuEventSynchronize(end));
      float ms = 0;
      CHECK(cuEventElapsedTime(&ms, begin, end));
      CHECK(cuMemcpyDtoH(out.data(), device_out, numel * sizeof(float)));
      if (std::memcmp(out.data(), reference.data(), numel * sizeof(float)) != 0)
        throw std::runtime_error(v.name + ": output differs from the host loop");
      return double(ms) / double(calls);
    };
    std::vector<size_t> calls;
    for (Variant &v : variants) {
      compile(v);
      batch(v, 1);
      calls.push_back(std::clamp<size_t>(size_t(20.0 / std::max(batch(v, 3), 1e-4)), 1, 20000));
    }
    std::vector<std::vector<double>> times(variants.size());
    for (int i = 0; i < samples; i++)
      for (size_t turn = 0; turn < variants.size(); turn++) {
        const size_t v = (turn + size_t(i)) % variants.size();
        times[v].push_back(batch(variants[v], calls[v]));
      }
    for (size_t v = 0; v < variants.size(); v++)
      std::printf("%lld,%lld,%lld,%s,%s,%.5f\n", s.rows, s.width, s.ids, selected.c_str(),
                  variants[v].name.c_str(), median(times[v]));
    std::fflush(stdout);
    for (Variant &v : variants) CHECK(cuModuleUnload(v.module));
    CHECK(cuMemFree(device_ids));
    CHECK(cuMemFree(device_values));
    CHECK(cuMemFree(device_out));
  }
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "narrow_gonogo: %s\n", e.what());
  return 1;
}
