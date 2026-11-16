// CUDA scatter kernels the IR could describe, against the ballot kernel the
// renderer writes (#96). Each is CUDA source written out here, because the
// compiler emits only the first; all compute scatter_add(expand(0), ids,
// values, 0) into a [rows, width] table.
//
//   ballot            scatter_stage's kernel: a warp per chunk of a row holds
//                     the chunk in registers, takes the ids 32 at a time with
//                     __ballot_sync and applies the matches in order
//   lanes select      the ballot kernel's layout; each lane compares every id
//                     itself and selects, so it loads a value per column and
//                     position
//   walk L            the CPU scatter's walk, one thread per column of L
//                     rows: it stores its rows, then visits every id position
//                     and rewrites the element the id names, or its own first
//                     element when the id names none of its rows
//   fill+walk         two launches: one thread per element stores the table,
//                     then one thread per column walks the id positions
//   lanes if          lanes select with the update under `if (match)`
//   lanes shared-if   the lanes deal 32 ids, store the compares in shared
//                     memory, and each lane tests the 32 flags
//   walkif L, fill+walkif
//                     walk and fill+walk with the rewrite under `if (match)`
//
// The first group after ballot uses only instructions the IR has (fill+walk
// also needs a stage of two launches); the `if` group needs a conditional
// region, which it has not.
//
// Variants take turns in a rotating order. A sample is a batch of launches of
// about 20 ms, timed between two GPU events; its output is poisoned with NaN
// first and compared bit for bit with a host loop afterwards. A row is the
// median of N samples, in ms per call.
//   g++ -O2 -std=c++17 scatter_kernels.cpp -I$CUDA/include -L$CUDA/lib64 -lnvrtc -lcuda
//   ./a.out [--samples N] > pass.csv
#include <cuda.h>
#include <nvrtc.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(call)                                                          \
  do {                                                                       \
    const CUresult result_ = (call);                                         \
    if (result_ != CUDA_SUCCESS) {                                           \
      const char *text_ = nullptr;                                           \
      cuGetErrorString(result_, &text_);                                     \
      throw std::runtime_error(std::string(#call) + ": " + (text_ ? text_ : "?")); \
    }                                                                        \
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
  bool random_ids;
};
// lanes select loads rows * width * ids values a call, 39.5e9 for the largest
// table with 1024 ids, so it runs only up to this many.
const long long max_select_loads = 1ll << 33;

const char *parameters =
    "(const float *__restrict__ ids, const float *__restrict__ values, float *out) {\n";
const char *zero = "__uint_as_float(0x00000000u)";

enum class Lanes { Ballot, Select, If, SharedIf };

Variant lanes(const Shape &s, Lanes mode) {
  const long long chunks = (s.width + 511) / 512;
  const long long per_lane = (s.width + chunks * 32 - 1) / (chunks * 32);
  const long long warps = s.rows * chunks;
  const unsigned block = mode == Lanes::SharedIf ? 32 : 256;
  const std::string inside = "if (column + 32ull * j < " + std::to_string(s.width) + "ull)";
  const std::string value =
      "values[q * " + std::to_string(s.width) + "ull + column + 32ull * j]";
  std::ostringstream o;
  auto each_column = [&](const std::string &pad, const std::string &statement) {
    o << "#pragma unroll\n"
      << pad << "for (int j = 0; j < " << per_lane << "; j++)\n"
      << pad << "  " << inside << "\n"
      << pad << "    " << statement << "\n";
  };
  const std::string add = "acc[j] = __fadd_rn(acc[j], " + value + ");";
  o << "extern \"C\" __global__ void scatter" << parameters
    << "  const unsigned long long warp = (unsigned long long)blockIdx.x * " << block / 32
    << "ull + threadIdx.x / 32u;\n"
    << "  if (warp >= " << warps << "ull) return;\n"
    << "  const unsigned long long row = warp / " << chunks << "ull;\n"
    << "  const unsigned long long column = warp % " << chunks << "ull * " << per_lane * 32
    << "ull + threadIdx.x % 32u;\n"
    << "  float acc[" << per_lane << "];\n";
  each_column("  ", std::string("acc[j] = ") + zero + ";");
  o << "  const float k = __int2float_rn((int)row);\n";
  if (mode == Lanes::Ballot) {
    o << "  for (unsigned long long first = 0; first < " << s.ids << "ull; first += 32ull) {\n"
      << "    const unsigned long long p = first + threadIdx.x % 32u;\n"
      << "    unsigned hits = __ballot_sync(0xffffffffu, p < " << s.ids << "ull && ids[p] == k);\n"
      << "    while (hits) {\n"
      << "      const unsigned long long q = first + (unsigned)(__ffs(hits) - 1);\n"
      << "      hits &= hits - 1u;\n";
    each_column("      ", add);
    o << "    }\n  }\n";
  } else if (mode == Lanes::SharedIf) {
    o << "  __shared__ float flags[32];\n"
      << "  for (unsigned long long first = 0; first < " << s.ids << "ull; first += 32ull) {\n"
      << "    const unsigned long long p = first + threadIdx.x;\n"
      << "    flags[threadIdx.x] = p < " << s.ids << "ull && ids[p] == k ? 1.0f : 0.0f;\n"
      << "    __syncthreads();\n"
      << "    for (unsigned t = 0; t < 32u; t++) {\n"
      << "      const unsigned long long q = first + t;\n"
      << "      if (flags[t] != 0.0f) {\n";
    each_column("        ", add);
    o << "      }\n    }\n    __syncthreads();\n  }\n";
  } else {
    o << "  for (unsigned long long q = 0; q < " << s.ids << "ull; q++) {\n"
      << "    const bool match = ids[q] == k;\n";
    if (mode == Lanes::If) {
      o << "    if (match) {\n";
      each_column("      ", add);
      o << "    }\n";
    } else {
      each_column("    ", "acc[j] = match ? __fadd_rn(acc[j], " + value + ") : acc[j];");
    }
    o << "  }\n";
  }
  each_column("  ", "out[row * " + std::to_string(s.width) + "ull + column + 32ull * j] = acc[j];");
  o << "}\n";
  const char *names[] = {"ballot", "lanes select", "lanes if", "lanes shared-if"};
  return {names[static_cast<int>(mode)],
          o.str(),
          {{"scatter", unsigned((warps + block / 32 - 1) / (block / 32)), block}}};
}

std::string walk_positions(const Shape &s, long long rows_per_thread, bool branch) {
  const bool whole_column = rows_per_thread == s.rows;
  std::ostringstream o;
  o << "  for (int p = 0; p < " << s.ids << "; p++) {\n"
    << "    const float id = ids[p];\n"
    << "    const int row = (id >= 0.0f && id < " << s.rows << ".0f) ? __float2int_rz(id) : 0;\n";
  if (whole_column)
    o << "    const int k = row;\n";
  else
    o << "    const int own = (unsigned)(row - r * " << rows_per_thread << ") < " << rows_per_thread
      << "u ? row - r * " << rows_per_thread << " : 0;\n"
      << "    const int k = r * " << rows_per_thread << " + own;\n";
  o << "    const bool match = __int2float_rn(k) == id;\n"
    << "    const long long at = (long long)k * " << s.width << " + i;\n";
  const std::string value = "values[(long long)p * " + std::to_string(s.width) + " + i]";
  if (branch)
    o << "    if (match) out[at] = __fadd_rn(out[at], " << value << ");\n";
  else
    o << "    const float current = out[at];\n"
      << "    const float value = " << value << ";\n"
      << "    out[at] = match ? __fadd_rn(current, value) : current;\n";
  o << "  }\n";
  return o.str();
}

const char *thread_index =
    "  const unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n";

Variant walk(const Shape &s, long long rows_per_thread, bool branch) {
  const long long ranges = (s.rows + rows_per_thread - 1) / rows_per_thread;
  const long long threads = ranges * s.width;
  std::ostringstream o;
  o << "extern \"C\" __global__ void scatter" << parameters << thread_index
    << "  if (tid >= " << threads << "ull) return;\n"
    << "  const int i = (int)(tid % " << s.width << "ull);\n"
    << "  const int r = (int)(tid / " << s.width << "ull);\n"
    << "  for (int t = 0; t < " << rows_per_thread << "; t++) {\n"
    << "    const int d = r * " << rows_per_thread << " + t;\n"
    << "    if (d < " << s.rows << ") out[(long long)d * " << s.width << " + i] = " << zero << ";\n"
    << "  }\n"
    << walk_positions(s, rows_per_thread, branch) << "}\n";
  return {std::string(branch ? "walkif " : "walk ") + std::to_string(rows_per_thread),
          o.str(),
          {{"scatter", unsigned((threads + 255) / 256), 256}}};
}

Variant fill_walk(const Shape &s, bool branch, unsigned block) {
  std::ostringstream o;
  o << "extern \"C\" __global__ void fill" << parameters << thread_index
    << "  if (tid >= " << s.rows * s.width << "ull) return;\n"
    << "  out[tid] = " << zero << ";\n}\n"
    << "extern \"C\" __global__ void scatter" << parameters << thread_index
    << "  if (tid >= " << s.width << "ull) return;\n"
    << "  const int i = (int)tid;\n"
    << walk_positions(s, s.rows, branch) << "}\n";
  return {std::string(branch ? "fill+walkif" : "fill+walk") + " block " + std::to_string(block),
          o.str(),
          {{"fill", unsigned((s.rows * s.width + 255) / 256), 256},
           {"scatter", unsigned((s.width + block - 1) / block), block}}};
}

void compile(Variant &v) {
  nvrtcProgram program;
  if (nvrtcCreateProgram(&program, v.source.c_str(), "scatter.cu", 0, nullptr, nullptr) !=
      NVRTC_SUCCESS)
    throw std::runtime_error("nvrtcCreateProgram failed");
  if (nvrtcCompileProgram(program, 0, nullptr) != NVRTC_SUCCESS) {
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

// The ids of ../2026-11-10-embedding-backward/scatter_sweep.cpp, which repeat
// heavily on tables of few rows.
float scatter_sweep_id(long long position, long long rows) {
  return float((position * 7919) % std::max(1ll, rows / 3));
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
} // namespace

int main(int argc, char **argv) try {
  int samples = 7;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string option = argv[i];
    if (option == "--samples") samples = std::stoi(argv[i + 1]);
    else throw std::invalid_argument("unknown option " + option);
  }
  CHECK(cuInit(0));
  CUdevice device;
  CHECK(cuDeviceGet(&device, 0));
  CUcontext context;
  CHECK(cuCtxCreate(&context, 0, device));
  CUevent begin, end;
  CHECK(cuEventCreate(&begin, CU_EVENT_DEFAULT));
  CHECK(cuEventCreate(&end, CU_EVENT_DEFAULT));

  std::vector<Shape> shapes{{50257, 768, 1024, true}, {50257, 768, 1, true},
                            {8000, 64, 1024, true},   {8000, 64, 256, true}};
  for (long long ids : {16, 256, 1024})
    for (long long width : {2, 4, 8, 32, 256, 1024, 4096, 65536, 262144})
      shapes.push_back({(1 << 20) / width, width, ids, false});
  std::printf("rows,width,ids,variant,ms\n");
  for (const Shape &s : shapes) {
    const size_t numel = size_t(s.rows * s.width);
    std::vector<float> ids(size_t(s.ids)), values(size_t(s.ids * s.width));
    std::mt19937 rng(41);
    if (s.random_ids) {
      std::uniform_int_distribution<int> pick(0, int(s.rows) - 1);
      for (float &id : ids) id = float(pick(rng));
      if (s.ids >= 8) {
        const float repeat = ids[0], row_zero = -0.0f;
        const float names_no_row[] = {float(s.rows), -1.0f, 0.5f,
                                      std::numeric_limits<float>::quiet_NaN()};
        ids[1] = repeat;
        std::copy(std::begin(names_no_row), std::end(names_no_row), ids.begin() + 2);
        ids[6] = row_zero;
      }
    } else {
      for (long long i = 0; i < s.ids; i++) ids[size_t(i)] = scatter_sweep_id(i, s.rows);
    }
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    for (float &v : values) v = uniform(rng);
    std::vector<float> reference(numel, 0.0f);
    for (long long p = 0; p < s.ids; p++) {
      const float id = ids[size_t(p)];
      const int row = (id >= 0.0f && id < float(s.rows)) ? int(id) : 0;
      if (float(row) != id) continue;
      for (long long c = 0; c < s.width; c++) {
        float &element = reference[size_t(row * s.width + c)];
        element = element + values[size_t(p * s.width + c)];
      }
    }

    std::vector<Variant> variants{lanes(s, Lanes::Ballot)};
    if (s.rows * s.width * s.ids <= max_select_loads) variants.push_back(lanes(s, Lanes::Select));
    variants.push_back(lanes(s, Lanes::If));
    variants.push_back(lanes(s, Lanes::SharedIf));
    for (long long rows_per_thread : {64ll, 256ll, 1024ll, 4096ll})
      if (rows_per_thread * 2 <= s.rows)
        for (bool branch : {false, true}) variants.push_back(walk(s, rows_per_thread, branch));
    for (bool branch : {false, true}) variants.push_back(walk(s, s.rows, branch));
    for (unsigned block : {32u, 256u})
      for (bool branch : {false, true}) variants.push_back(fill_walk(s, branch, block));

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
          CHECK(cuLaunchKernel(v.functions[l], v.launches[l].grid, 1, 1, v.launches[l].block, 1,
                               1, 0, nullptr, arguments, nullptr));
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
      std::printf("%lld,%lld,%lld,%s,%.5f\n", s.rows, s.width, s.ids, variants[v].name.c_str(),
                  median(times[v]));
    std::fflush(stdout);
    for (Variant &v : variants) CHECK(cuModuleUnload(v.module));
    CHECK(cuMemFree(device_ids));
    CHECK(cuMemFree(device_values));
    CHECK(cuMemFree(device_out));
  }
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "scatter_kernels: %s\n", e.what());
  return 1;
}
