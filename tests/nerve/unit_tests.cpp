// The parts of Nerve that need no GPU: the address range allocator and the
// reader for the device code NVRTC emits.
#include "backends/nerve/cubin.hpp"
#include "backends/nerve/device_internal.hpp"
#include "support/check.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <nvrtc.h>
#include <string>

using namespace nerve_detail;

static std::vector<std::uint8_t> compile(const std::string &source) {
  nvrtcProgram program = nullptr;
  check(nvrtcCreateProgram(&program, source.c_str(), "unit.cu", 0, nullptr, nullptr) == NVRTC_SUCCESS, "nvrtcCreateProgram");
  const char *options[] = {"--gpu-architecture=sm_120", "--std=c++11"};
  const nvrtcResult compiled = nvrtcCompileProgram(program, 2, options);
  if (compiled != NVRTC_SUCCESS) {
    size_t bytes = 0;
    nvrtcGetProgramLogSize(program, &bytes);
    std::string log(bytes, '\0');
    nvrtcGetProgramLog(program, log.data());
    throw std::runtime_error("nvrtcCompileProgram: " + log);
  }
  size_t bytes = 0;
  check(nvrtcGetCUBINSize(program, &bytes) == NVRTC_SUCCESS && bytes, "nvrtcGetCUBINSize");
  std::vector<std::uint8_t> cubin(bytes);
  check(nvrtcGetCUBIN(program, reinterpret_cast<char *>(cubin.data())) == NVRTC_SUCCESS, "nvrtcGetCUBIN");
  nvrtcDestroyProgram(&program);
  return cubin;
}

static void ranges() {
  Ranges r(0x1000, 0x10000);
  std::uint64_t a = 0, b = 0, c = 0, d = 0;
  check(r.take(0x100, 0x100, a) && a == 0x1000, "the first range starts at the base");
  check(r.take(0x1000, 0x1000, b) && b == 0x2000, "a range is aligned");
  check(r.take(0x80, 0x40, c) && c == 0x1100, "the gap alignment left is reused");
  check(!r.take(0x10000, 1, d), "a range larger than what is free is refused");
  check(!r.whole(0x1000, 0x10000), "ranges are out");
  r.give(b, 0x1000);
  r.give(a, 0x100);
  r.give(c, 0x80);
  check(r.whole(0x1000, 0x10000), "returned ranges merge back into one");
  check(r.take(0x10000, 0x1000, d) && d == 0x1000, "the merged interval is whole again");
  check(!r.take(1, 1, d), "nothing is left");
}

static void pointer_kernels() {
  const Cubin cubin = read_cubin(compile(R"(
extern "C" __global__ void first(const float *a, float *b, float *out) {
  unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < 64) out[t] = a[t] + b[t];
}
extern "C" __global__ void second(const float *a, float *b, float *out) {
  unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < 64) b[t] = a[t] * out[t];
})"));
  check(cubin.kernels.size() == 2 && cubin.kernels.count("first") && cubin.kernels.count("second"), "both kernels are found");
  check(cubin.relocations.empty() && cubin.constants.empty(), "pointer kernels need no relocation");
  check(cubin.image.size() % 4096 == 0, "the image is whole pages");
  for (const auto &[name, k] : cubin.kernels) {
    check(k.text_bytes > 0 && k.text_offset % 256 == 0, name + " code is aligned");
    check(k.text_offset + k.text_bytes + 4096 <= cubin.image.size(), name + " code leaves room for prefetch");
    check(k.registers > 0 && k.registers < 256, name + " register count");
    check(k.argument_base == 224 * 4, name + " arguments follow the driver's parameters");
    check(k.argument_offsets == std::vector<std::uint32_t>({0, 8, 16}), name + " takes three pointers in order");
    check(k.constant0.size() >= k.argument_base + 24, name + " constant buffer 0 holds the arguments");
    check(k.static_shared_bytes == 0, name + " has no shared variables");
  }
  check(cubin.kernels.at("first").text_offset != cubin.kernels.at("second").text_offset, "kernels do not overlap");
}

static void tables_and_shared() {
  const Cubin cubin = read_cubin(compile(R"(
static const float table[5] = {1.5f, 2.5f, -3.0f, 4.25f, 9.0f};
extern "C" __global__ void lookup(const float *a, float *out) {
  unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < 64) out[t] = a[t] * table[t % 5];
}
extern "C" __global__ void staged(const float *a, float *out) {
  __shared__ float stage[256];
  float frame[300];
  unsigned t = threadIdx.x;
  stage[t] = a[t];
  __syncthreads();
  for (int i = 0; i < 300; ++i) frame[i] = a[(t + i) % 256];
  out[t] = stage[255 - t] + frame[(int)a[t] % 300];
})"));
  check(cubin.constants.size() == 1 && cubin.constants[0].index != 0, "the table's address sits in a module constant buffer");
  bool found = false;
  const float table[5] = {1.5f, 2.5f, -3.0f, 4.25f, 9.0f};
  for (const auto &r : cubin.relocations) {
    check(r.bytes == 8 && r.shift == 0, "the table is addressed by a 64 bit relocation");
    check(r.offset >= cubin.constants[0].offset && r.offset + 8 <= cubin.constants[0].offset + cubin.constants[0].bytes,
          "the relocation is in the constant buffer");
    check(r.target + sizeof table <= cubin.image.size(), "the relocation points into the image");
    found = found || std::memcmp(cubin.image.data() + r.target, table, sizeof table) == 0;
  }
  check(found, "a relocation points at the table's contents");
  std::vector<std::uint8_t> loaded = cubin.image;
  const std::uint64_t base = 0x123456000ull;
  cubin.relocate(loaded.data(), base);
  for (const auto &r : cubin.relocations) {
    std::uint64_t address;
    std::memcpy(&address, loaded.data() + r.offset, 8);
    check(address == base + r.target, "relocating writes the loaded address");
  }
  const CubinKernel &staged = cubin.kernels.at("staged");
  check(staged.static_shared_bytes >= 1024, "shared variables are counted");
  check(staged.stack_bytes >= 1200, "the frame is counted");
  check(cubin.kernels.at("lookup").stack_bytes == 0, "a kernel without a frame needs no stack");
}

static void malformed() {
  const auto cubin = compile(R"(extern "C" __global__ void k(float *out) { out[threadIdx.x] = 1.0f; })");
  auto rejected = [](std::vector<std::uint8_t> bytes, const std::string &what) {
    rejects_exactly<std::runtime_error>([&] { read_cubin(bytes); }, what, "nerve: cubin ");
  };
  rejected({}, "an empty file");
  rejected(std::vector<std::uint8_t>(cubin.begin(), cubin.begin() + 40), "a truncated header");
  rejected(std::vector<std::uint8_t>(cubin.begin(), cubin.end() - cubin.size() / 2), "a truncated file");
  auto wrong_magic = cubin;
  wrong_magic[1] = 'F';
  rejected(wrong_magic, "a file that is not ELF");
  auto bad_table = cubin;
  const std::uint64_t far = ~0ull >> 1;
  std::memcpy(bad_table.data() + 0x28, &far, 8); // the section table's offset
  rejected(bad_table, "a section table outside the file");
}

int main() {
  // The device code is read as NVRTC emits it for sm_120; an older NVRTC cannot produce it.
  int count = 0;
  nvrtcGetNumSupportedArchs(&count);
  std::vector<int> archs(count);
  nvrtcGetSupportedArchs(archs.data());
  if (std::find(archs.begin(), archs.end(), 120) == archs.end()) {
    std::cerr << "nerve: this NVRTC does not target sm_120\n";
    return 77;
  }
  try {
    ranges();
    pointer_kernels();
    tables_and_shared();
    malformed();
    std::cout << "nerve unit tests passed: " << checks << " checks\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
