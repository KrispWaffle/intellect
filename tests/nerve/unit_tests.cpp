#include "backends/nerve/abi.hpp"
#include "backends/nerve/cubin.hpp"
#include "backends/nerve/device_internal.hpp"
#include "support/check.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <nvrtc.h>
#include <string>

using namespace nerve_detail;
using namespace nvidia_abi;

static std::vector<std::uint8_t> compile(const std::string &source, const std::string &target) {
  nvrtcProgram program = nullptr;
  check(nvrtcCreateProgram(&program, source.c_str(), "unit.cu", 0, nullptr, nullptr) == NVRTC_SUCCESS, "nvrtcCreateProgram");
  const std::string architecture = "--gpu-architecture=" + target;
  const char *options[] = {architecture.c_str(), "--std=c++11"};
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
  const auto a = r.take(0x100, 0x100), b = r.take(0x1000, 0x1000), c = r.take(0x80, 0x40);
  check(a == 0x1000u, "the first range starts at the base");
  check(b == 0x2000u, "a range is aligned");
  check(c == 0x1100u, "the gap alignment left is reused");
  check(!r.take(0x10000, 1), "a range larger than what is free is refused");
  check(!r.whole(0x1000, 0x10000), "ranges are out");
  r.give(*b, 0x1000);
  r.give(*a, 0x100);
  r.give(*c, 0x80);
  check(r.whole(0x1000, 0x10000), "returned ranges merge back into one");
  check(r.take(0x10000, 0x1000) == 0x1000u, "the merged interval is whole again");
  check(!r.take(1, 1), "nothing is left");
}

// From g_gpu_class_list.c in open-gpu-kernel-modules 575.57.08.
struct Chip {
  const char *name;
  std::vector<std::uint32_t> classes;
  std::uint32_t sm_version;
};
constexpr std::uint32_t volta_channel = 0xc36f, volta_usermode = 0xc361, turing_channel = 0xc46f, turing_compute = 0xc5c0,
                        turing_copy = 0xc5b5, ampere_usermode = 0xc561, hopper_channel = 0xc86f, blackwell_channel_b = 0xca6f,
                        blackwell_usermode = 0xc761;
static const Chip tu104{"TU104", {turing_channel, turing_compute, turing_copy, TURING_USERMODE_A, volta_channel, volta_usermode}, 0x705};
static const Chip ga104{"GA104",
                        {AMPERE_CHANNEL_GPFIFO_A, AMPERE_COMPUTE_B, AMPERE_DMA_COPY_B, ampere_usermode, turing_channel,
                         TURING_USERMODE_A, volta_channel, volta_usermode},
                        0x806};
static const Chip ad104{"AD104",
                        {ADA_COMPUTE_A, AMPERE_CHANNEL_GPFIFO_A, AMPERE_DMA_COPY_B, ampere_usermode, turing_channel,
                         TURING_USERMODE_A, volta_channel, volta_usermode},
                        0x809};
static const Chip gb205{"GB205",
                        {AMPERE_CHANNEL_GPFIFO_A, ampere_usermode, BLACKWELL_CHANNEL_GPFIFO_A, blackwell_channel_b,
                         BLACKWELL_COMPUTE_B, BLACKWELL_DMA_COPY_B, blackwell_usermode, hopper_channel, HOPPER_USERMODE_A,
                         turing_channel, TURING_USERMODE_A, volta_channel, volta_usermode},
                        0xa04};

static const Generation &generation(const Chip &chip) { return generation_of(chip.name, chip.classes, chip.sm_version); }

static void generations() {
  const Generation &blackwell = generation(gb205), &ampere = generation(ga104);
  check(std::string(blackwell.target) == "sm_120" && blackwell.descriptor == &qmd::version5 && blackwell.verified,
        "an RTX 50 GPU is Blackwell");
  check(blackwell.channel == BLACKWELL_CHANNEL_GPFIFO_A && blackwell.doorbell == HOPPER_USERMODE_A,
        "Blackwell uses its own channel class though it lists Ampere's too");
  check(std::string(ampere.target) == "sm_86" && ampere.descriptor == &qmd::version3 && ampere.verified, "an RTX 30 GPU is Ampere");
  check(ampere.parameters.words == 88 && blackwell.parameters.words == 224, "the driver parameters' length by generation");
  const std::string ada = rejects_exactly<Unavailable>([] { generation(ad104); }, "an RTX 40 GPU", "nerve: AD104 is Ada");
  check(ada.find("not been verified") != std::string::npos && ada.find("Ampere") != std::string::npos,
        "Ada is reported unverified, with the generations that are: " + ada);
  rejects_exactly<Unavailable>([] { generation(tu104); }, "an RTX 20 GPU", "nerve: TU104 is of no GPU generation");
  rejects_exactly<Unavailable>([] { generation_of("GA104", ga104.classes, 0x807); }, "an unverified shader model", "nerve: GA104");
  std::vector<std::uint32_t> no_doorbell = ga104.classes;
  std::erase(no_doorbell, TURING_USERMODE_A);
  rejects_exactly<Unavailable>([&] { generation_of("GA104", no_doorbell, 0x806); }, "a missing doorbell class", "nerve: GA104");
}

static void cache_keys() {
  const std::string source = "extern \"C\" __global__ void k(float *p) { p[0] = 1.0f; }";
  const std::string ampere = cubin_cache_key(source, generation(ga104).target);
  check(ampere == cubin_cache_key(source, "sm_86"), "a cubin's cache key is stable");
  check(ampere != cubin_cache_key(source, generation(gb205).target), "Ampere and Blackwell cubins have different cache keys");
  check(ampere != cubin_cache_key(source + "\n", "sm_86"), "another source has another cache key");
}

static void pointer_kernels(const Generation &g) {
  const Cubin cubin = read_cubin(compile(R"(
extern "C" __global__ void first(const float *a, float *b, float *out) {
  unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < 64) out[t] = a[t] + b[t];
}
extern "C" __global__ void second(const float *a, float *b, float *out) {
  unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < 64) b[t] = a[t] * out[t];
})", g.target));
  check(cubin.kernels.size() == 2 && cubin.kernels.count("first") && cubin.kernels.count("second"), "both kernels are found");
  check(cubin.relocations.empty() && cubin.constants.empty(), "pointer kernels need no relocation");
  check(cubin.image.size() % 4096 == 0, "the image is whole pages");
  for (const auto &[name, k] : cubin.kernels) {
    check(k.text_bytes > 0 && k.text_offset % 256 == 0, name + " code is aligned");
    check(k.text_offset + k.text_bytes + 4096 <= cubin.image.size(), name + " code leaves room for prefetch");
    check(k.registers > 0 && k.registers < 256, name + " register count");
    check(k.argument_base == g.parameters.words * 4, name + " arguments follow the driver's parameters");
    check(k.argument_offsets == std::vector<std::uint32_t>({0, 8, 16}), name + " takes three pointers in order");
    check(k.constant0.size() >= k.argument_base + 24, name + " constant buffer 0 holds the arguments");
    check(k.static_shared_bytes == 0, name + " has no shared variables");
  }
  check(cubin.kernels.at("first").text_offset != cubin.kernels.at("second").text_offset, "kernels do not overlap");
}

static void many_pointers(const Generation &g) {
  for (size_t count : {544, 545, 4095}) {
    std::string parameters, sum;
    for (size_t i = 0; i < count; ++i) {
      parameters += (i ? ", float *a" : "float *a") + std::to_string(i);
      if (i) sum += (i > 1 ? " + a" : "a") + std::to_string(i) + "[threadIdx.x]";
    }
    const Cubin cubin = read_cubin(
        compile("extern \"C\" __global__ void wide(" + parameters + ") { a0[threadIdx.x] = " + sum + "; }", g.target));
    const CubinKernel &k = cubin.kernels.at("wide");
    const std::string name = std::to_string(count) + " pointers on " + g.target;
    check(k.argument_offsets.size() == count, name + " are all found: " + std::to_string(k.argument_offsets.size()));
    for (size_t i = 0; i < count; ++i) check(k.argument_offsets[i] == 8 * i, name + ": pointer " + std::to_string(i) + " in order");
    check(k.argument_base >= g.parameters.words * 4, name + " follow the driver's parameters");
    check(k.constant0.size() >= k.argument_base + 8 * count, name + " fit in constant buffer 0");
  }
}

static void tables_and_shared(const Generation &g) {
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
})", g.target));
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
  check(staged.static_shared_bytes == 1024, "shared variables are counted without the driver's reservation");
  check(staged.stack_bytes >= 1200, "the frame is counted");
  check(cubin.kernels.at("lookup").stack_bytes == 0, "a kernel without a frame needs no stack");
}

static size_t own_constants(const Generation &g) {
  const Cubin cubin = read_cubin(compile(R"(
extern "C" __global__ void slice(const float *in, float *out) {
  unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= 4ull) return;
  out[t] = in[(int)t * 3 + 1];
}
extern "C" __global__ void plain(const float *in, float *out) { out[threadIdx.x] = in[threadIdx.x]; })", g.target));
  check(cubin.kernels.at("plain").constants.empty(), "a kernel without literals has no constant buffer of its own");
  const auto &own = cubin.kernels.at("slice").constants;
  for (const CubinConstants &c : own)
    check(c.index != 0 && c.offset % 256 == 0 && c.offset + c.bytes <= cubin.image.size(), "a kernel's constant buffer is in the image");
  return own.size();
}

static void prefetch_slot_free(const Generation &g) {
  const Cubin cubin = read_cubin(compile(R"(
__constant__ float scale[256];
extern "C" __global__ void mixed(const float *a, float *out, int n) {
  unsigned t = threadIdx.x;
  float x = a[t] * scale[t & 255];
  switch (n & 7) {
  case 0: x += 1.5f; break;
  case 1: x *= 2.25f; break;
  case 2: x = sinf(x); break;
  case 3: x = expf(x); break;
  case 4: x = (float)(1.0 / (double)x); break;
  default: break;
  }
  out[t] = x + 3.14159265358979;
})", g.target));
  check(!cubin.constants.empty(), "the kernel has module constants");
  for (const auto &list : {cubin.constants, cubin.kernels.at("mixed").constants})
    for (const CubinConstants &c : list)
      check(c.index != qmd::next_launch_constants, std::string(g.target) + " code uses constant buffer " + std::to_string(c.index) +
                                                       ", which a link prefetches the next launch's parameters into");
}

static void malformed(const Generation &g) {
  const auto cubin = compile(R"(extern "C" __global__ void k(float *out) { out[threadIdx.x] = 1.0f; })", g.target);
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
  constexpr size_t elf_section_table_offset = 0x28;
  std::memcpy(bad_table.data() + elf_section_table_offset, &far, 8);
  rejected(bad_table, "a section table outside the file");
}

int main() {
  int count = 0;
  nvrtcGetNumSupportedArchs(&count);
  std::vector<int> archs(count);
  nvrtcGetSupportedArchs(archs.data());
  for (const Chip *chip : {&gb205, &ga104})
    if (std::find(archs.begin(), archs.end(), std::stoi(generation(*chip).target + 3)) == archs.end()) {
      std::cerr << "nerve: this NVRTC does not target " << generation(*chip).target << '\n';
      return 77;
    }
  try {
    ranges();
    generations();
    cache_keys();
    size_t own = 0;
    for (const Chip *chip : {&gb205, &ga104}) {
      const Generation &g = generation(*chip);
      pointer_kernels(g);
      many_pointers(g);
      tables_and_shared(g);
      own += own_constants(g);
      prefetch_slot_free(g);
      malformed(g);
    }
    check(own > 0, "a kernel had a constant buffer of its own");
    std::cout << "nerve unit tests passed: " << checks << " checks\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
