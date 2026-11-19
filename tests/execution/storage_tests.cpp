#include "intellect.hpp"
#include "backends/webgpu/jit.hpp"
#include "backends/webgpu/program.hpp"
#include "backends/webgpu/runtime_test.hpp"
#include "compiler/program_plan.hpp"
#include "runtime/program.hpp"
#include "support/check.hpp"
#include "support/cuda_poison.hpp"
#include "support/poison.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {
enum class Target { Native, Cuda, Nerve, WebGpu };

struct Config {
  fs::path root;
  std::string cc, clang;
  bool required_llvm = false;
  Target target = Target::Native;
  bool required = false;
} config;

constexpr StorageType narrow_types[] = {StorageType::F16, StorageType::BF16};

std::string name(StorageType type) { return storage_name(type); }

std::vector<std::uint16_t> all_patterns() {
  std::vector<std::uint16_t> bits(65536);
  for (size_t i = 0; i < bits.size(); ++i)
    bits[i] = static_cast<std::uint16_t>(i);
  return bits;
}

std::shared_ptr<Tensor> every_pattern(StorageType type) { return tensor({65536}, type, all_patterns()); }

std::uint32_t bits_of(float value) { return std::bit_cast<std::uint32_t>(value); }

std::uint32_t defined_bits(std::uint16_t h, StorageType type) {
  const int mantissa_bits = type == StorageType::F16 ? 10 : 7;
  const int exponent_bits = 15 - mantissa_bits, bias = (1 << (exponent_bits - 1)) - 1;
  const std::uint32_t sign = h >> 15, exponent = (h >> mantissa_bits) & ((1u << exponent_bits) - 1),
                      mantissa = h & ((1u << mantissa_bits) - 1);
  if (exponent == (1u << exponent_bits) - 1)
    return sign << 31 | 0x7F800000u | mantissa << (23 - mantissa_bits);
  const double magnitude =
      exponent == 0 ? std::ldexp(double(mantissa), 1 - bias - mantissa_bits)
                    : std::ldexp(double(mantissa + (1u << mantissa_bits)), int(exponent) - bias - mantissa_bits);
  return bits_of(static_cast<float>(sign ? -magnitude : magnitude));
}

void widen_matches_definition() {
  for (const StorageType type : narrow_types) {
    const auto wide = widen(every_pattern(type));
    check(wide->storage_type() == StorageType::F32 && wide->shape == std::vector<int>{65536},
          name(type) + " widens to a float32 ARRAY of its shape");
    const auto values = wide->values();
    for (size_t i = 0; i < values.size(); ++i)
      check(bits_of(values[i]) == defined_bits(static_cast<std::uint16_t>(i), type),
            name(type) + " pattern " + std::to_string(i) + " widens to its defined value");
  }
  check(defined_bits(0x0001, StorageType::F16) == bits_of(0x1p-24f) &&
            defined_bits(0x7C01, StorageType::F16) == 0x7F802000u &&
            defined_bits(0x8001, StorageType::BF16) == 0x80010000u,
        "the definition itself gives known values");
}

void tensors() {
  const auto h = tensor({2, 2}, StorageType::BF16, {0x3F80, 0x4000, 0xBF80, 0x7FC1});
  check(h->op == Op::ARRAY && h->has_storage() && h->storage_type() == StorageType::BF16,
        "a bf16 tensor is an ARRAY holding its patterns");
  const auto bytes = h->bytes();
  std::vector<std::uint16_t> back(4);
  check(bytes.size() == 8, "a bf16 tensor holds 2 bytes per element");
  std::memcpy(back.data(), bytes.data(), bytes.size());
  check(back == std::vector<std::uint16_t>{0x3F80, 0x4000, 0xBF80, 0x7FC1},
        "bytes() returns the patterns as given");
  const auto f = tensor({3}, {1, 2, 3});
  check(f->storage_type() == StorageType::F32 && f->bytes().size() == 12 &&
            f->bytes().data() == reinterpret_cast<const std::byte *>(f->values().data()),
        "a float32 tensor's bytes() are its values");
  check(widen(f) == f, "widen of a float32 tensor returns it");
  check(zeros({2})->storage_type() == StorageType::F32 && (h * h)->storage_type() == StorageType::F32 &&
            std::make_shared<Tensor>(Op::ARRAY, std::vector<int>{2})->storage_type() == StorageType::F32,
        "constants, placeholders and every operation are float32");

  for (const StorageType type : narrow_types) {
    const auto t = tensor({2}, type, {1, 2});
    const auto message = rejects<std::logic_error>([&] { t->values(); }, "values() of " + name(type));
    check(message.find(name(type)) != std::string::npos && message.find("widen") != std::string::npos,
          "values() names the storage and widen(): " + message);
    rejects<std::logic_error>([&] { std::as_const(*t).values(); }, "const values() of " + name(type));
    check(t->version == 0, name(type) + " tensors stay at version 0");
  }
  rejects_exactly<std::invalid_argument>([] { tensor({2}, StorageType::F32, {1, 2}); },
                                         "f32 storage from 16-bit patterns");
  rejects_exactly<std::invalid_argument>([] { tensor({3}, StorageType::F16, {1, 2}); },
                                         "a pattern count that differs from the shape");
  rejects_exactly<std::invalid_argument>([] { widen(nullptr); }, "widen of null");
  rejects_exactly<std::invalid_argument>([&] { widen(h + h); }, "widen of an operation");
  rejects_exactly<std::invalid_argument>(
      [] { widen(std::make_shared<Tensor>(Op::ARRAY, std::vector<int>{2})); }, "widen of a placeholder");
  rejects<std::logic_error>([&] { (h + h)->bytes(); }, "bytes() of an operation");
  const auto empty = tensor({0, 3}, StorageType::F16, {});
  check(empty->has_storage() && empty->bytes().empty() && widen(empty)->shape == std::vector<int>{0, 3},
        "an empty f16 tensor widens to an empty float32 tensor");
}

enum class Expect { Converts, Refuses };

const std::map<Backend, Expect> expected{{Backend::C, Expect::Converts},
                                         {Backend::LLVM, Expect::Converts},
                                         {Backend::ASM, Expect::Refuses},
                                         {Backend::CUDA, Expect::Converts},
                                         {Backend::WGSL, Expect::Converts}};

std::vector<Backend> generated_backends() {
  std::vector<Backend> found;
  for (int i = 0;; ++i) {
    const auto backend = static_cast<Backend>(i);
    try {
      generate(tensor({2}, {1, 2}) * tensor(2.0f), {backend});
    } catch (const std::invalid_argument &e) {
      check(std::string(e.what()).find("unsupported backend") != std::string::npos,
            "backend " + std::to_string(i) + " fails only as unsupported: " + e.what());
      return found;
    }
    found.push_back(backend);
  }
}

void backend_inventory() {
  const auto backends = generated_backends();
  check(backends.size() == expected.size(), "every backend generate() accepts is classified");
  for (const Backend backend : backends) {
    const auto row = expected.find(backend);
    check(row != expected.end(), "backend " + std::to_string(int(backend)) + " is classified");
    for (const StorageType type : narrow_types) {
      const auto w = tensor({2, 3}, type, {1, 2, 3, 4, 5, 6});
      const auto graph = w * tensor({3}, {1, 2, 3});
      const std::string what = "backend " + std::to_string(int(backend)) + " with a " + name(type) + " input";
      if (row->second == Expect::Refuses) {
        const auto message = rejects_exactly<std::invalid_argument>([&] { generate(graph, {backend}); }, what,
                                                                    "generate: ");
        check(message.find(name(type)) != std::string::npos && message.find("[2,3]") != std::string::npos,
              what + " names the storage and shape: " + message);
        check(message.find("widen()") != std::string::npos &&
                  message.find("nn::HalfFloats::Widen") != std::string::npos,
              what + " names both ways to widen: " + message);
        continue;
      }
      const auto k = generate(graph, {backend});
      check(k.bindings[0].input == w && k.bindings[0].storage == type &&
                k.bindings[0].byte_size == 6 * storage_bytes(type),
            what + " declares its storage");
    }
  }
}

using Tensors = std::vector<std::shared_ptr<Tensor>>;
using Build = std::function<std::shared_ptr<Tensor>(const Tensors &)>;

std::vector<Backend> readers() {
  if (config.target == Target::WebGpu) return {Backend::WGSL};
  if (config.target != Target::Native) return {Backend::CUDA};
  std::vector<Backend> backends{Backend::C};
  if (!config.clang.empty()) backends.push_back(Backend::LLVM);
  return backends;
}

std::string name(Backend backend) {
  return backend == Backend::C                ? "C"
         : backend == Backend::LLVM           ? "LLVM"
         : backend == Backend::WGSL           ? "WebGPU"
         : config.target == Target::Nerve ? "Nerve"
                                          : "CUDA";
}

JitOptions native(Backend backend) {
  JitOptions o;
  o.compiler = backend == Backend::LLVM ? config.clang : config.cc;
  o.work_root = config.root;
  return o;
}

void same_bits(const std::vector<float> &got, const std::vector<float> &want, const std::string &what) {
  check(got.size() == want.size(), what + ": size");
  for (size_t i = 0; i < got.size(); ++i)
    check(bits_of(got[i]) == bits_of(want[i]),
          what + ": element " + std::to_string(i) + " has bits " + std::to_string(bits_of(got[i])) +
              ", expected " + std::to_string(bits_of(want[i])));
}

CudaContext cuda_context() { return poison_allocations_and_share_context(); }

NerveContext nerve_context() {
  static const NerveContext context = NerveContext::create();
  return context;
}

constexpr std::uint32_t cuda_poison = 0xdedededeu;

std::vector<float> run_cuda(const GeneratedKernel &k, const std::string &what) {
  CudaJitOptions options;
  options.context = cuda_context();
  const auto got = run_poisoned(CudaJitKernel::compile(k, options), what);
  for (size_t i = 0; i < got.size(); ++i)
    check(bits_of(got[i]) != cuda_poison, what + ": output " + std::to_string(i) + " written");
  return got;
}

std::vector<float> run_nerve(const GeneratedKernel &k, const std::string &what) {
  NerveOptions options;
  options.context = nerve_context();
  const auto got = run_poisoned(NerveKernel::compile(k, options), what);
  same_bits(got, run_cuda(k, what + " on CUDA"), what + " on Nerve and CUDA");
  return got;
}

std::vector<float> run(const GeneratedKernel &k, const std::string &what) {
  if (k.backend == Backend::WGSL) return run_poisoned(WebGpuKernel::compile(k), what);
  if (k.backend != Backend::CUDA) return run_poisoned(JitKernel::compile(k, native(k.backend)), what);
  return config.target == Target::Nerve ? run_nerve(k, what) : run_cuda(k, what);
}

std::shared_ptr<Tensor> random_narrow(std::vector<int> shape, StorageType type, std::uint32_t seed) {
  std::mt19937 random(seed);
  const int mantissa_bits = type == StorageType::F16 ? 10 : 7, bias = type == StorageType::F16 ? 15 : 127;
  std::vector<std::uint16_t> bits(static_cast<size_t>(checked_numel(shape)));
  for (auto &h : bits) {
    const unsigned exponent = static_cast<unsigned>(bias - 6 + int(random() % 12));
    h = static_cast<std::uint16_t>((random() & 1) << 15 | exponent << mantissa_bits |
                                   (random() & ((1u << mantissa_bits) - 1)));
  }
  const std::uint16_t specials[] = {0x0000, 0x8000, 0x0001, 0x8003};
  for (size_t i = 0; i < std::size(specials) && i < bits.size(); ++i) bits[i] = specials[i];
  return tensor(std::move(shape), type, std::move(bits));
}

std::shared_ptr<Tensor> random_floats(std::vector<int> shape, std::uint32_t seed) {
  std::mt19937 random(seed);
  std::uniform_real_distribution<float> uniform(-2, 2);
  std::vector<float> values(static_cast<size_t>(checked_numel(shape)));
  for (auto &v : values) v = uniform(random);
  return tensor(std::move(shape), std::move(values));
}

bool same_plan(const KernelPlan &a, const KernelPlan &b) {
  if (a.stages.size() != b.stages.size() || a.buffer_specs.size() != b.buffer_specs.size())
    return false;
  for (size_t i = 0; i < a.buffer_specs.size(); ++i)
    if (a.buffer_specs[i].role != b.buffer_specs[i].role || a.buffer_specs[i].shape != b.buffer_specs[i].shape)
      return false;
  for (size_t i = 0; i < a.stages.size(); ++i)
    if (!(a.stages[i].schedule == b.stages[i].schedule) ||
        a.stages[i].destination_buffer != b.stages[i].destination_buffer ||
        a.stages[i].read_buffers != b.stages[i].read_buffers)
      return false;
  return true;
}

using Launch = std::function<bool(const KernelLaunch &)>;

void expect_widened_bits(const std::string &what, const Build &build, const Tensors &inputs,
                         const Tensors &references, StorageType type, GenerateOptions options,
                         const std::string &path, const Launch &launch = {}) {
  const auto narrow = generate(build(inputs), options), wide = generate(build(references), options);
  bool declared = false;
  for (const auto &b : narrow.bindings)
    declared |= b.input == inputs[0] && b.storage == type && b.byte_size == b.numel * 2;
  check(declared, what + ": the narrow input's binding declares " + name(type));
  check(same_plan(narrow.plan, wide.plan), what + ": narrow and widened plans take the same stages");
  bool took = false;
  for (const auto &stage : narrow.plan.stages)
    took |= program_detail::stage_summary(stage).rfind(path, 0) == 0;
  check(took, what + ": the plan has a " + path + " stage");
  if (launch)
    check(std::any_of(narrow.launches.begin(), narrow.launches.end(), launch),
          what + ": a launch takes the backend's form of the path");
  same_bits(run(narrow, what + " narrow"), run(wide, what + " widened"), what);
}

struct ReadPath {
  std::string name, stage;
  std::vector<int> narrow_shape;
  Tensors others;
  Build build;
  std::function<bool(const KernelLaunch &, ScheduleMode)> cuda = {};
  std::function<bool(const KernelLaunch &, ScheduleMode)> wgsl = {};
};

std::vector<ReadPath> read_paths() {
  const auto ids = tensor({6}, {3, 0, 99, 3, 41, 7});
  return {
      {"elementwise", "mul", {32, 64}, {random_floats({32, 64}, 1)},
       [](const Tensors &t) { return t[0] * t[1]; }},
      {"odd element count", "mul", {7, 9}, {random_floats({7, 9}, 7)},
       [](const Tensors &t) { return t[0] * t[1]; }},
      {"broadcast", "add", {1, 64}, {random_floats({32, 64}, 2)},
       [](const Tensors &t) { return t[0] + t[1]; }},
      {"transposed matmul operand", "matmul", {64, 256}, {random_floats({32, 256}, 3)},
       [](const Tensors &t) { return matmul(t[1], transpose(t[0])); },
       [](const KernelLaunch &l, ScheduleMode mode) { return mode == ScheduleMode::Baseline || l.shared_bytes > 0; }},
      {"row sum, the decode mat-vec", "reduce_sum", {64, 256}, {random_floats({256}, 4)},
       [](const Tensors &t) { return sum(t[0] * t[1], {1}); }},
      {"row softmax", "div", {64, 256}, {random_floats({256}, 6)},
       [](const Tensors &t) { return nn::softmax(t[0] * t[1]); },
       [](const KernelLaunch &l, ScheduleMode mode) {
         return mode == ScheduleMode::Baseline || l.schedule.kind == ScheduleKind::CudaTreeRow;
       }},
      {"convolution filter, which neighboring invocations share", "reduce_sum", {64, 64, 3, 3},
       {random_floats({2, 64, 16, 16}, 8)},
       [](const Tensors &t) { return nn::conv2d(t[1], t[0], nullptr, 1, 1); },
       {},
       [](const KernelLaunch &l, ScheduleMode) { return l.source.find("var<workgroup>") != std::string::npos; }},
      {"gather table", "gather", {100, 16}, {ids}, [](const Tensors &t) { return gather(t[0], t[1]); }},
      {"scatter table", "scatter", {100, 16}, {ids, random_floats({6, 16}, 5)},
       [](const Tensors &t) { return scatter(t[0], t[1], t[2]); },
       [](const KernelLaunch &l, ScheduleMode) { return l.schedule.kind == ScheduleKind::CudaScatter; }},
      {"attention whose queries, keys and values are one tensor", "matmul", {2, 70, 16}, {},
       [](const Tensors &t) {
         return matmul(nn::softmax(matmul(t[0], permute(t[0], {0, 2, 1})) * tensor(0.25f)), t[0]);
       },
       {},
       [](const KernelLaunch &l, ScheduleMode mode) {
         return mode == ScheduleMode::Baseline || l.schedule.kind == ScheduleKind::WgslAttention;
       }},
  };
}

void conversions() {
  for (const Backend backend : readers())
    for (const StorageType type : narrow_types) {
      const std::string what = name(backend) + " " + name(type);
      const auto patterns = every_pattern(type);
      const auto k = generate(patterns, {backend});
      check(k.bindings[0].storage == type && k.bindings[0].byte_size == 65536 * 2,
            what + " copy reads 2-byte elements");
      const auto wide = widen(patterns);
      same_bits(run(k, what + " copy"), {wide->values().begin(), wide->values().end()},
                what + " loads every pattern as widen() does");
    }
}

// Each pattern feeds this many neighboring outputs, enough for a bf16 tile.
constexpr int readers_per_pattern = 64;

// The maximum of -infinity and each pattern is the pattern's bits. The
// reduction reads the pattern in its loop, which WGSL reads from a tile in
// workgroup memory, and -infinity before it.
void shared_read(Backend backend, StorageType type, const std::vector<std::uint16_t> &patterns,
                 const std::string &what) {
  const std::uint16_t minus_infinity = type == StorageType::F16 ? 0xFC00 : 0xFF80;
  std::vector<std::uint16_t> pairs;
  for (const auto h : patterns) pairs.insert(pairs.end(), {minus_infinity, h});
  const int rows = static_cast<int>(patterns.size());
  const auto input = tensor({rows, 1, 2}, type, pairs);
  const auto k = generate(max(expand(input, {rows, readers_per_pattern, 2}), {2}), {backend});
  if (backend == Backend::WGSL) {
    const auto &source = k.launches.at(0).source;
    const size_t body = source.find("workgroupBarrier();", source.find("workgroupBarrier();") + 1);
    check(k.launches.size() == 1 && body != std::string::npos && source.find("_tile0[", body) != std::string::npos,
          what + ": the reduction reads the patterns from workgroup memory:\n" + source);
  }
  std::vector<float> want;
  for (const auto h : patterns) {
    const std::uint32_t bits = tensor_detail::widen_bits(h, type);
    want.insert(want.end(), readers_per_pattern, std::bit_cast<float>(bits));
  }
  same_bits(run(k, what), want, what + " gives every pattern as widen() does");
}

void shared_reads() {
  for (const Backend backend : readers())
    for (const StorageType type : narrow_types) {
      const std::string what = name(backend) + " " + name(type) + " shared read";
      shared_read(backend, type, all_patterns(), what);
      // 192 invocations: the last workgroup of 128 runs past the outputs.
      shared_read(backend, type, {0x0001, 0x7E01, 0x8000}, what + " in a partial workgroup");
    }
}

void read_path_battery() {
  std::uint32_t seed = 10;
  for (const Backend backend : readers())
    for (const ScheduleMode mode : {ScheduleMode::Baseline, ScheduleMode::Default})
      for (const StorageType type : narrow_types)
        for (const auto &path : read_paths()) {
          const std::string what = name(backend) + (mode == ScheduleMode::Baseline ? " Baseline " : " Default ") +
                                   name(type) + " " + path.name;
          Tensors inputs{random_narrow(path.narrow_shape, type, seed++)}, references{widen(inputs[0])};
          inputs.insert(inputs.end(), path.others.begin(), path.others.end());
          references.insert(references.end(), path.others.begin(), path.others.end());
          GenerateOptions options{backend};
          options.schedule = mode;
          Launch launch;
          const auto &form = backend == Backend::CUDA ? path.cuda : backend == Backend::WGSL ? path.wgsl : nullptr;
          if (form) launch = [&](const KernelLaunch &l) { return form(l, mode); };
          expect_widened_bits(what, path.build, inputs, references, type, options, path.stage, launch);
        }
}

void checker_rejections() {
  const auto path = read_paths()[0];
  const auto w = random_narrow(path.narrow_shape, StorageType::BF16, 99);
  const auto wide = widen(w);
  rejects<std::runtime_error>(
      [&] {
        expect_widened_bits("host-widened", path.build, {wide, path.others[0]}, {wide, path.others[0]},
                            StorageType::BF16, {Backend::C}, path.stage);
      },
      "the check rejects a run compiled from widened values");
  std::vector<float> numbers;
  const auto bytes = w->bytes();
  for (size_t i = 0; i < bytes.size(); i += 2) {
    std::uint16_t h;
    std::memcpy(&h, bytes.data() + i, 2);
    numbers.push_back(static_cast<float>(h));
  }
  rejects<std::runtime_error>(
      [&] {
        expect_widened_bits("patterns as numbers", path.build, {w, path.others[0]},
                            {tensor(path.narrow_shape, numbers), path.others[0]}, StorageType::BF16,
                            {Backend::C}, path.stage);
      },
      "the check rejects a reference that reads the patterns as numbers");
}

void bindings() {
  const auto w = tensor({3}, StorageType::BF16, {0x3F80, 0x4000, 0xC040});
  const auto x = tensor({3}, {1, 2, 3});
  auto generated = generate(w * x);
  check(generated.source.find("const unsigned short *restrict buf0") != std::string::npos &&
            generated.source.find("intellect_bf16(buf0[") != std::string::npos,
        "C declares the bf16 parameter and widens its loads");
  const auto plain = generate(widen(w) * x).source;
  check(plain.find("intellect_") == std::string::npos && plain.find("float *restrict buf0") != std::string::npos,
        "a float32 kernel defines no widening");
  auto kernel = JitKernel::compile(generated, native(Backend::C));
  same_bits(kernel.run(), {1, 4, -9}, "a bf16 kernel runs");
  auto invalid = [](auto f, const std::string &what) {
    return rejects_exactly<std::invalid_argument>(f, what, "jit: ");
  };
  const std::vector<float> floats{1, 2, 3};
  check(invalid([&] { kernel.bind_input(0, floats); }, "float values for a bf16 input").find("bf16") !=
            std::string::npos,
        "a float span bound to a bf16 input names the storage");
  const auto message = invalid([&] { kernel.bind_input(0, x); }, "a float32 tensor for a bf16 input");
  check(message.find("f32") != std::string::npos && message.find("bf16") != std::string::npos,
        "a tensor of another storage names both: " + message);
  invalid([&] { kernel.bind_input(0, tensor({3}, StorageType::F16, {1, 2, 3})); }, "an f16 tensor for a bf16 input");
  kernel.bind_input(0, tensor({3}, StorageType::BF16, {0x4000, 0x4000, 0x4000}));
  same_bits(kernel.run(), {2, 4, 6}, "a rebound bf16 tensor");
  kernel.reset_inputs();
  same_bits(kernel.run(), {1, 4, -9}, "the retained bf16 tensor after reset");

  auto flipped = generated;
  flipped.bindings[0].storage = StorageType::F16;
  invalid([&] { JitKernel::compile(flipped, native(Backend::C)); }, "a binding whose storage disagrees with its tensor");
  auto resized = generated;
  resized.bindings[0].byte_size = 12;
  invalid([&] { JitKernel::compile(resized, native(Backend::C)); }, "a bf16 binding sized as float32");
  rejects_exactly<std::runtime_error>([] { generate(tensor({1}, {1}), {Backend::C, "intellect_bf16"}); },
                                      "a kernel named after a widening function", "codegen: ");
}

std::shared_ptr<Tensor> rebinding_graph() {
  return tensor({3}, StorageType::BF16, {0x3F80, 0x4000, 0xC040}) * tensor({3}, {1, 2, 3});
}

template <class Kernel> void rebinding(Kernel &kernel, const std::string &prefix) {
  const std::string device = name(kernel.generated().backend) + ": ";
  auto invalid = [&](auto call, const std::string &what) {
    const auto message = rejects_exactly<std::invalid_argument>(call, device + what, prefix);
    check(message.find("bf16") != std::string::npos, device + what + " names the storage: " + message);
  };
  same_bits(kernel.run(), {1, 4, -9}, device + "a bf16 kernel runs");
  const std::vector<float> values{1, 2, 3};
  invalid([&] { kernel.bind_input(0, values); }, "float values for a bf16 input");
  invalid([&] { kernel.bind_input(0, tensor({3}, {1, 2, 3})); }, "a float32 tensor for a bf16 input");
  kernel.bind_input(0, tensor({3}, StorageType::BF16, {0x3F80, 0x4000, 0x4000}));
  same_bits(kernel.run(), {1, 4, 6}, device + "a rebound bf16 tensor that differs in its last element");
  kernel.reset_inputs();
  same_bits(kernel.run(), {1, 4, -9}, device + "the retained bf16 tensor after reset");
}

template <class Input, class Kernel, class Context>
void device_bindings(Kernel kernel, const Context &context, const std::string &prefix) {
  rebinding(kernel, prefix);
  auto buffer = context.allocate({3}), output = context.allocate({3});
  buffer.upload(std::vector<float>{1, 2, 3});
  const Input inputs[] = {{0, &buffer}};
  const auto message = rejects_exactly<std::invalid_argument>([&] { kernel.run_device(inputs, output); },
                                                              "a device buffer for a bf16 input", prefix);
  check(message.find("bf16") != std::string::npos, "a device buffer for a bf16 input names the storage: " + message);
}

void device_bindings() {
  if (config.target == Target::WebGpu) {
    auto kernel = WebGpuKernel::compile(generate(rebinding_graph(), {Backend::WGSL}));
    rebinding(kernel, "webgpu: ");
    return;
  }
  const auto generated = generate(rebinding_graph(), {Backend::CUDA});
  if (config.target == Target::Nerve) {
    NerveOptions options;
    options.context = nerve_context();
    device_bindings<NerveDeviceInput>(NerveKernel::compile(generated, options), nerve_context(), "nerve: ");
    return;
  }
  CudaJitOptions options;
  options.context = cuda_context();
  device_bindings<CudaDeviceInput>(CudaJitKernel::compile(generated, options), cuda_context(), "cuda jit: ");
}

void cuda_tuning() {
  const auto w = random_narrow({64, 256}, StorageType::BF16, 43), x = random_floats({32, 256}, 44);
  CudaJitOptions options;
  options.context = cuda_context();
  options.tune.enabled = true;
  options.tune.budget = std::chrono::milliseconds(5000);
  const auto kernel = CudaJitKernel::compile(generate(matmul(x, transpose(w)), {Backend::CUDA}), options);
  const auto got = kernel.run();
  check(kernel.tuning().state == CudaTuneState::Measured,
        "tuning measures both candidates of a bf16 matmul: " + kernel.tuning().reason);
  same_bits(got, run(generate(matmul(x, transpose(widen(w))), {Backend::CUDA}), "matmul on widened weights"),
            "the tuned bf16 matmul");
}

void cuda_search() {
  const auto w = random_narrow({64, 256}, StorageType::BF16, 41), x = random_floats({256}, 42);
  GenerateOptions generate_options{Backend::CUDA};
  generate_options.schedule = ScheduleMode::Baseline;
  CompileOptions options{Device::cuda()};
  options.cuda.context = cuda_context();
  ScheduleSearchOptions search;
  search.cache_directory.clear();
  const auto found = search_schedule(generate(sum(w * x, {1}), generate_options), options, search);
  check(found.measured > 1, "the search measures plans of the bf16 kernel on CUDA");
  check(std::any_of(found.kernel.bindings.begin(), found.kernel.bindings.end(),
                    [&](const BufferBinding &b) { return b.input == w && b.storage == StorageType::BF16; }),
        "the selected kernel reads the bf16 weights");
  same_bits(run(found.kernel, "searched bf16 mat-vec"),
            run(generate(sum(widen(w) * x, {1}), generate_options), "mat-vec on widened weights"),
            "the searched bf16 mat-vec");
}

FunctionOptions function_options(bool resident, std::shared_ptr<Tensor> state) {
  FunctionOptions o;
  if (config.target == Target::Cuda) {
    o.compile = Device::cuda();
    o.compile.cuda.context = cuda_context();
  } else if (config.target == Target::Nerve) {
    o.compile = Device::nerve();
    o.compile.nerve.context = nerve_context();
  } else if (config.target == Target::WebGpu) {
    o.compile = Device::webgpu();
  } else {
    o.compile = Device::cpu();
    o.compile.native.compiler = config.cc;
    o.compile.native.work_root = config.root;
  }
  o.resident = resident;
  if (state) o.write_back = {std::move(state)};
  return o;
}

std::vector<const GeneratedKernel *> compiled_kernels(const CompiledFunction &f,
                                                      const std::vector<std::vector<int>> &shapes) {
  std::vector<const GeneratedKernel *> kernels;
  if (const auto *plan = FunctionAccess::plan(f, shapes))
    for (const auto &stage : plan->stages) kernels.push_back(&stage.kernel);
  else if (const auto *compiled = f.kernels(shapes))
    for (const auto &kernel : *compiled) kernels.push_back(&kernel.generated());
  return kernels;
}

std::vector<float> floats(const std::shared_ptr<Tensor> &t) { return {t->values().begin(), t->values().end()}; }

void functions() {
  for (const StorageType type : narrow_types)
    for (const bool resident : {false, true}) {
      const std::string what = std::string(resident ? "resident" : "borrowed") + " jit() of " + name(type);
      const auto w = random_narrow({63, 129}, type, 21), x = random_floats({129}, 22);
      std::vector<std::vector<float>> results[2];
      std::vector<float> states[2];
      std::vector<const GeneratedKernel *> kernels[2];
      std::optional<CompiledFunction> compiled[2];
      for (int wide = 0; wide < 2; ++wide) {
        const auto weights = wide ? widen(w) : w;
        const auto state = tensor({63}, std::vector<float>(63, 0.5f));
        compiled[wide].emplace(
            [weights, state](const TensorList &in) {
              const auto rows = sum(weights * in[0], {1});
              return TensorList{rows, exp(weights) * tensor(0.5f), state + rows};
            },
            function_options(resident, state));
        auto &f = *compiled[wide];
        if (resident) f.upload_state();
        for (const auto &out : f({x})) results[wide].push_back(floats(out));
        if (resident) f.download_state();
        states[wide] = floats(state);
        kernels[wide] = compiled_kernels(f, {{129}});
        check(!kernels[wide].empty(), what + " compiled its plan");
      }
      check(kernels[0].size() == kernels[1].size(), what + ": both plans run the same kernels");
      size_t reading = 0;
      for (size_t i = 0; i < kernels[0].size(); ++i) {
        check(same_plan(kernels[0][i]->plan, kernels[1][i]->plan), what + ": kernel " + std::to_string(i) + " plan");
        for (const auto &b : kernels[0][i]->bindings) reading += b.input == w && b.storage == type;
      }
      check(reading >= 2, what + ": two stages read the " + name(type) + " weights");
      for (size_t i = 0; i < results[0].size(); ++i)
        same_bits(results[0][i], results[1][i], what + " output " + std::to_string(i));
      same_bits(states[0], states[1], what + " state");

      const auto state = tensor({1}, {0});
      auto identity = jit([w, state](const TensorList &in) { return TensorList{w, in[0], state}; },
                          function_options(resident, state));
      if (resident) identity.upload_state();
      same_bits(floats(identity({x})[0]), floats(widen(w)), what + ": returning the weights widens them");
    }

  for (const StorageType type : narrow_types)
    for (const bool resident : {false, true}) {
      const std::string what = std::string(resident ? "resident" : "borrowed") + " jit() called with " + name(type);
      const auto w = random_narrow({63, 129}, type, 23), x = random_floats({129}, 24);
      std::vector<float> rows[2], states[2];
      for (int wide = 0; wide < 2; ++wide) {
        const auto state = tensor({63}, std::vector<float>(63, 0.5f));
        auto f = jit(
            [x, state](const TensorList &in) {
              const auto sums = sum(in[0] * x, {1});
              return TensorList{sums, state + sums};
            },
            function_options(resident, state));
        rows[wide] = floats(f({wide ? widen(w) : w})[0]);
        if (resident) f.download_state();
        states[wide] = floats(state);
      }
      same_bits(rows[0], rows[1], what + ": the narrow call input gives its widened copy's output");
      same_bits(states[0], states[1], what + ": and its write_back");
    }
  auto echo = jit([](const TensorList &in) { return TensorList{in[0] * tensor(2.0f), in[0]}; },
                  function_options(false, nullptr));
  for (const StorageType type : narrow_types) {
    const auto w = random_narrow({3, 5}, type, 25);
    const auto out = echo({w});
    same_bits(floats(out[1]), floats(widen(w)), name(type) + " call input returned unchanged comes back widened");
    same_bits(floats(out[0]), floats(echo({widen(w)})[0]), name(type) + " call input computes as its widened copy");
  }
  const auto again = random_narrow({3, 5}, StorageType::BF16, 26);
  same_bits(floats(echo({again})[1]), floats(widen(again)), "another bf16 call input runs the bf16 plan");
  check(echo.specializations() == 3 && echo.traces() == 3,
        "jit() traces one plan per input storage: f16, bf16 and float32 of one shape");

  if (config.target != Target::Native) return;
  ScheduleSearchOptions search;
  search.cache_directory = config.root / "search";
  set_compile_search(search);
  auto searched = jit([](const TensorList &in) { return TensorList{in[0] * tensor(2.0f)}; },
                      function_options(false, nullptr));
  check(searched({tensor({0}, StorageType::BF16, {})})[0]->shape == std::vector<int>{0},
        "the compile search traces an empty bf16 call input");
  set_compile_search(std::nullopt);

  const auto state = tensor({2}, {0, 0});
  auto resident = jit([state](const TensorList &in) { return TensorList{sum(in[0]), state + sum(in[0])}; },
                      function_options(true, state));
  resident({tensor({2}, StorageType::F16, {0x3C00, 0x4000})});
  const auto message = rejects_exactly<std::invalid_argument>(
      [&] { resident({tensor({2}, StorageType::BF16, {0x3F80, 0x4000})}); }, "a resident call with another storage",
      "function jit: ");
  check(message.find("storage types") != std::string::npos, "the refusal names storage types: " + message);

  const auto w = tensor({2}, StorageType::BF16, {0x3F80, 0x4000});
  auto f = jit([w](const TensorList &in) { return TensorList{in[0] * w}; }, function_options(false, nullptr));
  auto invalid = [](auto call, const std::string &what) {
    const auto message = rejects_exactly<std::invalid_argument>(call, what, "function jit: ");
    check(message.find("bf16") != std::string::npos, what + " names the storage: " + message);
  };
  invalid([&] { f.call_into({tensor({2}, {1, 2})}, {tensor({2}, StorageType::BF16, {0, 0})}); }, "a narrow output");
  invalid([&] { jit([](const TensorList &in) { return in; }, function_options(false, w)); }, "a narrow write_back tensor");
}

void programs() {
  using namespace program_detail;
  const auto w = random_narrow({3, 5}, StorageType::F16, 31), x = random_floats({5}, 32);
  CompileOptions options{Device::cpu()};
  options.native.compiler = config.cc;
  options.native.work_root = config.root;
  auto plan = plan_program({w * x}, generate_options(options));
  ValueId id = 0;
  while (plan.values[id].input != w) ++id;
  check(value_bytes(plan.values[id]) == 30, "an f16 value takes 2 bytes an element");
  const auto result = plan.results[0];
  ProgramExecutor program(std::move(plan), options);
  std::vector<ProgramUpload> uploads;
  for (ValueId v = 0; v < program.plan().values.size(); ++v)
    if (const auto input = program.plan().values[v].input) uploads.push_back({v, input->bytes()});
  program.upload_inputs(uploads);
  program.run();
  std::vector<float> got(15);
  const ProgramDownload download{result, got};
  program.download(std::span(&download, 1));
  same_bits(got, JitKernel::compile(widen(w) * x, {}, native(Backend::C)).run(),
            "an owned program reads its f16 upload");
  const ProgramUpload wrong{id, std::as_bytes(std::span(got)).first(28)};
  rejects<std::invalid_argument>([&] { program.upload_inputs(std::span(&wrong, 1)); }, "an upload of another size");
  std::vector<float> narrow_input(15);
  const ProgramDownload input_download{id, narrow_input};
  rejects<std::invalid_argument>([&] { program.download(std::span(&input_download, 1)); },
                                 "a float32 download of an f16 input");
}

void webgpu_programs() {
  using namespace program_detail;
  const auto w = random_narrow({3, 5}, StorageType::F16, 31), x = random_floats({5}, 32);
  const auto plan = plan_program({w * x}, {Backend::WGSL});
  ValueId id = 0;
  while (plan.values[id].input != w) ++id;
  webgpu_detail::ProgramExecutor program(plan, 0);
  std::vector<ProgramUpload> uploads;
  for (ValueId v = 0; v < plan.values.size(); ++v)
    if (const auto input = plan.values[v].input) uploads.push_back({v, input->bytes()});
  program.upload_inputs(uploads);
  program.run();
  std::vector<float> got(15);
  const ProgramDownload download{plan.results[0], got};
  program.download(std::span(&download, 1));
  same_bits(got, run(generate(widen(w) * x, {Backend::WGSL}), "WebGPU on widened weights"),
            "a WebGPU program reads its 30-byte f16 upload");
  std::vector<float> narrow_input(15);
  const ProgramDownload input_download{id, narrow_input};
  const auto message = rejects_exactly<std::invalid_argument>(
      [&] { program.download(std::span(&input_download, 1)); }, "a float32 download of an f16 input",
      "webgpu program: ");
  check(message.find("f16") != std::string::npos, "the refused download names the storage: " + message);
}

void viewer_preview() {
  const auto trace = config.root / "trace.json";
  viz::enable();
  generate(tensor({2}, StorageType::F16, {0x3C00, 0xC000}) * tensor({2}, {1, 1}));
  viz::save(trace);
  viz::enable(false);
  viz::clear();
  std::ifstream in(trace);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  check(text.find("f16 values [1, -2]") != std::string::npos, "the viewer previews an f16 input widened");
}
}

int main(int argc, char **argv) {
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--require-llvm") config.required_llvm = true;
      else if (a == "--cuda") config.target = Target::Cuda;
      else if (a == "--nerve") config.target = Target::Nerve;
      else if (a == "--webgpu") config.target = Target::WebGpu;
      else if (a == "--require") config.required = true;
      else if (i + 1 < argc && a == "--work-root") config.root = argv[++i];
      else if (i + 1 < argc && a == "--cc") config.cc = argv[++i];
      else if (i + 1 < argc && a == "--clang") config.clang = argv[++i];
      else throw std::runtime_error("unknown/incomplete argument: " + a);
    }
    if (config.target == Target::WebGpu) {
      const auto available = webgpu_availability();
      if (!available.available) {
        std::cout << available.reason << '\n';
        return config.required ? 1 : 77;
      }
      webgpu_detail::test::upload_output_before_run(true);
      conversions();
      shared_reads();
      read_path_battery();
      device_bindings();
      functions();
      webgpu_programs();
      std::cout << "Storage on WebGPU (" << available.reason << "): " << checks << " checks passed\n";
      return 0;
    }
    if (config.target != Target::Native) {
      auto available = CudaJitKernel::availability();
      if (available.available && config.target == Target::Nerve) {
        const auto nerve = nerve_availability();
        available = {nerve.available, nerve.reason};
      }
      if (!available.available) {
        std::cout << available.reason << '\n';
        return config.required ? 1 : 77;
      }
      conversions();
      shared_reads();
      read_path_battery();
      device_bindings();
      functions();
      if (config.target == Target::Cuda) {
        cuda_tuning();
        cuda_search();
      }
      std::cout << "Storage on " << name(Backend::CUDA) << ": " << checks << " checks passed\n";
      return 0;
    }
    check(!config.root.empty() && !config.cc.empty(), "required test arguments");
    if (config.clang.empty()) check(!config.required_llvm, "required LLVM compiler absent");
    fs::remove_all(config.root);
    fs::create_directories(config.root);
    widen_matches_definition();
    tensors();
    backend_inventory();
    conversions();
    shared_reads();
    read_path_battery();
    checker_rejections();
    bindings();
    viewer_preview();
    functions();
    programs();
    fs::remove_all(config.root);
    std::cout << "Storage: " << checks << " checks passed (LLVM "
              << (config.clang.empty() ? "absent" : "on") << ")\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Storage failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
