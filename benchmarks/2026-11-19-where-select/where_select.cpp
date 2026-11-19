//   intellect where_select.cpp [--samples N] [--kernels a,b] [--cache DIR] [--reject C|LLVM|CUDA] > pass.csv
// Prints kernel,backend,source_hash,output_hash,median_ms for KERNELS.md's
// graphs on C, LLVM and CUDA, and the hashes alone on Nerve. --samples 0
// compiles and checks without timing. --reject times sigmoid on one backend
// with the kernel of sigmoid(-x) in its place, which must fail. README.md
// describes the method.
#include "intellect.hpp"
#include "backends/cuda/runtime_internal.hpp"
#include "nerve_poisoned.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

using namespace nn;

namespace {
constexpr uint32_t host_poison = 0xffa5a5a5u;
constexpr uint32_t device_poison = 0x7fa5a5a5u;

uint64_t fnv1a(const void *data, size_t bytes, uint64_t h = 1469598103934665603ull) {
  for (size_t i = 0; i < bytes; i++) h = (h ^ static_cast<const unsigned char *>(data)[i]) * 1099511628211ull;
  return h;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

size_t numel(const std::vector<int> &shape) {
  size_t n = 1;
  for (int d : shape) n *= size_t(d);
  return n;
}

TensorPtr values(std::vector<int> shape, uint32_t salt, bool nan) {
  std::vector<float> v(numel(shape));
  for (size_t i = 0; i < v.size(); i++) {
    const uint32_t h = (uint32_t(i) + salt * 0x9e3779b9u) * 2654435761u;
    v[i] = float(int(h % 2001) - 1000) / 397.0f;
    if (i % 4099 == 7) v[i] = -0.0f;
    if (nan && i % 65521 == 11) v[i] = std::numeric_limits<float>::quiet_NaN();
  }
  return tensor(std::move(shape), std::move(v));
}

TensorPtr input(std::vector<int> shape, uint32_t salt) { return values(std::move(shape), salt, true); }
TensorPtr input_without_nan(std::vector<int> shape, uint32_t salt) { return values(std::move(shape), salt, false); }

TensorPtr ids(int count, int rows) {
  std::vector<float> v(static_cast<size_t>(count));
  for (int i = 0; i < count; i++) v[size_t(i)] = float(i * 7919LL % std::max(1, rows / 3));
  return tensor({count}, std::move(v));
}

struct Graph {
  std::string name;
  std::vector<TensorPtr> outputs;
  TensorPtr wrong;
};

std::vector<Graph> kernels() {
  std::vector<Graph> g;
  const std::vector<int> square{1024, 1024};
  {
    auto x = input(square, 1);
    g.push_back({"sigmoid", {sigmoid(x)}, sigmoid(-x)});
  }
  {
    auto p = input(square, 2);
    g.push_back({"huber_grad", gradients(huber_loss(p, input(square, 3)), {p})});
  }
  {
    std::vector<float> t(numel(square));
    for (size_t i = 0; i < t.size(); i++) t[i] = float((i * 2654435761u + 5) % 1001) / 1000.0f;
    g.push_back({"bce_logits", {binary_cross_entropy_with_logits(input_without_nan(square, 4), tensor(square, t))}});
  }
  {
    auto a = input(square, 6), b = input(square, 7);
    g.push_back({"pow_grad", gradients(sum(pow(a, b)), {a, b})});
  }
  {
    auto a = input(square, 8);
    auto b = input(square, 9);
    const std::span<float> av = a->values(), bv = b->values();
    for (size_t i = 0; i < bv.size(); i += 7) bv[i] = av[i];
    g.push_back({"maximum_grad", gradients(sum(maximum(a, b)), {a, b})});
  }
  {
    auto x = input(square, 10);
    g.push_back({"relu_grad", gradients(sum(relu(x) * input(square, 11)), {x})});
  }
  {
    auto x = input(square, 12);
    g.push_back({"leaky_relu_grad", gradients(sum(leaky_relu(x) * input(square, 13)), {x})});
  }
  g.push_back({"dropout", {dropout(input(square, 14), 0.5f)}});
  {
    auto x = input({8, 64, 64, 64}, 15);
    g.push_back({"max_pool_grad", gradients(sum(max_pool2d(x, 2) * input({8, 64, 32, 32}, 16)), {x})});
  }
  {
    std::vector<float> causal(512 * 512);
    for (int i = 0; i < 512; i++)
      for (int j = 0; j < 512; j++) causal[size_t(i) * 512 + size_t(j)] = j <= i ? 1.0f : 0.0f;
    auto masked = where(tensor({512, 512}, causal), input({8, 512, 512}, 17),
                        tensor(-std::numeric_limits<float>::infinity()));
    g.push_back({"causal_softmax", {softmax(masked)}});
  }
  {
    auto z = input({512, 8192}, 18);
    std::vector<float> labels(512);
    for (int i = 0; i < 512; i++) labels[size_t(i)] = float(i * 7919 % 8192);
    g.push_back({"cross_entropy_grad",
                 gradients(sparse_categorical_crossentropy(z, tensor({512}, labels)), {z})});
  }
  {
    auto x = input(square, 19);
    g.push_back({"clamp_grad", gradients(sum(clamp(x, -1.0f, 1.0f) * input(square, 20)), {x})});
  }
  g.push_back({"scatter_narrow", {scatter_add(zeros({524288, 8}), ids(1024, 524288), input({1024, 8}, 21), 0)}});
  g.push_back({"scatter_axis1", {scatter_add(zeros({256, 4096}), ids(64, 4096), input({256, 64}, 22), 1)}});
  {
    auto table = input({8000, 64}, 23);
    g.push_back({"embedding_grad",
                 gradients(sum(gather(table, ids(1024, 8000)) * input({1024, 64}, 24)), {table})});
  }
  g.push_back({"pad", {pad(input({64, 256, 256}, 25), {{0, 0}, {1, 1}, {1, 1}})}});
  return g;
}

enum class Target { C, LLVM, CUDA, Nerve };
const char *target_name(Target t) {
  switch (t) {
  case Target::C: return "C";
  case Target::LLVM: return "LLVM";
  case Target::CUDA: return "CUDA";
  case Target::Nerve: return "Nerve";
  }
  return "?";
}

struct Part {
  std::variant<Kernel, CudaJitKernel> executor;
  std::vector<float> out;
  std::vector<float> first;
};

struct Unit {
  std::string name;
  Target target;
  std::vector<Part> parts;
  uint64_t source_hash = 0, output_hash = 0;
  size_t calls = 1;
  std::vector<double> samples;
  std::string label() const { return name + " on " + target_name(target); }
};

Part compile_part(const TensorPtr &output, Target target, const std::string &cache) {
  GenerateOptions g;
  g.backend = target == Target::C ? genType::C : target == Target::LLVM ? genType::LLVM : genType::CUDA;
  GeneratedKernel generated = generate(output, g);
  std::vector<float> out(numel(output->shape));
  if (target == Target::CUDA) {
    CudaJitOptions o;
    o.compile_cache_directory = cache + "/ptx";
    return {CudaJitKernel::compile(std::move(generated), o), std::move(out), {}};
  }
  if (target == Target::Nerve) {
    CompileOptions o{Device::nerve(0)};
    o.nerve.compile_cache_directory = cache + "/cubin";
    return {Kernel::compile(std::move(generated), o), std::move(out), {}};
  }
  return {Kernel::compile(std::move(generated)), std::move(out), {}};
}

std::string source_of(const TensorPtr &output, Target target) {
  GenerateOptions g;
  g.backend = target == Target::C ? genType::C : target == Target::LLVM ? genType::LLVM : genType::CUDA;
  return generate(output, g).source;
}

double run(Unit &u, size_t calls) {
  double ms = 0;
  for (Part &p : u.parts) {
    std::fill(p.out.begin(), p.out.end(), std::bit_cast<float>(host_poison));
    if (auto *k = std::get_if<CudaJitKernel>(&p.executor)) {
      k->run_batched_into(p.out, calls);
      ms += k->timings().execution_ms;
    } else {
      const Kernel &kernel = std::get<Kernel>(p.executor);
      const auto start = std::chrono::steady_clock::now();
      for (size_t c = 0; c < calls; c++) kernel.run_into(p.out);
      ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
  }
  return ms / double(calls);
}

void check_written(const Unit &u, const Part &p) {
  for (float v : p.out) {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    if (bits == host_poison || bits == device_poison)
      throw std::runtime_error(u.label() + ": an output element was never written");
  }
}

void check_same(const Unit &u) {
  for (const Part &p : u.parts)
    if (std::memcmp(p.out.data(), p.first.data(), p.out.size() * sizeof(float)) != 0)
      throw std::runtime_error(u.label() + ": a timed batch's output differs from its first output");
}

std::vector<std::string> split(const std::string &list) {
  std::vector<std::string> names;
  std::stringstream in(list);
  for (std::string name; std::getline(in, name, ',');) names.push_back(name);
  return names;
}
} // namespace

int main(int argc, char **argv) try {
  int samples = 9;
  std::vector<std::string> only;
  std::string cache = "where-select-cache";
  std::optional<Target> reject;
  for (int i = 1; i < argc; i++) {
    const std::string option = argv[i];
    if (option == "--samples" && i + 1 < argc) samples = std::stoi(argv[++i]);
    else if (option == "--kernels" && i + 1 < argc) only = split(argv[++i]);
    else if (option == "--cache" && i + 1 < argc) cache = argv[++i];
    else if (option == "--reject" && i + 1 < argc) {
      const std::string t = argv[++i];
      reject = t == "C" ? Target::C : t == "LLVM" ? Target::LLVM : t == "CUDA" ? Target::CUDA
             : throw std::invalid_argument("--reject takes C, LLVM or CUDA");
    } else if (option == "--none") return 0;
    else throw std::invalid_argument("unknown option " + option);
  }
  set_cpu_threads(1);
  if (cpu_threads() != 1) throw std::runtime_error("could not limit the CPU kernels to one thread");
  const cuda_detail::OutputFill device_fill(device_poison);
  manual_seed(161);

  std::vector<Target> targets{Target::C, Target::LLVM, Target::CUDA};
  if (reject) {
    targets = {*reject};
    only = {"sigmoid"};
    samples = 1;
  }
  const auto nerve = nerve_availability();
  if (!reject && nerve.available) targets.push_back(Target::Nerve);
  if (!reject && !nerve.available) std::fprintf(stderr, "where_select: Nerve skipped: %s\n", nerve.reason.c_str());

  const std::vector<Graph> graphs = kernels();
  for (const std::string &name : only)
    if (std::none_of(graphs.begin(), graphs.end(), [&](const Graph &g) { return g.name == name; }))
      throw std::invalid_argument("no kernel named " + name);
  std::vector<Unit> units;
  for (const Graph &g : graphs) {
    if (!only.empty() && std::find(only.begin(), only.end(), g.name) == only.end()) continue;
    for (Target t : targets) {
      Unit u{g.name, t, {}};
      uint64_t h = fnv1a(nullptr, 0);
      for (const TensorPtr &out : g.outputs) {
        const std::string source = source_of(out, t == Target::Nerve ? Target::CUDA : t);
        h = fnv1a(source.data(), source.size(), h);
        u.parts.push_back(compile_part(out, t, cache));
      }
      u.source_hash = h;
      units.push_back(std::move(u));
    }
  }

  for (Unit &u : units) {
    if (u.target == Target::Nerve)
      for (Part &p : u.parts) p.out = nerve_poisoned(std::get<Kernel>(p.executor).nerve(), u.label());
    else
      run(u, 1);
    u.output_hash = fnv1a(nullptr, 0);
    for (Part &p : u.parts) {
      check_written(u, p);
      p.first = p.out;
      u.output_hash = fnv1a(p.out.data(), p.out.size() * sizeof(float), u.output_hash);
    }
  }
  if (reject) {
    Part wrong = compile_part(graphs.front().wrong, *reject, cache);
    wrong.first = std::move(units[0].parts[0].first);
    units[0].parts[0] = std::move(wrong);
  }

  std::vector<Unit *> timed;
  for (Unit &u : units)
    if (u.target != Target::Nerve) timed.push_back(&u);
  if (samples > 0)
    for (Unit *u : timed) {
      run(*u, 1);
      check_same(*u);
      const double per_call = run(*u, 3);
      check_same(*u);
      u->calls = std::clamp<size_t>(size_t(20.0 / std::max(per_call, 1e-4)), 1, 20000);
    }
  for (int i = 0; i < samples; i++)
    for (size_t turn = 0; turn < timed.size(); turn++) {
      Unit &u = *timed[(turn + size_t(i)) % timed.size()];
      u.samples.push_back(run(u, u.calls));
      check_same(u);
    }

  std::printf("kernel,backend,source_hash,output_hash,median_ms\n");
  for (const Unit &u : units) {
    std::printf("%s,%s,%016llx,%016llx,", u.name.c_str(), target_name(u.target),
                (unsigned long long)u.source_hash, (unsigned long long)u.output_hash);
    if (u.samples.empty()) std::printf("\n");
    else std::printf("%.5f\n", median(u.samples));
  }
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "where_select: %s\n", e.what());
  return 1;
}
