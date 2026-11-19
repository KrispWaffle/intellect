#include "intellect.hpp"
#include "../../../tests/support/numeric_cases.cpp"
#include "../../../tests/support/schedule_cases.hpp"
#define main pytorch_cases_main
#include "../../../tests/nn/pytorch_cases.cpp"
#undef main
#include "backends/cuda/runtime_internal.hpp"
#include "../nerve_poisoned.hpp"
#include <cstdio>

#include <fstream>
#include <set>
#include <cstring>
static unsigned long long fnv_bits(const std::vector<float> &v) {
  unsigned long long h = 1469598103934665603ull;
  for (float f : v) { unsigned u; std::memcpy(&u, &f, 4); for (int b = 0; b < 4; b++) h = (h ^ ((u >> (8 * b)) & 0xff)) * 1099511628211ull; }
  return h;
}
// Two runs into different poisons must agree bit for bit, so an element that
// no run wrote fails. CUDA fills its device output with the host span's poison.
static std::vector<float> run_checked(const Kernel &kernel, const std::string &label, const std::string &what) {
  if (label == "Nerve") return nerve_poisoned(kernel.nerve(), what);
  if (label == "C") return run_poisoned(kernel, what);
  return poisoned(kernel.generated().bindings.back().numel, what, [&](std::span<float> out) {
    const cuda_detail::OutputFill fill(out.empty() ? 0 : std::bit_cast<std::uint32_t>(out.front()));
    kernel.run_into(out);
  });
}
static std::set<std::string> wanted_names;
static size_t hashed = 0, failed = 0;
static void run_all(const std::string &name, const TensorPtr &root) {
  if (!wanted_names.count(name)) return;
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
    const char *m = mode == ScheduleMode::Baseline ? "Baseline" : "Default";
    struct Target { const char *label; genType backend; Device device; };
    for (const Target &t : {Target{"C", genType::C, Device::cpu()}, Target{"CUDA", genType::CUDA, Device::cuda()},
                            Target{"Nerve", genType::CUDA, Device::nerve()}}) {
      try {
        GenerateOptions o{t.backend};
        o.schedule = mode;
        auto k = generate(root, o);
        const auto kernel = Kernel::compile(std::move(k), CompileOptions(t.device));
        const auto out = run_checked(kernel, t.label, name + " | " + m + " | " + t.label);
        if (std::printf("BITS %s | %s | %s | %zu %016llx\n", name.c_str(), m, t.label, out.size(), fnv_bits(out)) < 0 ||
            std::fflush(stdout) != 0)
          throw std::runtime_error("could not write the hash");
        ++hashed;
      } catch (const std::exception &e) {
        std::printf("ERROR %s | %s | %s | %s\n", name.c_str(), m, t.label, e.what());
        ++failed;
      }
      std::fflush(stdout);
    }
  }
}
static void forward_and_gradients(const std::string &name, const TensorPtr &out, const Tensors &wanted) {
  run_all(name + " forward", out);
  if (wanted.empty()) return;
  const auto grads = gradients(sum(out), wanted);
  for (size_t i = 0; i < grads.size(); i++)
    if (grads[i]) run_all(name + " gradient " + std::to_string(i), grads[i]);
}
int main() {
  std::ifstream list("changed.txt");
  for (std::string line; std::getline(list, line);) wanted_names.insert(line);

  auto tensors = [](const Hosts &hosts) {
    Tensors t;
    for (const auto &h : hosts) t.push_back(std::make_shared<Tensor>(h.shape, h.values));
    return t;
  };
  for (const auto &c : numeric_cases()) {
    auto in = tensors(c.inputs);
    forward_and_gradients("numeric " + c.name, c.build(in), in);
  }
  for (const auto &c : schedule_cases()) {
    auto in = tensors(c.numeric.inputs);
    forward_and_gradients("schedule " + c.numeric.name, c.numeric.build(in), in);
  }
  for (const auto &c : cases()) {
    Tensors in, wanted;
    for (const auto &i : c.inputs) {
      in.push_back(tensor(i.shape, i.values));
      if (i.differentiable) wanted.push_back(in.back());
    }
    forward_and_gradients("pytorch " + c.name, c.build(in), wanted);
  }
  const size_t expected = wanted_names.size() * 2 * 3;
  if (expected == 0 || failed || hashed != expected) {
    std::fprintf(stderr, "run_dump: %zu of %zu outputs hashed, %zu failed\n", hashed, expected, failed);
    return 1;
  }
  return 0;
}
