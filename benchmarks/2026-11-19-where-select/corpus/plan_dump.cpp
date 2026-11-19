#include "intellect.hpp"
#include "../../../tests/support/numeric_cases.cpp"
#include "../../../tests/support/schedule_cases.hpp"
#define main pytorch_cases_main
#include "../../../tests/nn/pytorch_cases.cpp"
#undef main
#include <cstdio>

static unsigned long long fnv(const std::string &s) {
  unsigned long long h = 1469598103934665603ull;
  for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
  return h;
}

static void dump(const std::string &name, const TensorPtr &root) {
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
    const char *m = mode == ScheduleMode::Baseline ? "Baseline" : "Default";
    try {
      GenerateOptions o{genType::CUDA};
      o.schedule = mode;
      const auto k = generate(root, o);
      std::printf("PLAN %s | %s |", name.c_str(), m);
      for (const auto &s : k.plan.stages)
        std::printf(" [%s%s %s %d '%s']", op_to_str(s.value->op).c_str(), shape_to_str(s.value->shape).c_str(),
                    schedule_text(s.schedule).c_str(), s.schedule.row_threads, s.reason.c_str());
      for (const auto &l : k.launches)
        std::printf(" <%u,%u,%u>", l.grid_x, l.block_x, l.shared_bytes);
      std::printf("\nCUDA %s | %s | %016llx\n", name.c_str(), m, fnv(k.source));
      GenerateOptions c{genType::C};
      c.schedule = mode;
      std::printf("C %s | %s | %016llx\n", name.c_str(), m, fnv(generate(root, c).source));
    } catch (const std::exception &e) {
      std::printf("ERROR %s | %s | %s\n", name.c_str(), m, e.what());
    }
  }
}

static void forward_and_gradients(const std::string &name, const TensorPtr &out, const Tensors &wanted) {
  dump(name + " forward", out);
  if (wanted.empty()) return;
  try {
    const auto grads = gradients(sum(out), wanted);
    for (size_t i = 0; i < grads.size(); i++)
      if (grads[i]) dump(name + " gradient " + std::to_string(i), grads[i]);
  } catch (const std::exception &e) {
    std::printf("NOGRAD %s | %s\n", name.c_str(), e.what());
  }
}

int main() {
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
  return 0;
}
