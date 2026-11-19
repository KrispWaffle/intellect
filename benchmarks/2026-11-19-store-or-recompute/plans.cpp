// Usage: plans [KEY_SUBSTRING]
#include "cases.hpp"
#include <iostream>
#include <map>
#include <sstream>

namespace {
std::map<const IOp *, size_t> ordinals(const IOpPtr &root) {
  std::map<const IOp *, size_t> result;
  std::vector<const IOp *> pending{root.get()};
  while (!pending.empty()) {
    const IOp *node = pending.back();
    pending.pop_back();
    if (!result.emplace(node, result.size()).second)
      continue;
    for (auto it = node->src.rbegin(); it != node->src.rend(); ++it)
      pending.push_back(it->get());
  }
  return result;
}

std::string plan_text(const KernelPlan &plan) {
  const auto id = ordinals(plan.root);
  auto name = [&](const IOpPtr &node) {
    auto it = id.find(node.get());
    return it == id.end() ? std::string("?") : std::to_string(it->second);
  };
  long long scratch = 0;
  for (const auto &buffer : plan.buffer_specs)
    if (buffer.role == BufferRole::Scratch)
      scratch += checked_numel(buffer.shape);
  std::ostringstream out;
  out << plan.stages.size() << " stages, " << scratch << " scratch floats:";
  for (const auto &stage : plan.stages) {
    out << " [" << op_to_str(stage.value->op) << " #" << name(stage.value) << " "
        << shape_to_str(stage.value->shape) << " " << schedule_text(stage.schedule);
    if (stage.compute && stage.compute != stage.value)
      out << " compute #" << name(stage.compute);
    out << " reads " << stage.read_buffers.size() << " (" << stage.reason << ")]";
  }
  return out.str();
}
}

int main(int argc, char **argv) {
  const std::string only = argc > 1 ? argv[1] : "";
  const std::pair<genType, const char *> backends[] = {
      {genType::C, "C"}, {genType::LLVM, "LLVM"}, {genType::ASM, "ASM"},
      {genType::CUDA, "CUDA"}, {genType::WGSL, "WGSL"}};
  const std::pair<ScheduleMode, const char *> modes[] = {
      {ScheduleMode::Baseline, "Baseline"}, {ScheduleMode::Default, "Default"}};
  for (const auto &[key, graph] : store_or_recompute::all_graphs()) {
    if (key.find(only) == std::string::npos)
      continue;
    for (const auto &[backend, backend_name] : backends)
      for (const auto &[mode, mode_name] : modes) {
        std::cout << key << "\t" << backend_name << "\t" << mode_name << "\t";
        try {
          GenerateOptions options{backend};
          options.schedule = mode;
          std::cout << plan_text(generate(graph(), options).plan) << "\n";
        } catch (const std::exception &e) {
          std::cout << "throws: " << e.what() << "\n";
        }
      }
  }
}
