#include "runtime/placement.hpp"
#include "compiler/graph.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace placement_detail {
namespace {
std::string name(Device device) {
  const std::string ordinal = " " + std::to_string(device.ordinal());
  switch (device.kind()) {
  case Device::Kind::CPU: return "the CPU";
  case Device::Kind::CUDA: return "CUDA device" + ordinal;
  case Device::Kind::WebGPU: return "WebGPU adapter" + ordinal;
  case Device::Kind::Nerve: return "Nerve device" + ordinal;
  }
  return "a device";
}

Tensors sources_first(const Tensors &roots) {
  Tensors order;
  std::unordered_set<const Tensor *> seen;
  std::vector<std::pair<std::shared_ptr<Tensor>, size_t>> open;
  for (const auto &root : roots) {
    if (seen.insert(root.get()).second)
      open.emplace_back(root, 0);
    while (!open.empty()) {
      auto &[node, next] = open.back();
      if (next == node->src.size()) {
        order.push_back(node);
        open.pop_back();
        continue;
      }
      const auto source = node->src[next++];
      if (source && seen.insert(source.get()).second)
        open.emplace_back(source, 0);
    }
  }
  return order;
}

struct Site {
  Device device;
  int handovers = 0;
  bool operator==(const Site &) const = default;
};
}

Split split_by_device(const Tensors &results, int traced_from, Device own, const Updates &updates) {
  const Tensors order = sources_first(results);
  if (std::none_of(order.begin(), order.end(), [&](const auto &node) {
        return node->op == Op::ARRAY && node->device && *node->device != own;
      }))
    return {{}, results, false};

  std::unordered_map<const Tensor *, Site> sites;
  auto site_of = [&](const std::shared_ptr<Tensor> &node) {
    const auto found = sites.find(node.get());
    return found == sites.end() ? nullptr : &found->second;
  };
  // A view is a value of one captured tensor and constants, such as a
  // transposed or scaled weight. It counts as that tensor and belongs to no
  // part: each operation that reads it is held to the tensor's device and
  // computes the view in its own program, so the weight never crosses.
  struct View {
    Device device;
    const Tensor *tensor;
  };
  std::unordered_set<const Tensor *> constants;
  std::unordered_map<const Tensor *, View> views;
  std::unordered_map<const Tensor *, std::vector<Site>> readers;
  auto view_of = [&](const std::shared_ptr<Tensor> &source) -> std::optional<View> {
    if (source->op == Op::ARRAY)
      return source->device || source->id < traced_from
                 ? std::optional(View{source->device.value_or(own), source.get()})
                 : std::nullopt;
    const auto found = views.find(source.get());
    return found == views.end() ? std::nullopt : std::optional(found->second);
  };
  for (const auto &node : order) {
    if (node->op == Op::ARRAY)
      continue;
    std::optional<Device> held;
    std::vector<Device> operands;
    std::vector<const Tensor *> tensors;
    bool rest_constant = true;
    for (const auto &source : node->src) {
      if (!source)
        continue;
      if (const auto view = view_of(source)) {
        if (held && *held != view->device)
          throw std::invalid_argument("function jit: one " + std::string(op_to_str(node->op)) +
                                      " operation reads tensors on " + name(*held) + " and on " +
                                      name(view->device) + "; place() them on one device");
        held = view->device;
        tensors.push_back(view->tensor);
        continue;
      }
      if (constants.contains(source.get()))
        continue;
      rest_constant = false;
      if (const Site *site = site_of(source))
        if (std::find(operands.begin(), operands.end(), site->device) == operands.end())
          operands.push_back(site->device);
    }
    if (node->op == Op::CONST || (!held && rest_constant && !node->src.empty())) {
      constants.insert(node.get());
      continue;
    }
    if (held && tensors.size() == 1 && rest_constant) {
      views.insert({node.get(), {*held, tensors.front()}});
      continue;
    }
    auto handovers_on = [&](Device device) {
      int most = 0;
      for (const auto &source : node->src)
        if (const Site *site = site_of(source))
          most = std::max(most, site->handovers + (site->device != device));
      return most;
    };
    auto fewest_handovers = [&] {
      Device best = operands.front();
      for (const Device device : operands)
        if (handovers_on(device) < handovers_on(best) || (handovers_on(device) == handovers_on(best) && device == own))
          best = device;
      return best;
    };
    if (!held && operands.empty())
      continue;
    const Site site{held ? *held : fewest_handovers(), 0};
    const Site placed{site.device, handovers_on(site.device)};
    sites.insert({node.get(), placed});
    for (const Tensor *tensor : tensors)
      if (auto &read = readers[tensor]; std::find(read.begin(), read.end(), placed) == read.end())
        read.push_back(placed);
  }

  // A view the function returns needs a program to compute it, and a
  // resident tensor must be read and replaced in one program. So the view
  // goes to the one part that already reads its tensor, or else to the part
  // on the tensor's device that computes its replacement, which may itself
  // be a view placed this way. Without either, a tensor on the function's
  // device leaves the view to the function's own program, and one on another
  // device gets a part there.
  Tensors returned;
  for (const auto &result : results)
    if (views.contains(result.get()) && std::find(returned.begin(), returned.end(), result) == returned.end())
      returned.push_back(result);
  auto beside_its_tensor = [&](const View &view) -> const Site * {
    if (const auto &read = readers[view.tensor]; read.size() == 1)
      return &read.front();
    for (const auto &[kept, next] : updates)
      if (const auto site = sites.find(next); kept == view.tensor && site != sites.end() && site->second.device == view.device)
        return &site->second;
    return nullptr;
  };
  for (bool placed = true; placed;) {
    placed = false;
    for (const auto &result : returned)
      if (const Site *site = sites.contains(result.get()) ? nullptr : beside_its_tensor(views.at(result.get()))) {
        sites.insert({result.get(), *site});
        placed = true;
      }
  }
  for (const auto &result : returned)
    if (const View &view = views.at(result.get()); view.device != own)
      sites.insert({result.get(), {view.device, 0}});

  std::vector<Site> part_sites;
  for (const auto &node : order)
    if (const Site *site = site_of(node))
      if (std::find(part_sites.begin(), part_sites.end(), *site) == part_sites.end())
        part_sites.push_back(*site);
  std::stable_sort(part_sites.begin(), part_sites.end(),
                   [](const Site &a, const Site &b) { return a.handovers < b.handovers; });
  Split split{{}, {}, true};
  for (const Site &site : part_sites)
    split.parts.push_back({site.device, {}, {}});
  auto part_of = [&](const Site &site) -> Part & {
    return split.parts[size_t(std::find(part_sites.begin(), part_sites.end(), site) - part_sites.begin())];
  };

  std::unordered_map<const Tensor *, std::shared_ptr<Tensor>> copies, handoffs;
  auto handoff_of = [&](const std::shared_ptr<Tensor> &node) {
    auto &handoff = handoffs[node.get()];
    if (!handoff) {
      handoff = zeros(node->shape);
      Part &part = part_of(*site_of(node));
      part.values.push_back(copies.at(node.get()));
      part.handoff.push_back(handoff);
    }
    return handoff;
  };
  for (const auto &node : order) {
    const Site *site = site_of(node);
    if (!site)
      continue;
    Tensors sources;
    for (const auto &source : node->src) {
      const Site *from = views.contains(source.get()) ? nullptr : site_of(source);
      sources.push_back(!from ? source : *from == *site ? copies.at(source.get()) : handoff_of(source));
    }
    copies[node.get()] = sources == node->src ? node : tensor_detail::with_sources(*node, std::move(sources));
  }
  for (const auto &result : results)
    split.results.push_back(site_of(result) ? handoff_of(result) : result);
  return split;
}
}
