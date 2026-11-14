#ifndef SCHEDULE_SEARCH_INTERNAL_HPP
#define SCHEDULE_SEARCH_INTERNAL_HPP

#include "runtime/schedule_search.hpp"
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace schedule_search_detail {
using Measure =
    std::function<std::vector<std::optional<double>>(const std::vector<KernelPlan> &)>;

using Observe = std::function<void(int round, size_t stage, const std::vector<KernelPlan> &plans,
                                   const std::vector<std::optional<double>> &times,
                                   const std::vector<size_t> &kept)>;

struct Selection {
  KernelPlan plan;
  double requested_ms = 0, selected_ms = 0;
  int rounds = 0;
  bool complete = true;
};

inline constexpr int search_rounds = 4;
inline constexpr size_t batch_moves = 4;

Selection beam_search(const KernelPlan &requested, Backend backend, int beam,
                      const Measure &measure, const std::function<bool()> &expired,
                      SumOrder sums = SumOrder::Strict, const Observe &observe = {});

class Bench {
public:
  Bench(GeneratedKernel requested, CompileOptions options, std::function<bool()> expired);
  ~Bench();
  std::vector<std::optional<double>> measure(const std::vector<KernelPlan> &plans);
  size_t measured() const;
  size_t rejected() const;
  std::function<GeneratedKernel(KernelPlan)> render;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};
}

#endif
