#ifndef SCHEDULE_SEARCH_INTERNAL_HPP
#define SCHEDULE_SEARCH_INTERNAL_HPP

#include "runtime/schedule_search.hpp"
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace schedule_search_detail {
// The time in ms of each plan, measured together; nullopt for a rejected
// plan. Empty when the budget ran out before the batch finished. plans[0] is
// the requested plan.
using Measure =
    std::function<std::vector<std::optional<double>>(const std::vector<KernelPlan> &)>;

struct Selection {
  KernelPlan plan;
  double requested_ms = 0, selected_ms = 0;
  bool complete = true;
};

// Visits the stages by decreasing work. For each, measures the requested plan
// and every kept plan under each of the stage's candidates, then keeps the
// `beam` fastest. Returns the fastest plan of the last measured batch if it
// took at most 98% of the requested plan's time in that batch, else the
// requested plan. sums is the order schedule_candidates lists candidates under.
Selection beam_search(const KernelPlan &requested, Backend backend, int beam,
                      const Measure &measure, const std::function<bool()> &expired,
                      SumOrder sums = SumOrder::Strict);

// Compiles, checks and times plans of one kernel on one device.
class Bench {
public:
  Bench(GeneratedKernel requested, CompileOptions options, std::function<bool()> expired);
  ~Bench();
  std::vector<std::optional<double>> measure(const std::vector<KernelPlan> &plans);
  size_t measured() const;
  size_t rejected() const;
  // The requested kernel under plan. Tests replace it to inject a bad kernel.
  std::function<GeneratedKernel(KernelPlan)> render;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};
} // namespace schedule_search_detail

#endif
