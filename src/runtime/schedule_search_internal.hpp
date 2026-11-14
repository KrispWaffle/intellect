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

// Told of each batch a search measured: the round, from 1, and the stage
// whose moves the batch holds; its plans; each plan's time, nullopt for a
// rejected one; and the indexes of the plans the search kept from it.
using Observe = std::function<void(int round, size_t stage, const std::vector<KernelPlan> &plans,
                                   const std::vector<std::optional<double>> &times,
                                   const std::vector<size_t> &kept)>;

struct Selection {
  KernelPlan plan;
  double requested_ms = 0, selected_ms = 0;
  // Rounds that measured a batch.
  int rounds = 0;
  bool complete = true;
};

// The rounds of a search, so the most moves it takes from a stage's requested
// schedule, or from the one without transformations. A limit on the search,
// not on what is legal: three steps build any tree (max_group_axes) and fill
// a stage's lanes four at a time (max_unrolled_lanes), and a seed takes one
// round, but a plan five steps away exists and is not looked for.
inline constexpr int search_rounds = 4;
// New plans in one batch. The requested and the kept plans are timed again
// with each batch, which costs more the smaller it is; a batch the budget
// ends in is lost whole, which costs more the larger it is.
inline constexpr size_t batch_moves = 4;

// A beam search over schedule_moves under `sums`. Each round visits the
// stages by decreasing work, and for each moves every kept plan one step
// there (in the first round also from that stage's schedule without
// transformations). The new plans are measured in batches of batch_moves,
// each with the requested and the kept plans, and the `beam` fastest of a
// batch are kept. No new plan is compiled or checked twice; the requested and
// the kept plans are timed again with every batch. The search ends after a round
// in which the fastest plan gained less than 2% on the requested one, or
// that had no new plan, after search_rounds rounds, or when measure returns
// nothing. It returns the fastest plan of the last measured batch if it took
// at most 98% of the requested plan's time in that batch, else the requested
// plan. observe, if given, is told of each measured batch.
Selection beam_search(const KernelPlan &requested, Backend backend, int beam,
                      const Measure &measure, const std::function<bool()> &expired,
                      SumOrder sums = SumOrder::Strict, const Observe &observe = {});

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
