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

// Per stage, the schedules a plan's stage went through: the requested one, or
// the one without transformations, then one move after another.
using Paths = std::vector<std::vector<StageSchedule>>;

struct Selection {
  KernelPlan plan;
  Paths paths;
  double requested_ms = 0, selected_ms = 0;
  int rounds = 0;
  bool complete = true;
};

inline constexpr size_t batch_moves = 4;
// A plan is faster when it takes at most this much of the requested plan's time.
inline constexpr double faster_than_requested = 0.98;

Selection beam_search(const KernelPlan &requested, Backend backend, int beam,
                      const Measure &measure, const std::function<bool()> &expired,
                      SumOrder sums = SumOrder::Strict, const Observe &observe = {});

class Bench {
public:
  Bench(GeneratedKernel requested, CompileOptions options, std::function<bool()> expired,
        std::chrono::milliseconds compile_timeout = ScheduleSearchOptions{}.compile_timeout);
  ~Bench();
  std::vector<std::optional<double>> measure(const std::vector<KernelPlan> &plans);
  // Times requested and selected again, in a batch of their own with more
  // samples than a search batch: selected is faster only if its median time
  // is faster_than_requested of requested's and each of its samples is
  // shorter than each of requested's. Nullopt when the budget ends the batch.
  struct Confirmation {
    bool faster;
    double requested_ms, selected_ms;
  };
  std::optional<Confirmation> confirm(const KernelPlan &requested, const KernelPlan &selected);
  size_t measured() const;
  size_t rejected() const;
  std::function<GeneratedKernel(KernelPlan)> render;

private:
  std::vector<std::optional<double>> time(const std::vector<KernelPlan> &plans, int samples);
  struct Impl;
  std::unique_ptr<Impl> impl;
};
}

#endif
