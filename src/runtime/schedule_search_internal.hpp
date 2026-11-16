#ifndef SCHEDULE_SEARCH_INTERNAL_HPP
#define SCHEDULE_SEARCH_INTERNAL_HPP

#include "runtime/schedule_search.hpp"
#include "compiler/program_plan.hpp"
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

// The compile search's two entry points. options.device is the device the
// kernel or program runs on; a CUDA search sets options.cuda.context to the
// context it measured in, for the compile that follows.
GeneratedKernel search_compiled(GeneratedKernel kernel, CompileOptions &options,
                                const ScheduleSearchOptions &search);
// Replaces each stage's kernel by its selection. A stage reads the values its
// program inputs hold and the results of the stages before it, which run as
// kernels of their own only when a stage that reads them is searched.
void search_program(program_detail::ProgramPlan &plan, CompileOptions &options,
                    const ScheduleSearchOptions &search);

// Called once, before the first trial compiles. What it returns keeps the
// values that the requested kernel's input leaves read until the search ends.
using Bind = std::function<std::shared_ptr<void>()>;

class Bench {
public:
  Bench(GeneratedKernel requested, CompileOptions options, std::function<bool()> expired,
        std::chrono::milliseconds compile_timeout = ScheduleSearchOptions{}.compile_timeout,
        Bind bind = {});
  ~Bench();
  std::vector<std::optional<double>> measure(const std::vector<KernelPlan> &plans);
  // Whether plan passes the poisoned runs against requested, without timing.
  // Nullopt when the budget ends the check.
  std::optional<bool> check(const KernelPlan &plan);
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
