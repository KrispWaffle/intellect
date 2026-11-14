#ifndef VIZ_TRACE_HPP
#define VIZ_TRACE_HPP

// Recording hooks for generate() and Kernel; not part of intellect.hpp.
#include "compiler/kernel.hpp"
#include "viz/viz.hpp"
#include <optional>
#include <span>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace program_detail {
struct ProgramPlan;
}

namespace viz {

struct KernelRecord;

// Follows one generate() or plan_program() call. Every method is a no-op
// unless tracing was on at construction. A trace destroyed before finish()
// keeps its steps and is marked failed.
class KernelTrace {
public:
  explicit KernelTrace(const GenerateOptions &options);
  ~KernelTrace();
  KernelTrace(const KernelTrace &) = delete;
  KernelTrace &operator=(const KernelTrace &) = delete;

  // graph is the one that lowered each output to its root. The roots must
  // stay where they are until finish(): optimizing them in place is fine.
  void lowered(const ComputationGraph &graph, std::span<const std::shared_ptr<Tensor>> outputs,
               std::span<const IOpPtr> roots);
  // Empty when not tracing. Valid until the next call on this trace; the
  // graph passed to lowered() must stay alive while it is used.
  RewriteObserver rewrites();
  // Call after optimizing, so that its time is told from planning's.
  void optimized();
  // For planning roots. Empty when not tracing; valid while this trace and
  // roots are.
  PartitionObserver partitions(std::span<const IOpPtr> roots);
  // The stages a program was cut into: the values partition_forest stores.
  void partitioned(std::span<const IOpPtr> roots, const std::vector<IOpPtr> &stages);
  void planned(const KernelPlan &plan);
  // Records the source and launches, and stamps kernel.viz_id.
  void finish(GeneratedKernel &kernel);
  // Hands the program's steps to plan, for viz::program to give its entry.
  void finish(program_detail::ProgramPlan &plan);

private:
  struct Rewrites;
  std::unique_ptr<KernelRecord> record;
  std::unique_ptr<Rewrites> rewriting;
  std::span<const IOpPtr> lowered_roots;
  // Ends the compiler pass that ran since the last one ended.
  void pass(const char *name);
  double pass_start_us = 0;
};

// Records a program as an entry and each stage as a child entry, and stamps
// each stage kernel's viz_id so compiled() and run spans land on its child.
// Returns the program's entry, or 0 when none was recorded. Never throws.
std::uint64_t program(program_detail::ProgramPlan &plan, const GenerateOptions &options);

// Notes that kernel compiled as capture instance id, called from source
// ("file:line", or empty). A kernel no trace recorded gets an entry with its
// source. No-op when off.
void compiled(const GeneratedKernel &kernel, std::uint64_t id, std::string_view source);

// One row of `intellect profile`: calls of one kind attributed to capture IDs
// id..last. Times are in microseconds, like the rest of the trace.
struct ProfileRow {
  std::string kind, kernel, backend, source;
  std::uint64_t id = 0, last = 0, calls = 0, failures = 0;
  double total_us = 0, min_us = 0, max_us = 0;
};
// Replaces the trace's profile, which the viewer's Hotspots view ranks.
void profiled(std::vector<ProfileRow> rows);

// One plan of a batch a schedule search measured: each stage's schedule as
// text, its time per run in ms (nothing for a rejected plan), and whether the
// search kept it for the next batch.
struct SearchPlan {
  std::vector<std::string> schedules;
  std::optional<double> ms;
  bool kept = false;
};
// A schedule search of the kernel with this viz id: search_begin returns its
// number, 0 when tracing is off; search_batch adds a measured batch, in round
// `round` (from 1) for the moves of stage `stage`; search_end records how it
// ended. The viewer lists them in the kernel's "schedule search" step.
std::uint64_t search_begin(std::uint64_t kernel);
void search_batch(std::uint64_t search, int round, std::size_t stage, std::vector<SearchPlan> plans);
void search_end(std::uint64_t search, double requested_ms, double selected_ms, std::size_t measured,
                std::size_t rejected, int rounds, bool complete, bool cache_hit);

// True while outputs are checked: tracing is on with VIZ_CHECK=1 or
// viz::check_values(). check_output then records a kernel's output values.
bool checking();
void check_output(std::uint64_t kernel, std::span<const float> values);

// Notes a fact about the run for the viewer's run details. group is "devices"
// (a profiler lane and the hardware behind it), "compilers" (a backend and
// the compiler it ran) or "params". A key keeps its latest value. Costs one
// flag check when tracing is off.
void run_detail(std::string_view group, std::string_view key, std::string_view value);

// For tests: a live run sends a checkpoint after this many chunks.
void checkpoint_every(std::size_t chunks);

// Records a training step's loss as a metric when tracing is on. series is
// the step's own, initially empty: its first recorded call names its curve
// "loss", or "loss 2" and so on when other steps already have one, so two
// optimizers' curves stay apart.
void loss(std::string &series, double value);

// Serves a trace saved as JSON, using VIZ_PORT and VIZ_BROWSER like the
// exit-time server, until the process is stopped; or, with VIZ_RELAY set,
// uploads it there and returns.
void serve_saved(const std::string &json);

// The viewer page with json as its trace, labeled by where it comes from:
// "local" (this program's server), "remote" (a relay) or "file". json must
// contain no "</script".
std::string page_of(const std::string &json, std::string_view source);

// One compile or run on the profiler timeline, from construction to
// destruction. Inactive (and free) when tracing is off.
class Span {
public:
  Span(std::string_view category, std::uint64_t kernel, std::string_view lane);
  ~Span();
  Span(const Span &) = delete;
  Span &operator=(const Span &) = delete;

  bool active() const { return on; }
  // Shown with the event, in milliseconds.
  void detail(std::string name, double ms);

private:
  bool on;
  int exceptions = 0;
  double start_us = 0;
  std::uint64_t kernel = 0;
  std::string category, lane;
  std::vector<std::pair<std::string, double>> details;
};

} // namespace viz

#endif
