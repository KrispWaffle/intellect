#ifndef VIZ_TRACE_HPP
#define VIZ_TRACE_HPP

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

class KernelTrace {
public:
  explicit KernelTrace(const GenerateOptions &options);
  ~KernelTrace();
  KernelTrace(const KernelTrace &) = delete;
  KernelTrace &operator=(const KernelTrace &) = delete;

  void lowered(const ComputationGraph &graph, std::span<const std::shared_ptr<Tensor>> outputs,
               std::span<const IOpPtr> roots);
  RewriteObserver rewrites();
  void optimized();
  PartitionObserver partitions(std::span<const IOpPtr> roots);
  void partitioned(std::span<const IOpPtr> roots, const std::vector<IOpPtr> &stages);
  void planned(const KernelPlan &plan);
  void finish(GeneratedKernel &kernel);
  void finish(program_detail::ProgramPlan &plan);

private:
  struct Rewrites;
  std::unique_ptr<KernelRecord> record;
  std::unique_ptr<Rewrites> rewriting;
  std::span<const IOpPtr> lowered_roots;
  void pass(const char *name);
  double pass_start_us = 0;
};

// A stage whose kernel's viz_id came from reserve_kernel_id() keeps it.
std::uint64_t program(program_detail::ProgramPlan &plan, const GenerateOptions &options);

// An id for a kernel recorded later, so that a schedule search can name it
// first. 0 when tracing is off.
std::uint64_t reserve_kernel_id();

// While one lives, this thread records nothing in the trace except schedule
// searches. A search runs its trials under one.
class Mute {
public:
  Mute();
  ~Mute();
  Mute(const Mute &) = delete;
  Mute &operator=(const Mute &) = delete;
};

void compiled(const GeneratedKernel &kernel, std::uint64_t id, std::string_view source);

struct ProfileRow {
  std::string kind, kernel, backend, source;
  std::uint64_t id = 0, last = 0, calls = 0, failures = 0;
  double total_us = 0, min_us = 0, max_us = 0;
};
void profiled(std::vector<ProfileRow> rows);

struct SearchPlan {
  std::vector<std::string> schedules;
  std::optional<double> ms;
  bool kept = false;
};
std::uint64_t search_begin(std::uint64_t kernel);
// confirms marks the batch that times the selection against the requested
// plan alone; its kept plan is the one selected.
void search_batch(std::uint64_t search, int round, std::size_t stage, std::vector<SearchPlan> plans,
                  bool confirms = false);
void search_end(std::uint64_t search, double requested_ms, double selected_ms, std::size_t measured,
                std::size_t rejected, int rounds, bool complete, bool cache_hit);

bool checking();
void check_output(std::uint64_t kernel, std::span<const float> values);

void run_detail(std::string_view group, std::string_view key, std::string_view value);

void checkpoint_every(std::size_t chunks);

void loss(std::string &series, double value);

void serve_saved(const std::string &json);

// The viewer page with json as its trace, labeled by where it comes from:
// "local" (this program's server), "remote" (a relay) or "file".
std::string page_of(const std::string &json, std::string_view source);

class Span {
public:
  Span(std::string_view category, std::uint64_t kernel, std::string_view lane);
  ~Span();
  Span(const Span &) = delete;
  Span &operator=(const Span &) = delete;

  bool active() const { return on; }
  void detail(std::string name, double ms);

private:
  bool on;
  int exceptions = 0;
  double start_us = 0;
  std::uint64_t kernel = 0;
  std::string category, lane;
  std::vector<std::pair<std::string, double>> details;
};

}

#endif
