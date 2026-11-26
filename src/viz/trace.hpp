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
  std::uint64_t dropped_id = 0;
};

std::uint64_t program(program_detail::ProgramPlan &plan, const GenerateOptions &options);

std::uint64_t reserve_kernel_id();

class Trials {
public:
  Trials();
  ~Trials();
  Trials(const Trials &) = delete;
  Trials &operator=(const Trials &) = delete;
};

void compiled(const GeneratedKernel &kernel, std::uint64_t id, std::string_view source);

// Records kernel's plan and source on its entry in place of the ones
// generate() recorded, after a compile search changed its schedules.
void replanned(const GeneratedKernel &kernel);

struct ProfileRow {
  std::string kind, kernel, backend, source;
  std::uint64_t id = 0, calls = 0, failures = 0;
  double total_us = 0, min_us = 0, max_us = 0;
};
void profiled(std::vector<ProfileRow> rows);

struct SearchPlan {
  std::vector<std::string> schedules;
  std::optional<double> ms;
  bool kept = false;
  std::string source, rejected;
};
// stage is set when a kernel of several stages is searched a stage at a time.
std::uint64_t search_begin(std::uint64_t kernel, std::optional<std::size_t> stage = std::nullopt);
enum class Batch {
  Moves,
  // Times the selection against the requested plan alone; its kept plan is
  // the one selected.
  Confirms,
  // Moves the budget ended before they were timed: the plans compiled or
  // rejected by then, none timed or kept.
  Interrupted,
};
void search_batch(std::uint64_t search, int round, std::size_t stage, std::vector<SearchPlan> plans,
                  Batch kind = Batch::Moves);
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
