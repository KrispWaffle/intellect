#ifndef VIZ_TRACE_HPP
#define VIZ_TRACE_HPP

// Recording hooks for generate() and Kernel; not part of intellect.hpp.
#include "kernel.hpp"
#include "viz/viz.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace viz {

struct KernelRecord;

// Follows one generate() call. Every method is a no-op unless tracing was on
// at construction. A trace destroyed before finish() keeps its steps and is
// marked failed.
class KernelTrace {
public:
  explicit KernelTrace(const GenerateOptions &options);
  ~KernelTrace();
  KernelTrace(const KernelTrace &) = delete;
  KernelTrace &operator=(const KernelTrace &) = delete;

  void lowered(const std::shared_ptr<Tensor> &output, const IOpPtr &root);
  // Empty when not tracing. Valid until the next call on this trace; the
  // graph passed to lowered() must stay alive while it is used.
  RewriteObserver rewrites();
  void planned(const KernelPlan &plan);
  // Records the source and launches, and stamps kernel.viz_id.
  void finish(GeneratedKernel &kernel);

private:
  struct Rewrites;
  std::unique_ptr<KernelRecord> record;
  std::unique_ptr<Rewrites> rewriting;
  IOpPtr lowered_root;
};

// Notes that kernel compiled as capture instance id. A kernel generate() did
// not trace (a program stage) gets an entry with its source. No-op when off.
void compiled(const GeneratedKernel &kernel, std::uint64_t id);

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
