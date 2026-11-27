#ifndef SCHEDULE_SEARCH_HPP
#define SCHEDULE_SEARCH_HPP

#include "runtime/execution.hpp"
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <optional>

// user cache directory/schedules, beside the JIT cache; see
// default_jit_cache_directory(). Empty when that is.
std::filesystem::path default_schedule_cache_directory();

// A quarter of the hardware threads, from 1 to 4. See
// ScheduleSearchOptions::compile_jobs.
int default_compile_jobs();

struct ScheduleSearchOptions {
  // Time the search may spend compiling and measuring; none by default. It is
  // checked before each batch of plans, each set of plans compiled at once
  // and each timing round, so a search overruns it by at most one of those,
  // a set's checks included.
  std::optional<std::chrono::milliseconds> budget;
  // Time one trial's C or LLVM compile may take before its plan is rejected.
  // With NVRTC 12.8 or later a CUDA trial's NVRTC compile gets it too, and is
  // rejected when NVRTC stops at a check of the time past it, which can come
  // seconds late; the driver's compile of a CUDA plan's PTX at load has no
  // limit.
  std::chrono::milliseconds compile_timeout{10000};
  // Plans kept after each batch, from 1.
  int beam = 2;
  // Where finished searches store the schedules they selected. Empty disables
  // the cache; cache errors never fail a search.
  std::filesystem::path cache_directory = default_schedule_cache_directory();
  // Native plans of a batch compiled at once, from 1. A batch has at most 4
  // new plans, each two compilers. Whatever the job count, each trial keeps
  // compile_timeout and holds at most a quarter of
  // options.native.compile_memory_limit. CUDA plans compile one at a time.
  int compile_jobs = default_compile_jobs();
};

struct ScheduleSearch {
  // The requested kernel under the selected schedules; the requested kernel
  // itself when no plan measured at least 2% faster.
  GeneratedKernel kernel;
  // Medians of the last measured batch, per run. 0 when nothing was measured.
  double requested_ms = 0, selected_ms = 0;
  // Plans compiled and checked. A batch the budget ends may leave some untimed.
  size_t measured = 0;
  size_t rejected = 0; // plans that did not compile or whose output was not accepted
  int rounds = 0;      // rounds of moves that measured a plan
  bool cache_hit = false;
  // False when a budget ended the search. Only a complete search is cached.
  bool complete = true;
};

// Searches the schedules of requested's stages for the fastest plan on the
// device options selects: a beam search over schedule_moves() (see
// compiler/moves.hpp). A round visits the stages, those with the most work
// first, and moves every kept plan one move there: one more loop
// transformation, a named recipe from the stage without transformations, or
// a move back. The first round also starts each stage from the schedule
// without transformations. Each new plan is compiled, run on the values
// requested's input tensors hold, and timed, and the fastest are kept, so a
// plan several transformations from the requested one is reached a round at
// a time. The search ends after a round that gained less than 2% or measured
// nothing new, or with a budget. Partition and fusion do not change.
//
// What a plan may compute follows the mode requested was planned under
// (GeneratedKernel::schedule):
//  - Baseline: no move adds a sum in another order, and a plan whose output
//    differs from the requested kernel's in any bit (NaNs compare equal) is
//    rejected.
//  - Default: moves may also add sums and means in another order (CUDA
//    trees, C and LLVM split sums). A plan that changes such an order is kept
//    when every element is within 2 n u of the requested kernel's, relative
//    to the larger of that element's magnitude and the largest magnitude in
//    the output; n is the most terms a reordered sum adds and u is 2^-24.
//    That is the rounding bound of two orders of a sum of terms of one sign,
//    so a plan whose sums cancel may be rejected, which keeps the requested
//    schedule. Any other plan must still match in every bit.
// In both, a plan that leaves an element unwritten or gives two results in two
// runs is rejected.
//
// CPU plans are timed by the clock around run_into, CUDA plans by the GPU time
// of their launches. A WGSL kernel comes back unchanged, having no moves.
// options.graph is rejected.
//
// A cached selection is applied without compiling or running anything, if
// the moves it records lead from requested's schedules to each of its own. Its
// key covers requested's source, the device (the CPU's model, thread count and
// JIT compiler, or the CUDA device's name), the backend and the sum order, so a
// kernel of other shapes, constants or schedules is another entry.
ScheduleSearch search_schedule(GeneratedKernel requested, const CompileOptions &options = {},
                               const ScheduleSearchOptions &search = {});

// The search every compile runs, as tinygrad's BEAM=N. While it is set,
// Kernel::compile of an expression and every program a jit() function,
// Optimizer::compile or nn::compile_resident compiles search each kernel's
// schedules with search_schedule and these options, on the values the
// kernel's inputs hold when it is compiled. WGSL kernels are not searched.
// Unset by default. Before the first set_compile_search(), the environment
// variable BEAM gives it: a positive beam width searches with that beam and
// otherwise the defaults, and 0 or nothing leaves it unset.
void set_compile_search(std::optional<ScheduleSearchOptions> search);
std::optional<ScheduleSearchOptions> compile_search();

// What the compile search has done in this process.
struct CompileSearchTally {
  size_t searched = 0;   // kernels with moves whose schedules a compile searched
  size_t cache_hits = 0; // of those, the ones a cached selection answered
  size_t measured = 0;   // plans those searches compiled, checked and timed
};
CompileSearchTally compile_search_tally();

#endif
