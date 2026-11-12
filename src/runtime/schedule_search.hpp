#ifndef SCHEDULE_SEARCH_HPP
#define SCHEDULE_SEARCH_HPP

#include "runtime/execution.hpp"
#include <chrono>
#include <cstddef>
#include <filesystem>

// user cache directory/schedules, beside the JIT cache; see
// default_jit_cache_directory(). Empty when that is.
std::filesystem::path default_schedule_cache_directory();

struct ScheduleSearchOptions {
  // Time the search may spend compiling and measuring. It is checked before
  // each compile and each timing round, so a search overruns it by at most
  // one of those.
  std::chrono::milliseconds budget{10000};
  // Plans kept after each stage, from 1.
  int beam = 2;
  // Where finished searches store the schedules they selected. Empty disables
  // the cache; cache errors never fail a search.
  std::filesystem::path cache_directory = default_schedule_cache_directory();
};

struct ScheduleSearch {
  // The requested kernel under the selected schedules; the requested kernel
  // itself when no plan measured at least 2% faster.
  GeneratedKernel kernel;
  // Medians of the last measured batch, per run. 0 when nothing was measured.
  double requested_ms = 0, selected_ms = 0;
  size_t measured = 0; // plans compiled, checked and timed
  size_t rejected = 0; // plans that did not compile or whose output was not accepted
  bool cache_hit = false;
  // False when the budget ran out before every stage was tried. Only a
  // complete search is cached.
  bool complete = true;
};

// Searches the schedules of requested's stages for the fastest plan on the
// device options selects: a beam search over schedule_candidates(), one stage
// at a time, stages with the most work first. Each candidate plan is compiled,
// run on the values requested's input tensors hold, and timed. Partition and
// fusion do not change.
//
// What a candidate may compute follows the mode requested was planned under
// (GeneratedKernel::schedule):
//  - Baseline: no candidate adds a sum in another order, and a plan whose
//    output differs from the requested kernel's in any bit (NaNs compare
//    equal) is rejected.
//  - Default: candidates may also add sums and means in another order (CUDA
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
// of their launches. A WGSL kernel comes back unchanged, having no candidates.
// options.graph and options.cuda.tune.enabled are rejected.
//
// A cached selection is applied without compiling or running anything. Its
// key covers requested's source, the device (the CPU's model, thread count and
// JIT compiler, or the CUDA device's name) and the backend, so a kernel of
// other shapes, constants or schedules is another entry.
ScheduleSearch search_schedule(GeneratedKernel requested, const CompileOptions &options = {},
                               const ScheduleSearchOptions &search = {});

#endif
