// Searches the schedules of a kernel's stages for the fastest plan on this
// CPU: each round gives a stage one more loop transformation and goes on from
// the fastest plans measured. The search measures; the results stay bit for
// bit the same.
#include "intellect.hpp"
#include <chrono>
#include <iostream>
#include <stdexcept>

int main(int argc, char **argv) try {
  if (argc > 2) {
    std::cerr << "usage: schedule_search [cache-directory]\n";
    return 2;
  }
  constexpr int n = 256; // Change this to try another matrix size.
  nn::manual_seed(1);
  auto a = nn::uniform({n, n}, -1.0f, 1.0f);
  auto b = nn::uniform({n, n}, -1.0f, 1.0f);
  auto bias = nn::uniform({n}, -1.0f, 1.0f);
  auto expr = sum(relu(matmul(a, b) + bias), {1});

  // Start from Baseline, where every stage is scalar. The search keeps the
  // stages of the plan it is given and changes only how each one runs.
  GenerateOptions options{Backend::C};
  options.schedule = ScheduleMode::Baseline;
  GeneratedKernel requested = generate(expr, options);
  std::cout << "Requested plan\n" << pretty_print_plan(requested.plan);

  ScheduleSearchOptions search;
  search.budget = std::chrono::seconds(20);
  if (argc == 2)
    search.cache_directory = argv[1]; // The default is the user cache directory.
  ScheduleSearch found = search_schedule(requested, Device::cpu(), search);

  std::cout << "\nSelected plan\n" << pretty_print_plan(found.kernel.plan);
  if (found.cache_hit)
    std::cout << "\nTaken from the cache; nothing was measured.\n";
  else
    std::cout << "\nMeasured " << found.measured << " plans in " << found.rounds << " rounds, rejected "
              << found.rejected << (found.complete ? "" : ", stopped by the budget") << ": "
              << found.requested_ms << " ms requested, " << found.selected_ms << " ms selected\n";

  // The selection is an ordinary GeneratedKernel.
  const auto before = Kernel::compile(requested).run();
  const auto after = Kernel::compile(found.kernel).run();
  if (before != after)
    throw std::runtime_error("the selected plan changed the output");
  std::cout << "Schedule search kept all " << after.size() << " outputs\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << "schedule_search: " << e.what() << '\n';
  return 1;
}
