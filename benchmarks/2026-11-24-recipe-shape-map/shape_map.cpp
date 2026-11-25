// One cell of the CUDA reduction shape map (#182). A cell is a sum of a
// stored float32 input: `trailing` sums [outputs, terms] over axis 1,
// `strided` sums [terms, outputs] over axis 0.
//
//   shape_map time LAYOUT OUTPUTS TERMS [LABEL=SCHEDULE ...]
//     Times Default's plan of the cell (label `recipe`) and every candidate
//     schedule, written as schedule_text prints it ("scalar" for none). A
//     candidate validate_plan rejects is printed as invalid. One CSV row per
//     candidate.
//   shape_map search LAYOUT OUTPUTS TERMS BUDGET_S
//     search_schedule from Default's plan, cache off, with that budget. One
//     CSV row.
//   shape_map selftest
//     Checks that the output check rejects a kernel that writes nothing and a
//     kernel that reads other values; exits 1 if it accepts either.
//   shape_map none
//     Does nothing; run_map.py compiles the program with it.
//
// Every timed batch is checked against the host's sum bit for bit, with the
// device output poisoned first, and each plan once more on a second input of
// strictly positive terms, so a plan that skips a term fails. One that reads
// another output's terms fails unless the two outputs' sums agree on both
// inputs. A candidate's `us` is the median of its timed
// batches per run, and `spread` the slowest batch over the fastest.
#include "intellect.hpp"
#include "backends/cuda/render.hpp"
#include "backends/cuda/runtime_test.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Cell {
  std::string layout;
  int outputs, terms;
  std::vector<int> shape() const {
    return layout == "trailing" ? std::vector<int>{outputs, terms} : std::vector<int>{terms, outputs};
  }
  int axis() const { return layout == "trailing" ? 1 : 0; }
  std::string key() const { return layout + ',' + std::to_string(outputs) + ',' + std::to_string(terms); }
};

// Inputs are integers, the top two bits of an LCG plus an offset of 0 or 1, so
// every order of a sum of up to max_terms is exact in float32 and every plan
// must match the host's sum.
constexpr int max_value = 4;
constexpr int max_terms = (1 << 24) / max_value;

constexpr double batch_us = 10000;
constexpr size_t max_reps = 4000;
constexpr int timed_rounds = 7;

Cell parse_cell(char **argv) {
  Cell c{argv[0], std::stoi(argv[1]), std::stoi(argv[2])};
  if ((c.layout != "trailing" && c.layout != "strided") || c.outputs < 1 || c.terms < 1 ||
      c.terms > max_terms)
    throw std::invalid_argument("expected trailing|strided OUTPUTS TERMS, with at most " +
                                std::to_string(max_terms) + " terms");
  return c;
}

struct Data {
  std::shared_ptr<Tensor> input;
  std::vector<float> expected;
};

Data make_data(const Cell &c, std::uint32_t seed, int offset = 0) {
  const size_t n = size_t(c.outputs) * size_t(c.terms);
  std::vector<float> values(n);
  std::uint32_t state = seed;
  for (auto &v : values) {
    state = state * 1664525u + 1013904223u;
    v = float((state >> 30) + std::uint32_t(offset));
  }
  std::vector<double> sums(size_t(c.outputs), 0.0);
  for (size_t i = 0; i < n; ++i)
    sums[c.layout == "trailing" ? i / size_t(c.terms) : i % size_t(c.outputs)] += values[i];
  Data d{tensor(c.shape(), std::move(values)), {}};
  for (double s : sums) d.expected.push_back(float(s));
  return d;
}

GeneratedKernel recipe_kernel(const std::shared_ptr<Tensor> &input, int axis) {
  GeneratedKernel g = generate(sum(input, {axis}), {genType::CUDA});
  if (g.plan.stages.size() != 1 || !g.plan.stages[0].compute || g.plan.stages[0].compute->op != Op::REDUCE)
    throw std::runtime_error("expected one reduction stage");
  return g;
}

std::optional<StageSchedule> parse_schedule(const std::string &text) {
  if (text == "scalar") return StageSchedule{};
  StageSchedule s;
  size_t at = 0;
  while (at < text.size()) {
    const size_t open = text.find('(', at), comma = text.find(',', open), close = text.find(')', comma);
    if (open == std::string::npos || comma == std::string::npos || close == std::string::npos) return std::nullopt;
    const std::string name = text.substr(at, open - at);
    std::optional<TransformKind> kind;
    for (auto k : {TransformKind::Split, TransformKind::Unroll, TransformKind::Group, TransformKind::Local,
                   TransformKind::Share, TransformKind::Pad}) {
      const std::string known = transforms_text({{k, 0, 1}});
      if (known.substr(0, known.find('(')) == name) kind = k;
    }
    if (!kind) return std::nullopt;
    s.transforms.push_back({*kind, std::stoi(text.substr(open + 1, comma - open - 1)),
                            std::stoi(text.substr(comma + 1, close - comma - 1))});
    at = close + 1;
    if (at < text.size() && text[at++] != '+') return std::nullopt;
  }
  if (schedule_text(s) != text) return std::nullopt;
  return s;
}

GeneratedKernel with_schedule(GeneratedKernel g, const StageSchedule &schedule) {
  g.plan.stages[0].schedule = schedule;
  validate_plan(g.plan, genType::CUDA);
  auto code = generate_cuda(g.plan, g.kernel_name);
  g.source = std::move(code.source);
  g.launches = std::move(code.launches);
  return g;
}

double machine_cpu_seconds() {
  std::ifstream stat("/proc/stat");
  std::string cpu;
  double busy = 0, field = 0;
  if (!(stat >> cpu)) return 0;
  for (int i = 0; i < 8 && stat >> field; ++i)
    if (i != 3 && i != 4) busy += field;
  return busy / 100.0;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct Candidate {
  std::string label, schedule;
  std::optional<CudaJitKernel> kernel;
  size_t reps = 1;
  std::vector<double> us;
};

struct Batch {
  double us_per_run = 0;
  std::string mismatch;
};

Batch checked_batch(const CudaJitKernel &k, const Data &d, size_t reps) {
  std::vector<float> out(d.expected.size(), std::numeric_limits<float>::quiet_NaN());
  k.run_batched_into(out, reps);
  for (size_t i = 0; i < out.size(); ++i)
    if (std::memcmp(&out[i], &d.expected[i], sizeof(float)) != 0)
      return {0, "output " + std::to_string(i) + " is " + std::to_string(out[i]) + ", expected " +
                     std::to_string(d.expected[i])};
  return {k.timings().execution_ms * 1000.0 / double(reps), {}};
}

int time_cell(const Cell &c, const std::vector<std::pair<std::string, std::string>> &requested) {
  const Data d = make_data(c, 182);
  const GeneratedKernel recipe = recipe_kernel(d.input, c.axis());
  std::vector<Candidate> all;
  all.push_back({"recipe", schedule_text(recipe.plan.stages[0].schedule)});
  for (const auto &[label, text] : requested) all.push_back({label, text});
  cuda_detail::test::PoisonedDeviceMemory poison;
  for (auto &cand : all) {
    const auto schedule = parse_schedule(cand.schedule);
    if (!schedule) throw std::invalid_argument("cannot read schedule " + cand.schedule);
    try {
      cand.kernel.emplace(CudaJitKernel::compile(with_schedule(recipe, *schedule)));
    } catch (const std::invalid_argument &) {
      continue;
    }
    cand.kernel->bind_input(0, d.input);
  }
  auto fail = [&](const Candidate &cand, const std::string &why) {
    std::cerr << "MISMATCH " << c.key() << ' ' << cand.label << ' ' << cand.schedule << ": " << why << '\n';
    return 1;
  };
  std::vector<Candidate *> valid;
  for (auto &cand : all)
    if (cand.kernel) valid.push_back(&cand);
  const double machine0 = machine_cpu_seconds(), own0 = double(std::clock()) / CLOCKS_PER_SEC;
  const auto start = std::chrono::steady_clock::now();
  const Data positive = make_data(c, 183, 1);
  for (Candidate *cand : valid) {
    cand->kernel->bind_input(0, positive.input);
    const Batch on_positive = checked_batch(*cand->kernel, positive, 1);
    if (!on_positive.mismatch.empty()) return fail(*cand, "on the positive input, " + on_positive.mismatch);
    cand->kernel->bind_input(0, d.input);
    const Batch first = checked_batch(*cand->kernel, d, 1);
    if (!first.mismatch.empty()) return fail(*cand, first.mismatch);
    cand->reps = std::clamp<size_t>(size_t(batch_us / std::max(first.us_per_run, 1.0)), 1, max_reps);
  }
  const int warm_up = 1;
  for (int round = 0; round < warm_up + timed_rounds; ++round)
    for (size_t p = 0; p < valid.size(); ++p) {
      Candidate &cand = *valid[(size_t(round) + p) % valid.size()];
      const Batch batch = checked_batch(*cand.kernel, d, cand.reps);
      if (!batch.mismatch.empty()) return fail(cand, batch.mismatch);
      if (round >= warm_up) cand.us.push_back(batch.us_per_run);
    }
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  const double other_cpus = std::max(
      0.0, ((machine_cpu_seconds() - machine0) - (double(std::clock()) / CLOCKS_PER_SEC - own0)) / wall);
  for (const auto &cand : all) {
    std::cout << c.key() << ',' << cand.label << ",\"" << cand.schedule << "\",";
    if (!cand.kernel) {
      std::cout << "invalid,,,," << std::fixed << std::setprecision(2) << other_cpus << '\n';
      continue;
    }
    const auto [lo, hi] = std::minmax_element(cand.us.begin(), cand.us.end());
    std::cout << "ok," << std::fixed << std::setprecision(4) << median(cand.us) << ',' << *hi / *lo << ','
              << cand.reps << ',' << std::setprecision(2) << other_cpus << '\n';
  }
  return 0;
}

int search_cell(const Cell &c, int budget_s) {
  const Data d = make_data(c, 182);
  const GeneratedKernel recipe = recipe_kernel(d.input, c.axis());
  ScheduleSearchOptions options;
  options.cache_directory.clear();
  options.budget = std::chrono::seconds(budget_s);
  const auto start = std::chrono::steady_clock::now();
  const ScheduleSearch found = search_schedule(recipe, {}, options);
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::cout << c.key() << ",\"" << schedule_text(recipe.plan.stages[0].schedule) << "\",\""
            << recipe.plan.stages[0].reason << "\",\"" << schedule_text(found.kernel.plan.stages[0].schedule)
            << "\"," << std::setprecision(5) << found.requested_ms * 1000 << ',' << found.selected_ms * 1000 << ','
            << found.measured << ',' << found.rejected << ',' << found.rounds << ','
            << (found.complete ? "yes" : "no") << ',' << std::setprecision(3) << seconds << '\n';
  return 0;
}

int selftest() {
  const Cell c{"trailing", 4096, 64};
  const Data d = make_data(c, 182), other = make_data(c, 183);
  GeneratedKernel g = recipe_kernel(d.input, c.axis());
  cuda_detail::test::PoisonedDeviceMemory poison;
  auto recipe = CudaJitKernel::compile(g);
  recipe.bind_input(0, d.input);
  if (!checked_batch(recipe, d, 3).mismatch.empty()) {
    std::cerr << "selftest: the recipe's kernel failed the check\n";
    return 1;
  }
  auto reads_other = CudaJitKernel::compile(g);
  reads_other.bind_input(0, other.input);
  const size_t body = g.source.find('{', g.source.find("__global__"));
  if (body == std::string::npos) throw std::runtime_error("selftest: no kernel body in the source");
  g.source.insert(body + 1, " return;");
  auto stores_nothing = CudaJitKernel::compile(g);
  stores_nothing.bind_input(0, d.input);
  int accepted = 0;
  for (auto *k : {&stores_nothing, &reads_other}) {
    const Batch batch = checked_batch(*k, d, 3);
    if (batch.mismatch.empty()) ++accepted;
    else std::cerr << "selftest: rejected as expected: " << batch.mismatch << '\n';
  }
  if (accepted) std::cerr << "selftest: the check accepted " << accepted << " wrong kernel(s)\n";
  return accepted ? 1 : 0;
}
} // namespace

int main(int argc, char **argv) try {
  const std::string command = argc > 1 ? argv[1] : "";
  if (command == "none") return 0;
  if (!CudaJitKernel::availability(0).available) {
    std::cerr << "shape_map: no CUDA device\n";
    return 77;
  }
  if (command == "selftest" && argc == 2) return selftest();
  if (command == "search" && argc == 6) return search_cell(parse_cell(argv + 2), std::stoi(argv[5]));
  if (command == "time" && argc >= 5) {
    std::vector<std::pair<std::string, std::string>> candidates;
    for (int i = 5; i < argc; ++i) {
      const std::string arg = argv[i];
      const size_t eq = arg.find('=');
      if (eq == std::string::npos) throw std::invalid_argument("expected LABEL=SCHEDULE, got " + arg);
      candidates.emplace_back(arg.substr(0, eq), arg.substr(eq + 1));
    }
    return time_cell(parse_cell(argv + 2), candidates);
  }
  std::cerr << "usage: shape_map time LAYOUT OUTPUTS TERMS [LABEL=SCHEDULE ...] | search LAYOUT OUTPUTS TERMS "
               "BUDGET_S | selftest | none\n";
  return 2;
} catch (const std::exception &e) {
  std::cerr << "shape_map: " << e.what() << '\n';
  return 1;
}
