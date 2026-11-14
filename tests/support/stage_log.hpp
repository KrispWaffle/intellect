#ifndef INTELLECT_TESTS_STAGE_LOG_HPP
#define INTELLECT_TESTS_STAGE_LOG_HPP

// Observes how the native runtime calls a C kernel's stage functions, from
// inside the kernel. log_stages wraps each stage function so every call
// appends one line, "name begin end thread start stop", to a file. Threads are
// numbered in first-call order, and start and stop are ticks of one counter
// that every logged call in the module shares. Needs a GCC-compatible JIT
// compiler for __atomic builtins and _Thread_local, and C11 timespec_get.
#include "compiler/kernel.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// n deterministic test values in [-5.5, 6.35) that vary with salt.
inline std::vector<float> pattern(size_t n, unsigned salt) {
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = float((i * salt + 7) % 1013) * 0.0117f - 5.5f;
  return v;
}

// k's stage functions with their iteration counts, in execution order, as
// check_stage_log takes them.
inline std::vector<std::pair<std::string, size_t>> stage_names(const GeneratedKernel &k) {
  std::vector<std::pair<std::string, size_t>> names;
  for (const auto &stage : k.cpu_stages)
    names.emplace_back(stage_name(k.kernel_name, names.size()), stage.iterations);
  return names;
}

struct StageCall {
  std::string name;
  int begin, end, thread;
  unsigned long start, stop;
};

// With rendezvous_seconds > 0, the call that runs the first range of a split
// stage waits, up to that long, until a call on another thread has entered the
// same run of the stage. A working pool always lets a worker in, because the
// stage stays open while ranges remain unclaimed. A pool that runs every range
// on its caller makes the call give up, and the log then shows one thread.
inline void log_stages(GeneratedKernel &k, const std::filesystem::path &log,
                       int rendezvous_seconds = 0) {
  const std::string path = log.generic_string();
  if (k.backend != genType::C || path.find_first_of("\"\\") != std::string::npos)
    throw std::invalid_argument("log_stages needs C source and a plain log path");
  // Several logged kernels may share one translation unit in a program module.
  // stage_log_wait returns once *entered moves past alone, the count of
  // iterations entered while only the waiting call had entered its run.
  std::string head =
      "#include <stdio.h>\n#include <time.h>\n#ifndef STAGE_LOG\n#define STAGE_LOG\n"
      "static unsigned long stage_log_clock;\nstatic int stage_log_threads, stage_log_lock;\n"
      "static _Thread_local int stage_log_thread;\n"
      "static void stage_log_wait(unsigned long long *entered, unsigned long long alone,\n"
      "                           int seconds, const char *name) {\n"
      "  struct timespec start, now;\n"
      "  timespec_get(&start, TIME_UTC);\n"
      "  while (__atomic_load_n(entered, __ATOMIC_SEQ_CST) == alone) {\n"
      "    timespec_get(&now, TIME_UTC);\n"
      "    if ((double)(now.tv_sec - start.tv_sec) + (now.tv_nsec - start.tv_nsec) * 1e-9 >= seconds) {\n"
      "      fprintf(stderr, \"stage_log: no second thread entered %s within %d s\\n\", name, seconds);\n"
      "      return;\n"
      "    }\n"
      "  }\n"
      "}\n#endif\n";
  std::string tail;
  const auto names = stage_names(k);
  for (size_t s = 0; s < names.size(); ++s) {
    const auto &[name, iterations] = names[s];
    const std::string inner = name + "_logged", entered = name + "_entered";
    std::string params, args;
    for (size_t b : k.cpu_stages[s].buffers) {
      params += "float *a" + std::to_string(b) + ", ";
      args += "a" + std::to_string(b) + ", ";
    }
    const auto at = k.source.find("void " + name + "(");
    if (at == std::string::npos)
      throw std::invalid_argument("log_stages: no definition of " + name);
    k.source.replace(at, 5 + name.size(), "static void " + inner);
    head += "void " + name + "(" + params + "int, int);\n";
    if (rendezvous_seconds > 0)
      tail += "static unsigned long long " + entered + ";\n";
    tail += "void " + name + "(" + params + "int begin, int end) {\n"
            "  unsigned long start = __atomic_fetch_add(&stage_log_clock, 1, __ATOMIC_SEQ_CST);\n"
            "  if (!stage_log_thread)\n"
            "    stage_log_thread = __atomic_add_fetch(&stage_log_threads, 1, __ATOMIC_SEQ_CST);\n";
    if (rendezvous_seconds > 0) {
      // Runs of a stage never overlap, so earlier runs entered whole
      // multiples of its iterations.
      const std::string n = std::to_string(iterations) + "ull";
      tail += "  unsigned long long before = __atomic_fetch_add(&" + entered +
              ", (unsigned long long)(end - begin), __ATOMIC_SEQ_CST);\n"
              "  if (begin == 0 && (unsigned long long)end < " + n + ")\n"
              "    stage_log_wait(&" + entered + ", before / " + n + " * " + n + " + end, " +
              std::to_string(rendezvous_seconds) + ", \"" + name + "\");\n";
    }
    // Windows' C runtime appends by seeking to the end and then writing, so
    // appends from several threads at once overwrite each other's lines.
    tail += "  " + inner + "(" + args + "begin, end);\n"
            "  unsigned long stop = __atomic_fetch_add(&stage_log_clock, 1, __ATOMIC_SEQ_CST);\n"
            "  while (__atomic_exchange_n(&stage_log_lock, 1, __ATOMIC_ACQUIRE)) {}\n"
            "  FILE *f = fopen(\"" + path + "\", \"a\");\n"
            "  fprintf(f, \"" + name + " %d %d %d %lu %lu\\n\", begin, end, stage_log_thread, start, stop);\n"
            "  fclose(f);\n"
            "  __atomic_store_n(&stage_log_lock, 0, __ATOMIC_RELEASE);\n}\n";
  }
  k.source = head + k.source + tail;
}

inline std::vector<StageCall> read_stage_log(const std::filesystem::path &log) {
  std::vector<StageCall> calls;
  std::ifstream in(log);
  for (StageCall c; in >> c.name >> c.begin >> c.end >> c.thread >> c.start >> c.stop;)
    calls.push_back(c);
  return calls;
}

struct StageSplit {
  size_t ranges = 0; // of the stage that used the most
  size_t threads = 0;
};

// Throws unless every stage in stages, named with its iteration count in
// execution order, ran its iterations exactly once over disjoint ranges, and
// every range of a stage stopped before any range of the next one started.
// Reports the widest split any stage used.
inline StageSplit check_stage_log(const std::vector<StageCall> &calls,
                                  const std::vector<std::pair<std::string, size_t>> &stages,
                                  const std::string &what) {
  StageSplit widest;
  unsigned long previous_stop = 0;
  size_t matched = 0;
  for (const auto &[name, count] : stages) {
    std::vector<StageCall> ranges;
    for (const auto &c : calls)
      if (c.name == name) ranges.push_back(c);
    matched += ranges.size();
    std::sort(ranges.begin(), ranges.end(),
              [](const StageCall &a, const StageCall &b) { return a.begin < b.begin; });
    long covered = 0;
    std::set<int> threads;
    unsigned long first_start = ~0ul, last_stop = 0;
    for (const auto &r : ranges) {
      if (r.begin != covered || r.end <= r.begin)
        throw std::runtime_error(what + ": " + name + " ranges do not tile its iterations at " +
                                 std::to_string(r.begin));
      covered = r.end;
      threads.insert(r.thread);
      first_start = std::min(first_start, r.start);
      last_stop = std::max(last_stop, r.stop);
    }
    if (covered != static_cast<long>(count))
      throw std::runtime_error(what + ": " + name + " covered " + std::to_string(covered) +
                               " of " + std::to_string(count) + " iterations");
    if (first_start < previous_stop)
      throw std::runtime_error(what + ": " + name + " started before the previous stage finished");
    previous_stop = last_stop;
    widest.ranges = std::max(widest.ranges, ranges.size());
    widest.threads = std::max(widest.threads, threads.size());
  }
  if (matched != calls.size())
    throw std::runtime_error(what + ": log has calls of unlisted stages");
  return widest;
}

#endif
