#ifndef INTELLECT_AA_DIAGNOSTICS_HPP
#define INTELLECT_AA_DIAGNOSTICS_HPP

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// winnt.h defines CONST as a macro, which collides with intellect's Op::CONST.
#ifdef CONST
#undef CONST
#endif
#elif defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

// This telemetry is descriptive. It never supplies a performance threshold.
class AaDiagnostics {
public:
  struct Stamp {
    std::string utc;
    int64_t monotonic_ns;
    int core;
  };
  struct CpuSnapshot {
    double system_busy_s, process_s;
    unsigned logical_processors;
  };

  static int current_core() {
#if defined(_WIN32)
    return static_cast<int>(GetCurrentProcessorNumber());
#elif defined(__linux__)
    return sched_getcpu();
#else
    return -1;
#endif
  }

  static std::vector<int> available_cores() {
    std::vector<int> cores;
#if defined(_WIN32)
    DWORD_PTR process_mask = 0, system_mask = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask))
      throw std::runtime_error("GetProcessAffinityMask failed");
    for (unsigned i = 0; i < sizeof(DWORD_PTR) * 8; ++i)
      if (process_mask & (DWORD_PTR{1} << i)) cores.push_back(static_cast<int>(i));
#elif defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0)
      throw std::runtime_error("sched_getaffinity failed");
    for (int i = 0; i < CPU_SETSIZE; ++i) if (CPU_ISSET(i, &mask)) cores.push_back(i);
#endif
    return cores;
  }

  static void pin(int core, const std::vector<int> &available) {
    if (std::find(available.begin(), available.end(), core) == available.end())
      throw std::invalid_argument("CPU core is outside the process affinity mask");
#if defined(_WIN32)
    const DWORD_PTR mask = DWORD_PTR{1} << core;
    if (!SetProcessAffinityMask(GetCurrentProcess(), mask))
      throw std::runtime_error("SetProcessAffinityMask failed");
    if (!SetThreadAffinityMask(GetCurrentThread(), mask))
      throw std::runtime_error("SetThreadAffinityMask failed");
#elif defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(core, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask) != 0)
      throw std::runtime_error("sched_setaffinity failed");
#else
    throw std::runtime_error("CPU affinity is unsupported on this platform");
#endif
  }

  static Stamp stamp() {
    using namespace std::chrono;
    const auto now = system_clock::now();
    const auto seconds = time_point_cast<std::chrono::seconds>(now);
    const auto millis = duration_cast<milliseconds>(now - seconds).count();
    const std::time_t raw = system_clock::to_time_t(seconds);
    std::tm utc{};
#if defined(_WIN32)
    if (gmtime_s(&utc, &raw) != 0) throw std::runtime_error("gmtime_s failed");
#else
    if (!gmtime_r(&raw, &utc)) throw std::runtime_error("gmtime_r failed");
#endif
    std::ostringstream text;
    text << std::put_time(&utc, "%Y-%m-%dT%H:%M:%S") << '.'
         << std::setw(3) << std::setfill('0') << millis << 'Z';
    return {text.str(), duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count(), current_core()};
  }

  static CpuSnapshot cpu_snapshot() {
#if defined(_WIN32)
    FILETIME idle, kernel, user, created, exited, process_kernel, process_user;
    if (!GetSystemTimes(&idle, &kernel, &user) ||
        !GetProcessTimes(GetCurrentProcess(), &created, &exited, &process_kernel, &process_user))
      throw std::runtime_error("Windows CPU load sampling failed");
    auto seconds = [](FILETIME value) {
      return static_cast<double>((uint64_t{value.dwHighDateTime} << 32) | value.dwLowDateTime) / 1e7;
    };
    return {seconds(kernel) + seconds(user) - seconds(idle),
            seconds(process_kernel) + seconds(process_user),
            GetActiveProcessorCount(ALL_PROCESSOR_GROUPS)};
#elif defined(__linux__)
    std::ifstream file("/proc/stat");
    std::string label;
    double user = 0, nice = 0, system = 0, idle = 0, wait = 0, irq = 0, softirq = 0, steal = 0;
    if (!(file >> label >> user >> nice >> system >> idle >> wait >> irq >> softirq >> steal) || label != "cpu")
      throw std::runtime_error("/proc/stat CPU load sampling failed");
    const long ticks = sysconf(_SC_CLK_TCK), processors = sysconf(_SC_NPROCESSORS_ONLN);
    timespec process{};
    if (ticks <= 0 || processors <= 0 || clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &process) != 0)
      throw std::runtime_error("process CPU load sampling failed");
    return {(user + nice + system + irq + softirq + steal) / ticks,
            process.tv_sec + process.tv_nsec / 1e9, static_cast<unsigned>(processors)};
#else
    return {0, 0, 0};
#endif
  }

  static void stamp_json(std::ostream &out, const Stamp &value) {
    out << "{\"utc\":\"" << value.utc << "\",\"monotonic_ns\":" << value.monotonic_ns << ",\"core\":";
    if (value.core >= 0) out << value.core; else out << "null";
    out << '}';
  }

  AaDiagnostics(const std::filesystem::path &directory, std::optional<int> core)
      : directory_(directory), requested_(core), available_(available_cores()) {
    if (core) pin(*core, available_);
    start_ = stamp();
    cpu_start_ = cpu_snapshot();
    events_.open(directory / "aa-events.jsonl");
    if (!events_) throw std::runtime_error("cannot open aa-events.jsonl");
    events_.exceptions(std::ios::badbit | std::ios::failbit);
    spans_.open(directory / "aa-case-spans.jsonl");
    if (!spans_) throw std::runtime_error("cannot open aa-case-spans.jsonl");
    spans_.exceptions(std::ios::badbit | std::ios::failbit);
  }

  void event(const std::string &name, const char *position, const char *event) {
    // Names come from the static benchmark catalog, never arbitrary user text.
    const auto now = stamp();
    events_ << "{\"case\":\"" << name << "\",\"position\":\"" << position
            << "\",\"event\":\"" << event << "\",\"utc\":\"" << now.utc
            << "\",\"monotonic_ns\":" << now.monotonic_ns << ",\"core\":";
    if (now.core >= 0) events_ << now.core; else events_ << "null";
    events_ << "}\n";
    events_.flush();
  }

  void finish(const char *status) {
    const auto end = stamp();
    const auto cpu_end = cpu_snapshot();
    const double interval = (end.monotonic_ns - start_.monotonic_ns) / 1e9;
    const double process_s = std::max(0.0, cpu_end.process_s - cpu_start_.process_s);
    const double background_s = std::max(0.0, cpu_end.system_busy_s - cpu_start_.system_busy_s - process_s);
    const double background_cores = interval > 0 ? std::min<double>(cpu_end.logical_processors, background_s / interval) : 0;
    std::ofstream out(directory_ / "aa-runtime.json");
    if (!out) throw std::runtime_error("cannot open aa-runtime.json");
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(17) << "{\"schema_version\":1,\"status\":\"" << status << "\",\"requested_core\":";
    if (requested_) out << *requested_; else out << "null";
    out << ",\"affinity_applied\":" << (requested_ ? "true" : "false") << ",\"available_cores\":[";
    for (size_t i = 0; i < available_.size(); ++i) out << (i ? "," : "") << available_[i];
    out << "],\"start\":";
    stamp_json(out, start_);
    out << ",\"end\":";
    stamp_json(out, end);
    out << ",\"cpu_load\":{\"interval_s\":" << interval << ",\"background_busy_cores\":";
    if (cpu_end.logical_processors) out << background_cores; else out << "null";
    out << ",\"background_utilization_fraction\":";
    if (cpu_end.logical_processors) out << background_cores / cpu_end.logical_processors; else out << "null";
    out << ",\"logical_processors\":" << cpu_end.logical_processors << ",\"process_cpu_s\":" << process_s
        << ",\"method\":\"system busy CPU time minus this process CPU time over the rep interval; cores are logical processor equivalents\"}}\n";
  }

  void case_span(const std::string &name, const std::string &path, const std::string &mode,
                 const char *position, const Stamp &start, const Stamp &end) {
    spans_ << "{\"case\":\"" << name << "\",\"path\":\"" << path << "\",\"mode\":\"" << mode
           << "\",\"position\":\"" << position << "\",\"start\":";
    stamp_json(spans_, start);
    spans_ << ",\"end\":";
    stamp_json(spans_, end);
    spans_ << ",\"scope\":\"first checked call through last sample check; schedule spans overlap because samples rotate\"}\n";
    spans_.flush();
  }

private:
  std::filesystem::path directory_;
  std::optional<int> requested_;
  std::vector<int> available_;
  Stamp start_;
  CpuSnapshot cpu_start_;
  std::ofstream events_;
  std::ofstream spans_;
};

#endif
