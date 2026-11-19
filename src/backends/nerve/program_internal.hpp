#ifndef NERVE_PROGRAM_INTERNAL_HPP
#define NERVE_PROGRAM_INTERNAL_HPP

#include "backends/nerve/jit.hpp"
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace nerve_detail {
struct ProgramAccess {
  static std::shared_ptr<Device> state(const NerveContext &);
  static bool has_launches(const NerveKernel &);
  static const std::vector<std::string> &stages(const NerveKernel &);
  static void link(NerveKernel &, std::uint32_t offset, const NerveKernel *next);
  static bool rewrite(NerveKernel &, size_t argument, std::uint64_t address);
  static void run(const NerveKernel &first, bool invalidate, const std::string &what,
                  std::span<const std::string> stages);
  static void clear_stamps(const NerveKernel &);
  // Appends each launch's time since `previous`, or since the run's start for
  // the kernel that started the run.
  static void read_stamps(const NerveKernel &, bool started_run, std::uint64_t &previous, std::vector<double> &ms);
  static std::uint64_t capture_id(const NerveKernel &);
};
}

#endif
