#ifndef NERVE_PROGRAM_INTERNAL_HPP
#define NERVE_PROGRAM_INTERNAL_HPP

#include "backends/nerve/device_internal.hpp"
#include "backends/nerve/jit.hpp"
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace nerve_detail {
struct ProgramAccess {
  static std::shared_ptr<Gpu> state(const NerveContext &);
  static bool has_launches(const NerveKernel &);
  static const std::vector<Work::Stage> &stages(const NerveKernel &);
  static void link(NerveKernel &, std::uint32_t offset, const NerveKernel *next);
  static void rewrite(NerveKernel &, size_t argument, std::uint64_t address);
  // Starts the program's chain at its first kernel; `work` names all its launches.
  static void run(const NerveKernel &first, const std::shared_ptr<const Work> &work);
  static void clear_stamps(const NerveKernel &);
  static std::uint64_t start_ns(const NerveKernel &);
  // Returns the last launch's end.
  static std::uint64_t append_times(const NerveKernel &, std::uint64_t since, std::vector<double> &ms);
  static std::uint64_t capture_id(const NerveKernel &);
};
}

#endif
