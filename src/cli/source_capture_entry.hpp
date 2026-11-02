#ifndef INTELLECT_SOURCE_CAPTURE_ENTRY_HPP
#define INTELLECT_SOURCE_CAPTURE_ENTRY_HPP

#include "cli/kernel_entry.hpp"
namespace source_capture { void initialize(); }

// Keep the user's real main, including its implicit successful return.
[[maybe_unused]] const bool intellect_source_capture_initialized = [] {
  source_capture::initialize();
  return true;
}();

#endif
