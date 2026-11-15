#ifndef INTELLECT_SOURCE_CAPTURE_ENTRY_HPP
#define INTELLECT_SOURCE_CAPTURE_ENTRY_HPP

#include "cli/kernel_entry.hpp"
namespace source_capture { void initialize(); }

[[maybe_unused]] const bool intellect_source_capture_initialized = [] {
  source_capture::initialize();
  return true;
}();

#endif
