#ifndef INTELLECT_SOURCE_CAPTURE_ENTRY_HPP
#define INTELLECT_SOURCE_CAPTURE_ENTRY_HPP

// Read before the user's first line, so it includes no header: a macro the
// file defines before its first include has to precede every standard header.
namespace source_capture { void initialize(); }

[[maybe_unused]] const bool intellect_source_capture_initialized = [] {
  source_capture::initialize();
  return true;
}();

#endif
