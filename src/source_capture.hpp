#ifndef INTELLECT_SOURCE_CAPTURE_HPP
#define INTELLECT_SOURCE_CAPTURE_HPP

#include "kernel.hpp"
#include <span>

namespace source_capture {
using Run = void (*)(const void *, std::span<float>);
inline thread_local void (*on_compile)(const GeneratedKernel &) = nullptr;
inline thread_local void (*on_run)(const GeneratedKernel &, bool &, const void *, Run,
                                  std::span<float>) = nullptr;
inline thread_local void (*on_unsupported)(const char *) = nullptr;
void initialize();
}

#endif
