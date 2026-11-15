#ifndef INTELLECT_SOURCE_CAPTURE_HPP
#define INTELLECT_SOURCE_CAPTURE_HPP

#include "runtime/capture_hooks.hpp"
#include <iosfwd>

namespace source_capture {
void assign_ids();
void initialize();
inline constexpr const char *inspect_header = "kernel_id,kernel,backend,inputs,output,source\n";
inline constexpr const char *profile_header =
    "kind,kernel_id,kernel,backend,calls,failures,total_ms,mean_ms,min_ms,max_ms,source\n";
inline constexpr const char *bench_header =
    "kernel_id,kernel,backend,samples,output_elements,median_ms,min_ms,max_ms,source\n";
void write_inspection(std::ostream &, std::uint64_t id, const GeneratedKernel &);
}

#endif
